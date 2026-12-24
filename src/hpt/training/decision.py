"""Training objectives and pullbacks through the same cone map used online."""

import json

import numpy as np
import pandas as pd
import torch

from hpt.control import graph_margin as graph
from hpt.control.dispatch import _solve_region, features, weather
from hpt.control.region_risk import EQUIPMENT
from hpt.data.panel import (
    INPUTS,
)
from hpt.data.trajectories import make_index
from hpt.evaluation.coordination import TOL
from hpt.forecasting.solar import tensor
from hpt.physics.metrics import phase_power
from hpt.physics.power_flow import BatchAC
from hpt.physics.safety import disk
from hpt.training.adjoint import adjoint, coordination_target, replay, smooth_cost
from hpt.training.labels import fold, training_geometry

SAFE = 1.0 - (1.0 + TOL) ** 2


def boundary_loss(pred, truth, spec):
    """One signed, capped classification margin per held action, in squared rating units."""
    margin = truth.amin(-1) - SAFE
    sign = torch.where(margin >= 0, 1.0, -1.0)
    required = margin.abs().clamp_max(spec["gamma"])
    shortfall = (required - sign * (pred.amin(-1) - SAFE)).relu()
    weight = 1 + spec["alpha"] * torch.exp(-0.5 * (margin / spec["sigma"]).square())
    penalty = torch.nn.functional.huber_loss(
        shortfall, torch.zeros_like(shortfall), delta=spec["eta"], reduction="none"
    )
    return (weight * penalty).mean()


def correction_loss(p, r, forecast, actual, delta, arm):
    huber = torch.nn.functional.huber_loss
    row = huber(p, forecast, delta=delta, reduction="none")
    loss = row.mean() + 0.5 * huber(p - r, actual, delta=delta)
    if arm in ("C", "D"):
        # Actual changes between paired +/- probes of the same state, including disk clipping.
        def change(z):
            return z[:, 1:4] - z[:, 4:7]

        loss = (
            loss
            + (0.04 * row / (0.02 + forecast.abs())).mean()
            + 0.25 * huber(change(p), change(forecast), delta=delta)
        )
    return loss


def interval_term(pair, data, ids, cfg, *, metrics=False):
    head = pair[1].residual
    aux, w, dp, x, old, y = (
        data[k][ids] for k in ("aux", "weather", "dp", "features", "old", "actual")
    )
    lo, hi = head.bounds(aux, w, dp, x, old)
    missed = (lo - y).relu() + (y - hi).relu()
    width = hi - lo
    if metrics:
        return dict(
            coverage=float((missed == 0).double().mean()),
            width=float(width.mean()),
            miss_up5=float((y[:, -1] > hi[:, -1]).double().mean()),
        )
    # Paired quantile loss, with a small additional width penalty.
    return (
        cfg["interval_weight"] * (missed + 1.05 * cfg["interval_tail"] * width).mean()
    )


def supervised_term(pair, data, ids, cfg):
    x = data["features"][ids]
    lin = data["linear"][ids]
    physical, risk = pair[0].parts(x, data["edges"][ids], lin, data["phi"][ids])
    inc = lin - x[..., 16:21].amin(-1)[:, None]
    p, r = pair[1](pair[1].inputs(x, risk), inc, physical, risk)
    y = data["exact"][ids]
    auxiliary = 0.0
    if cfg.get("risk_residual"):
        ctx = pair[0].row_context(x, data["edges"][ids])
        b, g, c, u = pair[1].residual.parameters_for(ctx)
        p = p + b[:, None] + g[:, None] * inc - (c[:, None] * data["phi"][ids]).sum(-1)
        r = r + u[:, None]
        # Re-anchor the additional probes on the selected complete AC path.
        # Its intercept is a label only. Never pass it to the dispatch network.
        dx = data["extra_j"][ids]
        phi = data["extra_phi"][ids]
        nom = x[..., 16:21].amin(-1)
        phys = pair[0].physical(ctx, nom[:, None] + dx, phi)
        p2, _ = pair[1](pair[1].inputs(x, risk), dx, phys, risk[:, :1])
        p2 = p2 + b[:, None] + g[:, None] * dx - (c[:, None] * phi).sum(-1)
        rows = (
            slice(None)
            if cfg.get("current_envelope") or cfg.get("coordination")
            else pair[1].port.rows
        )
        pred = (
            p2[:, :, rows]
            + (data["extra_start"][ids] - nom[:, rows] - u[:, rows])[:, None]
        )
        target = data["extra_ac"][ids][:, :, rows]
        err = pred - target
        # Overshooting true headroom at a tight phase costs more than rejecting it.
        penalty = torch.nn.functional.huber_loss(
            pred, target, delta=cfg["delta"], reduction="none"
        )
        penalty = penalty * (1 + 2 * ((err > 0) & (target < 0.05)).double())
        if cfg.get("current_envelope"):
            # The physical face cannot expand with the correction. Teach
            # its nonnegative reserve the optimistic linearization error.
            excess = (
                data["extra_start"][ids][:, None] + dx - u[:, None] - target
            ).relu()
            penalty = penalty + excess.square()
        auxiliary = interval_term(pair, data, ids, cfg) + cfg["probe_weight"] * (
            penalty.mean() + boundary_loss(pred, target, cfg["boundary"])
        )
        if cfg.get("coordination"):
            linear = data["extra_start"][ids][:, None] + dx
            auxiliary = auxiliary + cfg["quantile_weight"] * pair[
                1
            ].row_reserve.pinball(ctx, linear, target, cfg["quantile"])
    base = correction_loss(p, r, data["matched"][ids], y, cfg["delta"], "D")
    return (
        base
        + cfg["boundary"]["weight"] * boundary_loss(p - r, y, cfg["boundary"])
        + auxiliary
    )


def dispatch_command(
    pair, labels, db, i, geometry, cfg, *, grad=False, coeffs=None, protected=None
):
    _, m, J, B = geometry
    if coeffs is None:
        coeffs = tuple(
            y[0]
            for y in graph.envelope(
                *pair, labels["features"][i : i + 1], labels["edges"][i : i + 1]
            )
        )
    tape = {} if grad else None
    params = graph.compile_envelope(coeffs, m, J, B)
    if protected is not None:
        params = pair[1].port.append(
            params, db["old"][i], J, db["ports"][i, 0], protected
        )
    if cfg.get("coordination"):
        params = graph.shunt_guards(
            params, db["old"][i], J, db["shunt_now"][i], db["shunt_min"][i]
        )
    x = db["features"][i] if cfg.get("split_slack") else None
    u, _, _ = _solve_region(
        pair[1], db["old"][i], params, cfg["margin"], J, x, tape=tape
    )
    return disk(u)[0], (tape, coeffs, J, B, protected)


def port_batch(pair, db, ids):
    if "ports" not in db:
        return None, [None] * len(ids)
    port = pair[1].port
    if hasattr(pair[1], "residual"):
        return pair[1].residual.protection(
            *(
                torch.from_numpy(db[k][ids]).double()
                for k in ("aux", "weather", "dp", "features", "old", "ports")
            ),
            port,
        )
    return None, port(
        torch.from_numpy(db["ports"][ids]), torch.from_numpy(db["old"][ids])
    )


def continuation_inputs(db, training, fore):
    """Index only the training prefix. Later histories become visible at their own decisions."""
    past, actual, slots = [], [], []
    manifest = pd.read_csv(INPUTS / "manifest.csv").set_index("id")
    with np.load(INPUTS / "train.npz") as archive:
        for j, key in enumerate(training):
            row = manifest.loc[key]
            assert row.split == "train"
            day = make_index(archive[key + "_pv"], int(row.slot), 240)
            ids = db["idx"][48 * j : 48 * (j + 1)]
            np.testing.assert_allclose(
                day["target"][ids], db["actual"][48 * j : 48 * (j + 1)], atol=1e-7
            )
            past.append(day["past"][:240])
            actual.append(day["target"][:240])
            slots.append(day["slot"][:240])
    db["future"] = (
        np.stack(past),
        np.stack(actual),
        np.stack(slots),
        [fold(key) for key in training],
        fore,
    )


def continuation(pair, db, i, previous, plant, cfg):
    """Rebuild the next two SOCPs using the applied action and causal TCN inputs."""
    past, truth, slots, folds, fore = db["future"]
    day = i // 48
    models = weather(folds[day])
    for k in range(int(db["idx"][i]) + 1, int(db["idx"][i]) + 3):
        h = past[day, k]
        with torch.no_grad():
            pred = fore(tensor(h[None]))[0].numpy()
        frame = BatchAC(plant, int(slots[day, k]), tuple(db["taps"][i]))
        info = {}
        x, edge, m, J, B, ports = features(
            frame,
            previous,
            h,
            pred,
            models,
            full=True,
            port=pair[1].port,
            risk_input=info,
        )
        sh = info["ac_rows"][:, EQUIPMENT][:, 64:82]
        state = dict(
            features=x,
            edges=edge,
            ports=ports,
            shunt_now=sh[0],
            shunt_min=sh.min(0),
            old=previous,
            **{a: info[a] for a in ("aux", "weather", "dp")},
        )
        state = {a: v[None] for a, v in state.items()}
        reserve, protected = port_batch(pair, state, [0])
        coeff = tuple(
            y[0]
            for y in graph.envelope(
                *pair, torch.from_numpy(x[None]), torch.from_numpy(edge[None]), reserve
            )
        )
        u, link = dispatch_command(
            pair,
            None,
            state,
            0,
            (frame, m, J, B),
            cfg,
            grad=True,
            coeffs=coeff,
            protected=protected[0],
        )
        yield frame, k, u, link, truth[day, k]
        previous = u


def horizon_feedback(pair, db, ids, commands, plant, engine, cfg, dual, g, audit):
    """Local KKT gradients at realized future states, plus a current-action reserve stress.

    Stop gradients through the relinearized state, never through the local SOCP.
    The explicit held-action exposure provides a direct path to the current command.
    """
    order = np.argsort(db["margin"][ids], kind="stable")
    j = next((k for k in order if db["idx"][ids[k]] < 238), None)
    if j is None:
        raise ValueError("Missing full training horizon")
    future = list(continuation(pair, db, ids[j], commands[j], plant, cfg))
    frames, idx, u, paths, truth = zip(*future, strict=True)
    current = np.stack([commands[j]] * 2)
    # Two future policies and two counterfactual reserve tests on the same actual data.
    grad, val, retries, _ = adjoint(
        engine,
        list(frames) * 2,
        np.tile(idx, 2),
        np.vstack((u, current)),
        phase_power(np.stack(truth * 2)),
        dual,
        cfg["caps"][3],
        cfg["alpha"],
        project=True,
        tail_weight=cfg["tail_weight"],
        local_weight=cfg.get("local_weight", 0.0),
    )
    value = 0.0
    proxy = 0.0
    for h, (t, c, J, B, p) in enumerate(paths):
        w = cfg["discount"] ** (h + 1) / len(ids)
        proxy = proxy + w * graph.envelope_pullback(t, grad[h], c, J, B, p)
        value += w * (val[h, 0] + cfg["carry_risk"] * val[h + 2, 0])
        g[j] += len(ids) * w * cfg["carry_risk"] * grad[h + 2]
    if audit is not None:
        audit.update(
            horizon=value,
            future_index=int(ids[j]),
            future_peak=val[:2, 5].max(),
            carry_peak=val[2:, 5].max(),
            future_fallback=retries,
        )
    return value + (proxy - proxy.detach())


def feedback(pair, labels, db, ids, plant, engine, cfg, dual, *, audit=None):
    frames, commands, links = [], [], []
    reserve, protection = port_batch(pair, db, ids)
    batched = graph.envelope(
        *pair,
        labels["features"][ids],
        labels["edges"][ids],
        reserve,
        anchored=cfg.get("current_envelope", False),
    )
    for j, i in enumerate(ids):
        geo = training_geometry(plant, db, i)
        c = tuple(t[j] for t in batched) if batched is not None else None
        u, link = dispatch_command(
            pair, labels, db, i, geo, cfg, grad=True, coeffs=c, protected=protection[j]
        )
        frames.append(geo[0])
        commands.append(u)
        links.append(link)
    g, z, fallback, conflicts = adjoint(
        engine,
        frames,
        db["idx"][ids],
        np.stack(commands),
        phase_power(db["actual"][ids]),
        dual,
        cfg["caps"][3],
        cfg["alpha"],
        project=cfg.get("multistep", False),
        tail_weight=cfg.get("tail_weight", 0.0),
        tail_fraction=cfg.get("tail_fraction"),
        local_weight=cfg.get("local_weight", 0.0),
    )
    if cfg.get("split_slack") and audit is not None:
        slacks = np.stack([link[0]["d"][55:57] for link in links])
        audit.update(
            local_penalty=z[:, 7].mean(),
            physical_slack=slacks[:, 0].max(),
            risk_slack=slacks[:, 1].max(),
        )
    horizon = 0.0
    if cfg.get("multistep"):
        horizon = horizon_feedback(
            pair, db, ids, commands, plant, engine, cfg, dual, g, audit
        )
        if audit is not None:
            audit.update(
                energy_conflicts=conflicts,
                batch_peak=z[:, 5].max(),
                mean_v=z[: len(ids) // 2, 2].mean(),
                mean_area=z[: len(ids) // 2, 3].mean(),
                mean_o=z[: len(ids) // 2, 4].mean(),
            )
    coord = 0.0
    if cfg.get("coordination"):
        counts = {}
        for j in np.flatnonzero(z[:, 5] > TOL):
            i = ids[j]
            target, reason = coordination_target(
                frames[j],
                db["idx"][i],
                commands[j],
                db["old"][i],
                phase_power(db["actual"][i]),
                cfg,
            )
            counts[reason] = counts.get(reason, 0) + 1
            if target is not None:
                # Detached teacher. Differentiate only through the learner's SOCP.
                diff = commands[j] - target
                coord += 0.5 * cfg["teacher_weight"] * (diff @ diff) / len(ids)
                g[j] += cfg["teacher_weight"] * diff
        if audit is not None:
            audit.update(
                coord=coord,
                teacher_cases=sum(counts.values()),
                teacher_ok=counts.get("accepted", 0),
                teacher_log=json.dumps(counts),
            )
    proxy = torch.stack(
        [
            graph.envelope_pullback(t, up, c, J, B, p)
            for (t, c, J, B, p), up in zip(links, g, strict=True)
        ]
    ).mean()
    return (
        z[:, 0].mean() + coord + horizon + (proxy - proxy.detach()),
        z.mean(0),
        fallback,
    )


@torch.no_grad()
def dispatch_monitor(pair, labels, db, geos, cfg, dual):
    ids = list(geos)
    sup = supervised_term(pair, labels, ids, cfg).item()
    reserve, protection = port_batch(pair, db, ids)
    rows = []
    batched = graph.envelope(
        *pair,
        labels["features"][ids],
        labels["edges"][ids],
        reserve,
        anchored=cfg.get("current_envelope", False),
    )
    for j, (i, geo) in enumerate(geos.items()):
        c = tuple(t[j] for t in batched) if batched is not None else None
        u, _ = dispatch_command(
            pair, labels, db, i, geo, cfg, coeffs=c, protected=protection[j]
        )
        rows.append(
            replay(
                geo[0],
                db["idx"][i],
                u,
                phase_power(db["actual"][i]),
                legs=bool(cfg.get("local_weight")),
            )
        )
    z = smooth_cost(
        torch.from_numpy(np.stack(rows)),
        2 * geo[0].m.original_n,
        dual,
        cfg["caps"][3],
        cfg["alpha"],
        tail_weight=cfg.get("tail_weight", 0.0),
        tail_fraction=cfg.get("tail_fraction"),
        local_weight=cfg.get("local_weight", 0.0),
    ).numpy()
    diag = (
        interval_term(pair, labels, ids, cfg, metrics=True)
        if cfg.get("risk_residual")
        else {}
    )
    return dict(
        **diag,
        sup=sup,
        cost=z[:, 0].mean(),
        kw=z[:, 1].mean(),
        voltage=z[:, 2].sum(),
        area=z[:, 3].sum(),
        overload=z[:, 4].sum(),
        peak=z[:, 5].max(),
    )


def combine_gradients(net, sup, decision, weight, balance):
    """Project only the conflicting component of the weighted decision gradient."""
    params = tuple(net.parameters())

    def vector(loss):
        parts = torch.autograd.grad(loss, params, allow_unused=True)
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(params, parts, strict=True)
            ]
        )

    a, b = vector(sup), vector(decision)
    sa, sb = a.norm(), b.norm()
    dot = a @ b
    scale = weight
    if balance:
        scale = min(weight, float(sa / sb.clamp_min(1e-30)))
        b = b - dot.clamp_max(0) / sa.square().clamp_min(1e-30) * a
    update = a + scale * b
    for p, g in zip(params, update.split([p.numel() for p in params]), strict=True):
        p.grad = g.view_as(p)
    diag = {}
    if hasattr(net[1], "residual"):
        blocks = b.split([p.numel() for p in params])
        for key in ("interval", "error"):
            pieces = [
                g
                for (name, _), g in zip(net.named_parameters(), blocks, strict=True)
                if ".residual." + key + "." in name
            ]
            diag[key + "_dfl"] = float(torch.cat(pieces).norm())
    return dict(
        **diag,
        sup_grad=float(sa),
        dfl_grad=float(sb),
        cosine=float(dot / (sa * sb).clamp_min(1e-30)),
        effective_weight=scale,
        post_dot=float(a @ (scale * b)),
        effective_norm=float(scale * b.norm()),
    )


def decision_ids(db, ix, count):
    size = min(count, len(ix))
    n = size // 2
    tail = ix[n:]
    return np.r_[
        ix[:n], tail[np.argsort(db["margin"][tail], kind="stable")[: size - n]]
    ]


def train_multipliers(steps, dual, cfg):
    # Uniform half for event rates, batch maxima from stress-enriched samples for tail risk.
    # This is a training surrogate, never a replacement for the four acceptance gates.
    data = pd.DataFrame(steps)
    top = max(1, int(np.ceil(cfg["tail_fraction"] * len(data))))
    values = np.r_[
        data[["mean_v", "mean_area", "mean_o"]].mean().values * 240,
        data.batch_peak.nlargest(top).mean(),
    ]
    residual = np.clip(values / np.asarray(cfg["caps"]) - 1.0, -1.0, 2.0)
    init = np.array(cfg["dual"])
    updated = np.clip(
        dual.numpy() + cfg["dual_rate"] * init * residual, 0.5 * init, 3.0 * init
    )
    return torch.from_numpy(updated)
