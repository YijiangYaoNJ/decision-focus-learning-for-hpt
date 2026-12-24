"""Rebuild the large derivative cache from the small, published actuator histories."""

import numpy as np
import torch

from hpt.control import graph_margin as graph
from hpt.control import joint_region as region
from hpt.control.dispatch import tangent, weather
from hpt.control.region_risk import EQUIPMENT
from hpt.data.panel import INPUTS, WORK, Window, context, settings
from hpt.forecasting.solar import tensor
from hpt.physics.metrics import phase_power
from hpt.physics.power_flow import BatchAC, ProposalPowerFlow
from hpt.physics.safety import disk
from hpt.training.adjoint import tail_frame


def exact(frame, idx, commands, pv):
    """One held command per trajectory. Split only at a load-slot boundary."""

    def solve(f, p):
        return (
            ProposalPowerFlow(f)
            .evaluate(
                np.repeat(commands, len(p), axis=0),
                np.tile(phase_power(p), (len(commands), 1)),
                max_iterations=1500,
                _leg_features=True,
            )
            .reshape(len(commands), len(p), -1)
        )

    end = tail_frame(frame, idx)
    data = (
        solve(frame, pv)
        if end is frame
        else np.concatenate((solve(frame, pv[:4]), solve(end, pv[4:])), axis=1)
    )
    return data[:, :, EQUIPMENT].min(1), data[:, :, 1 : 1 + 2 * frame.m.original_n].min(
        (1, 2)
    )


def port_indices(plant):
    # G3 unfolded order: 46 winding rows, 18 series rows, 18 shunt rows.
    phase = (3 * np.asarray(plant.shared_port.sites)[:, None] + np.arange(3)).ravel()
    return 64 + phase, 3 * phase + 2


def residual_probes(old, anchor, frame, idx, pv, m, J, B, rng, *, all_rows=None):
    """Offline only. Probe a tight phase on a complete path, not mixed future seconds."""
    ids, q = port_indices(frame.m)
    paths = pv[1:].reshape(7, 5, 6)
    margins = m[1:].reshape(7, 5, 9)
    path, lead, col = np.unravel_index(margins.argmin(), margins.shape)
    k = q[col]
    direction = np.sign(old[k]) or 1.0
    edge = np.sqrt(np.clip(margins[path, lead, col] + old[k] ** 2, 0, 1))
    probes = np.stack([old, old, old + rng.uniform(-0.18, 0.18, 54), anchor])
    probes[:2, k] = direction * edge * np.array([0.98, 1.02])
    cmd = disk(probes)
    d = cmd - old
    ac, _ = exact(frame, idx, cmd, paths[path])
    start = margins[path] if all_rows is None else all_rows[1:].reshape(7, 5, 94)[path]
    return dict(
        extra_ac=ac,
        extra_phi=region.regressors(d, B),
        extra_j=d @ J[EQUIPMENT].T,
        extra_start=start.min(0),
    )


def probe_commands(action, old, rng, radii):
    steps = rng.uniform(-1, 1, (len(radii), 54)) * np.asarray(radii)[:, None]
    return disk(np.vstack((action, old + steps, old - steps)))


def fold(key):
    return int(key[:8]) % 5


CACHE = WORK / "labels-v2"


@torch.no_grad()
def prepare_day(job):
    key, split = job
    path = CACHE / (key + ".npz")
    geom = path.with_suffix(".npy")
    if path.exists() and geom.exists():
        return key
    plant, fore = context()
    w = Window(key, plant, split)
    train = split == "train"
    with np.load(INPUTS / "anchors.npz") as z:
        idx, prior, actions = [z[key + "_" + k] for k in ("idx", "old", "action")]
    ids = np.arange(idx[0] % 5, 240, 5) if train else idx
    pred = fore(tensor(w.data["past"][ids])).numpy()
    # The original twelve anchors used batched TCN outputs. Reuse those
    # precise values for the graph and matched labels, not for online dispatch.
    with np.load(INPUTS / "point.npz") as archive:
        point = archive[key]
    np.testing.assert_allclose(pred[ids.searchsorted(idx)], point, rtol=2e-6, atol=2e-6)
    models = weather(fold(key) if train else -1)
    anchor_rng, dense_rng, port_rng = (
        np.random.default_rng([int(key[:8]), int(key[9:]), n])
        for n in (123, 61023, 808)
    )
    rows = []
    radii = settings()["probes"]
    for n, i in enumerate(ids):
        j = idx.searchsorted(i)
        fixed = j < len(idx) and idx[j] == i
        old = prior[j] if fixed else (actions[j - 1] if j else w.initial)
        frame = w.frame(i)
        info = {}
        h = w.data["past"][i]
        ac = ProposalPowerFlow(frame)
        pv, _ = graph.uncertain_paths(
            *models, h, pred[n], frame, old, ac, risk_input=info
        )
        anchor_pred = point[j] if fixed else pred[n]
        label_pv = (
            graph.uncertain_paths(*models, h, anchor_pred, frame, old, ac)[0]
            if fixed
            else pv
        )
        _, B, m, J, obs = tangent(frame, old, label_pv, scenarios=True)
        x, lower, edge = graph.graph_features(plant.shared_port.sites, h, obs, J)
        cmds = probe_commands(
            actions[j] if fixed else old, old, anchor_rng if fixed else dense_rng, radii
        )
        delta = cmds - old
        truth = w.data["target"][i]
        actual, _ = exact(frame, i, cmds, truth)
        matched, _ = exact(frame, i, cmds, anchor_pred)
        limits = (
            tangent(frame, old, pv, scenarios=True)[-1][:, EQUIPMENT]
            if fixed
            else obs[:, EQUIPMENT]
        )
        ports = limits[:, port_indices(plant)[0]]
        anchor = actions[j] if fixed else old
        extra = residual_probes(
            old, anchor, frame, i, pv, ports, J, B, port_rng, all_rows=limits
        )
        rows.append(
            dict(
                idx=i,
                slot=frame.slot,
                taps=frame.taps,
                old=old,
                features=x,
                edges=edge,
                phi=region.regressors(delta, B),
                linear=x[:, 16:21].min(1) + delta @ J[EQUIPMENT].T,
                exact=actual,
                matched=matched,
                margin=x[:, 16:21].min() if train else lower.min(),
                actual=truth,
                ports=ports,
                shunt_now=limits[0, 64:82],
                shunt_min=limits[:, 64:82].min(0),
                **{k: info[k] for k in ("aux", "weather", "dp")},
                **extra,
            )
        )
        if not n:
            dtype = [
                (name, v.dtype, v.shape) for name, v in zip(("m", "J", "B"), (m, J, B))
            ]
            grid = np.lib.format.open_memmap(
                geom.with_suffix(".partial.npy"),
                mode="w+",
                dtype=dtype,
                shape=(len(ids),),
            )
        grid[n] = (m, J, B)
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ArithmeticError(key)
    grid.flush()
    del grid
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    geom.with_suffix(".partial.npy").replace(geom)
    tmp.replace(path)
    return key


def dataset(keys):
    """Keep sparse derivatives memory mapped. Only the learning targets are stacked."""
    data = {}
    maps = []
    for j, key in enumerate(keys):
        file = CACHE / (key + ".npz")
        if not file.exists():
            raise FileNotFoundError(f"Missing {key}. Run python run.py prepare first.")
        with np.load(file) as z:
            n = len(z["idx"])
            for name in z.files:
                a = z[name]
                if not j:
                    data[name] = np.empty((len(keys) * n, *a.shape[1:]), dtype=a.dtype)
                data[name][n * j : n * (j + 1)] = a
        maps.append(np.load(file.with_suffix(".npy"), mmap_mode="r"))
    labels = {k: torch.from_numpy(v).double() for k, v in data.items()}
    data["geometry"] = maps
    return data, labels


def training_geometry(plant, db, i):
    frame = BatchAC(plant, int(db["slot"][i]), tuple(db["taps"][i]))
    maps = db["geometry"]
    j, k = divmod(int(i), len(maps[0]))
    row = maps[j][k]
    return frame, row["m"], row["J"], row["B"]
