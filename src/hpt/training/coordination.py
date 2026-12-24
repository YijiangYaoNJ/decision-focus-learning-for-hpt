"""Fixed-panel monitoring, closed-loop selection, resume and training."""

import json

import numpy as np
import pandas as pd
import torch

from hpt.config import RISK, SCORES, sha
from hpt.control.dispatch import model, weather
from hpt.data.panel import (
    INPUTS,
    Window,
    context,
    dates,
    settings,
    summarize_days,
)
from hpt.evaluation.coordination import _check_clock, replay_cycles
from hpt.training.labels import dataset, training_geometry


def best_epoch(history):
    if "loop_ratio" in history[0]:

        def rank(i):
            row = history[i]
            return max(1.0, row["loop_ratio"]), row["loop_kwh"], i

        return min(range(len(history)), key=rank)
    return int(np.argmin([r["dev_objective"] for r in history]))


@torch.no_grad()
def _monitor_date(job):
    root, cfg, seed, path, key = job
    plant, fore = context()
    w = Window(key, plant, "validation")
    net = model(cfg["train_arms"][0], seed, "initial")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    bundle = (*net, weather())
    val, u, status = replay_cycles(
        w, fore, bundle, cfg["train_arms"][0], cfg, w.initial.copy(), range(240)
    )
    val = np.asarray(val)
    _check_clock(val, np.asarray(u), status, 240)
    return dict(
        window=key,
        voltage_s=val[:, 0].sum(),
        voltage_area=val[:, 1].sum(),
        overload_s=val[:, 2].sum(),
        overload_peak=val[:, 3].max(),
        kwh=val[:, 4].sum() / 1000,
        timeouts=int((val[:, 5] >= 5).sum()),
        errors=sum(str(s).startswith(("AC failed", "ArithmeticError")) for s in status),
    )


def _closed_selection(pool, root, cfg, seed, monitor, epoch, net):
    dest = root / f"{cfg['train_arms'][0]}_{seed}"
    path = dest / "validation_weights.tmp"
    torch.save(net.state_dict(), path)
    days = list(pool.map(_monitor_date, [(root, cfg, seed, path, k) for k in monitor]))
    assert len(set(d["window"] for d in days)) == len(monitor)
    table = pd.DataFrame(days)
    table.to_csv(dest / f"validation_{epoch}.csv", index=False)
    path.unlink()
    summary = summarize_days(days)
    ratio = max(summary[k] / cap for k, cap in zip(RISK, cfg["caps"], strict=True))
    assert (ratio <= 1) == summary["eligible"]
    return {
        **{"loop_" + k: summary[k] for k in SCORES},
        "loop_ratio": ratio,
        "loop_errors": int(table.errors.sum()),
        "loop_timeouts": int(table.timeouts.sum()),
    }


@torch.no_grad()
def continuous_probe(root, cfg, monitor, net, dv):
    plant, fore = context()
    bundles = (*net, weather())
    # Fixed short sequential segments, independent of the trained policy.
    flat = int(np.argmin(dv["margin"]))
    cases = [
        (monitor[flat // 12], int(dv["idx"][flat])),
        (monitor[0], 0),
        ("20100719_50400", 177),
        ("20111017_42300", 163),
    ]
    out = {}
    for label, (key, k) in zip(
        ("tight", "first", "stress_o", "stress_v"), cases, strict=True
    ):
        w = Window(key, plant, "validation")
        start = min(228, max(0, k - 5))
        with np.load(INPUTS / "anchors.npz") as z:
            old = (
                z[key + "_stress"]
                if label.startswith("stress")
                else (z[key + "_prefix"][start - 1] if start else w.initial)
            )
        arm = (
            cfg["train_arms"][0]
            if cfg.get("coordination")
            else "S11"
            if cfg.get("current_envelope")
            else "DFL"
        )
        val = np.array(
            replay_cycles(w, fore, bundles, arm, cfg, old, range(start, start + 12))[0]
        )
        out.update(
            {
                label + "_" + name: float(v)
                for name, v in zip(
                    ("voltage", "area", "overload", "peak", "kwh"),
                    [*val[:, :3].sum(0), val[:, 3].max(), val[:, 4].sum() / 1000],
                )
            }
        )
    return out


def fit(version, seed, device, pool, root, *, smoke=False):
    """One seed per invocation. An interrupted run resumes its own optimizer and dual state."""
    from hpt.physics.tensor_ac import TensorAC
    from hpt.training.decision import (
        combine_gradients,
        continuation_inputs,
        decision_ids,
        dispatch_monitor,
        feedback,
        supervised_term,
        train_multipliers,
    )

    cfg = settings(version)
    training = dates("train")
    monitor = dates("monitor")
    if smoke:
        training, monitor = training[:1], monitor[:1]
        cfg["smoke"] = True
    arm = version.upper()
    root.mkdir(parents=True, exist_ok=True)
    record = root / "protocol.json"
    if record.exists() and json.loads(record.read_text()) != cfg:
        raise ValueError("Cannot resume a different protocol")
    if not record.exists():
        record.write_text(json.dumps(cfg, indent=2))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    plant, fore = context()
    engine = TensorAC(plant, device)
    dual = torch.tensor(cfg["dual"], dtype=torch.float64)
    db, labels = dataset(training)
    dv, lv = dataset(monitor)
    multi = cfg.get("multistep", False)
    if multi:
        continuation_inputs(db, training, fore)
    focus = (
        np.linspace(0, len(training) - 1, 24, dtype=int)[:, None] * 48
        + np.arange(0, 48, 4)
    ).ravel()
    focus = np.unique(focus)
    validation = range(len(dv["idx"]))
    sets = {
        "train": (labels, db, {i: training_geometry(plant, db, i) for i in focus}),
        "dev": (lv, dv, {i: training_geometry(plant, dv, i) for i in validation}),
    }
    stamp = sha(root / "protocol.json")

    torch.manual_seed(seed)
    net = model(cfg["train_arms"][0], seed, "initial")
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg["epochs"], eta_min=cfg["lr"] * 0.05
    )
    dest = root / f"{arm}_{seed}"
    dest.mkdir(exist_ok=True)
    weight = cfg["weight"]
    train_dual = dual
    history, updates = [], []
    for e in range((1 if smoke else cfg["epochs"]) + 1):
        if e > cfg["min_epochs"] and e - 1 - best_epoch(history) >= cfg["patience"]:
            break
        ck = dest / f"e{e}.pt"
        if ck.exists():
            prev = torch.load(ck, map_location="cpu", weights_only=True)
            assert (prev["protocol"], prev["arm"], prev["seed"], prev["epoch"]) == (
                stamp,
                arm,
                seed,
                e,
            )
            net.load_state_dict(prev["model"])
            opt.load_state_dict(prev["optimizer"])
            scheduler.load_state_dict(prev["scheduler"])
            if multi:
                train_dual = prev["next_dual"]
            history.append(prev["row"])
            updates.extend(prev["steps"])
            continue
        steps = []
        if e:
            net.train()
            active = weight
            ids = np.random.default_rng([cfg["seed_order"], seed, e]).permutation(
                len(db["idx"])
            )
            for step, k in enumerate(range(0, len(ids), cfg["batch_size"])):
                ix = ids[k : k + cfg["batch_size"]]
                opt.zero_grad(set_to_none=True)
                sup = supervised_term(net, labels, ix, cfg)
                obj = sup
                rec = dict(
                    method=arm,
                    seed=seed,
                    epoch=e,
                    step=step,
                    n=len(ix),
                    sup=sup.item(),
                    lr=opt.param_groups[0]["lr"],
                )
                if cfg.get("risk_residual"):
                    rec.update(phase="joint", interval_dfl=0.0, error_dfl=0.0)
                if active:
                    sel = decision_ids(db, ix, cfg.get("feedback_size", 2))
                    decision, z, fallback = feedback(
                        net, labels, db, sel, plant, engine, cfg, train_dual, audit=rec
                    )
                    obj = sup + weight * decision
                    rec.update(combine_gradients(net, sup, decision, weight, multi))
                    if multi:
                        rec.update(
                            {f"dual_{i}": float(v) for i, v in enumerate(train_dual)}
                        )
                        rec["sharing_grad"] = float(
                            torch.linalg.vector_norm(
                                torch.cat(
                                    [
                                        p.grad.flatten()
                                        for p in net[1].sharing.parameters()
                                    ]
                                )
                            )
                        )
                    rec.update(selected=" ".join(map(str, sel)))
                    rec.update(
                        uniform=sel[0],
                        tight=sel[len(sel) // 2],
                        physical=z[0],
                        kw=z[1],
                        voltage=z[2],
                        area=z[3],
                        overload=z[4],
                        peak=z[5],
                        adjoint_fallback=fallback,
                    )
                if not active:
                    obj.backward()
                if cfg.get("scenario_capacity"):
                    rec["capacity_grad"] = (
                        sum(
                            float(p.grad.square().sum())
                            for p in net[1].port.parameters()
                            if p.grad is not None
                        )
                        ** 0.5
                    )
                grad = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                steps.append(dict(**rec, loss=obj.item(), grad=float(grad)))
            if multi:
                train_dual = train_multipliers(steps, train_dual, cfg)
            scheduler.step()
        net.eval()
        row = dict(method=arm, seed=seed, epoch=e)
        for split, group in sets.items():
            scores = dispatch_monitor(net, *group, cfg, dual)
            scores["objective"] = scores["sup"] + weight * scores["cost"]
            row.update({split + "_" + key: v for key, v in scores.items()})
        if pool is not None:
            row.update(_closed_selection(pool, root, cfg, seed, monitor, e, net))
            print("Validation", seed, e, row["loop_ratio"], row["loop_kwh"], flush=True)
        row.update(continuous_probe(root, cfg, monitor, net, dv))
        assert all(np.isfinite(v) for k, v in row.items() if k != "method")
        history.append(row)
        updates.extend(steps)
        temp = ck.with_suffix(".partial")

        def portable(metrics):
            return {
                k: v.item() if isinstance(v, np.generic) else v
                for k, v in metrics.items()
            }

        torch.save(
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                protocol=stamp,
                arm=arm,
                seed=seed,
                epoch=e,
                row=portable(row),
                steps=[portable(s) for s in steps],
                **({"next_dual": train_dual} if multi else {}),
            ),
            temp,
        )
        temp.replace(ck)
        print(
            arm,
            seed,
            e,
            row["train_objective"],
            row["dev_objective"],
            row["dev_peak"],
            flush=True,
        )
        if cfg.get("scenario_capacity") and e:
            print(
                "Epoch check",
                seed,
                e,
                "rebound",
                row["dev_objective"] > history[-2]["dev_objective"],
                "best",
                best_epoch(history),
                "capacity grad",
                np.mean([s["capacity_grad"] for s in steps]),
                "stress peak",
                row["stress_o_peak"],
                flush=True,
            )
        pd.DataFrame(history).to_csv(dest / "curves.csv", index=False)
        if updates:
            pd.DataFrame(updates).to_csv(dest / "updates.csv", index=False)
        if pool is not None:
            from hpt.evaluation.report import draw

            batch = (
                pd.DataFrame(updates).groupby("epoch").loss.mean()
                if updates
                else pd.Series(dtype=float)
            )
            draw(
                pd.DataFrame(history),
                batch,
                best_epoch(history),
                dest / "monitor.png",
                len(monitor),
            )
    if history:
        pd.DataFrame(history).to_csv(dest / "curves.csv", index=False)
        pd.DataFrame(updates).to_csv(dest / "updates.csv", index=False)
        (dest / "selection.json").write_text(
            json.dumps(
                dict(
                    epoch=best_epoch(history), last=history[-1]["epoch"], protocol=stamp
                )
            )
        )
