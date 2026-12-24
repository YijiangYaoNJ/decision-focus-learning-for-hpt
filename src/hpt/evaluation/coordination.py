"""Causal G3 replay. A single decision is timed, released and scored for every method."""

from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from hpt.config import SCORES
from hpt.control.clock import applied_cycle, select_release
from hpt.control.dispatch import dispatch_region, model, weather
from hpt.control.optimizers import classical_offer, local_droop, sequential_point
from hpt.data.panel import (
    LEARNED,
    TRADITIONAL,
    Window,
    context,
    dates,
    settings,
)
from hpt.forecasting.solar import tensor
from hpt.physics.metrics import phase_power
from hpt.physics.power_flow import ProposalPowerFlow, Snapshot
from hpt.physics.safety import disk
from hpt.training.feedback import components

TOL = 1e-7


@lru_cache(32)
def bundle(arm, seed, role="selected", checkpoint=None):
    if arm in LEARNED:
        return (*model(arm, seed, role, checkpoint), weather())
    if arm not in TRADITIONAL:
        raise ValueError(arm)
    if arm in ("ACOPF", "FirstIPOPT"):
        from hpt.control.ipopt_backend import backend

        backend()
    return weather(), {"EnhancedSOCP": 0.5, "MarginQP": 2.0}.get(arm, 1.0)


def propose(arm, frame, old, h, pred, net, margin, start, timings=None):
    if arm in LEARNED:
        return dispatch_region(
            frame, old, h, pred, net, margin, prevention="S11" if arm == "S11" else "S9"
        )
    if arm == "Droop":
        snap = Snapshot(frame.m, frame.slot, frame.taps, phase_power(h[-1]))
        _, state = snap.evaluate(old)
        return local_droop(frame, old, state), "local", np.nan, np.nan
    if arm in ("QP", "Sensitivity"):
        cmd, status = sequential_point(
            "scenario" if arm == "QP" else "sensitivity", frame, old, h, pred, margin
        )
        return cmd, status, np.nan, np.nan
    return classical_offer(arm, frame, old, h, pred, net, margin, start, timings)


def _replay_stats(frame, rows):
    v, o = components(frame, rows)
    return [
        float((v > 0).sum()),
        float(v.sum()),
        float((o > TOL).sum()),
        float(o.max()),
        float(rows[:, 0].sum() / 3.6),
    ]


@torch.no_grad()
def replay_cycles(w, fore, net, arm, cfg, old, cycles, *, timings=None):
    values, actions, codes = [], [], []
    for j, i in enumerate(cycles):
        frame = w.frame(i)
        h = w.data["past"][i]
        start = perf_counter()
        pred = None if arm == "Droop" else fore(tensor(h[None]))[0].numpy()
        try:
            u, status, alpha, size = propose(
                arm,
                frame,
                old,
                h,
                pred,
                net,
                cfg["margin"],
                start,
                timings=None if timings is None else timings[j],
            )
        except ArithmeticError as error:
            u, status, alpha, size = old, "AC failed " + str(error), np.nan, np.nan
        elapsed = perf_counter() - start
        release = select_release(old, u, True, elapsed, "actual")
        actual = applied_cycle(old, release)
        response = ProposalPowerFlow(frame).evaluate(
            actual, phase_power(w.data["truth"][i]), max_iterations=1500
        )
        scores = _replay_stats(frame, response)
        values.append(
            [
                *scores,
                elapsed,
                release.lag,
                release.issued,
                alpha,
                size,
                np.max(abs(old - release.command)),
            ]
        )
        actions.append(release.command)
        codes.append(status)
        old = release.command
    return values, actions, codes


def _check_clock(val, u, codes, n):
    assert val.shape == (n, 11) and u.shape == (n, 54) and len(codes) == n
    assert np.isfinite(val[:, :8]).all() and np.isfinite(u).all()
    np.testing.assert_allclose(disk(u), u, rtol=0, atol=1e-10)
    lag, issued = val[:, 6], val[:, 7].astype(bool)
    np.testing.assert_array_equal(lag, np.where(issued, np.ceil(val[:, 5]), 5))
    assert not (issued & (val[:, 5] >= 5)).any()
    np.testing.assert_allclose(
        np.max(abs(np.diff(u, axis=0)), 1), val[1:, 10], rtol=0, atol=1e-12
    )
    return lag, issued


def replay_job(job):
    arm, seed, key, count, role, checkpoint, folder = job
    plant, fore = context()
    w = Window(key, plant, "validation")
    net = bundle(arm, seed, role, checkpoint)
    stamps = np.full((count, 2), np.nan)
    val, u, codes = replay_cycles(
        w, fore, net, arm, settings(), w.initial.copy(), range(count), timings=stamps
    )
    val, u = np.asarray(val), np.asarray(u)
    _check_clock(val, u, codes, count)
    dest = folder / f"{arm}_{seed}_{key}.npz"
    np.savez_compressed(dest, values=val, actions=u, codes=codes, first_best_s=stamps)
    return [
        score(arm, seed, key, val[:n], codes[:n])
        for n in sorted({min(count, 240), count})
    ]


def score(arm, seed, key, val, codes):
    sums = val[:, :5].sum(0)
    return dict(
        method=arm,
        seed=seed,
        window=key,
        date=key[:8],
        cycles=len(val),
        voltage_s=sums[0],
        voltage_area=sums[1],
        overload_s=sums[2],
        overload_peak=val[:, 3].max(),
        kwh=sums[4] / 1000,
        median_ms=1000 * np.median(val[:, 5]),
        p95_ms=1000 * np.quantile(val[:, 5], 0.95),
        held=int((val[:, 7] == 0).sum()),
        timeouts=int((val[:, 5] >= 5).sum()),
        solver_errors=sum(
            str(c).startswith(("AC failed", "ArithmeticError")) for c in codes
        ),
    )


def evaluate(args, folder, pool):
    panels = {
        "comparison": ["S12", "S13", "EnhancedSOCP", "S14"],
        "s12-panel": ["S9", "S11", "S12", "QP"],
        "s12-p0": ["S12", "AnalyticSOCP", "MarginQP", "ACOPF"],
        "s13-panel": ["S12", "S13", "EnhancedSOCP", "FirstIPOPT"],
    }
    methods = (
        [args.method] if args.method else panels.get(args.config, [args.config.upper()])
    )
    if args.checkpoint and (
        len(methods) != 1 or methods[0] not in LEARNED or not args.seed
    ):
        raise ValueError("Supply one learned method and --seed for a custom checkpoint")
    keys = dates("validation")
    if args.date:
        if args.date not in keys:
            raise ValueError("Use the manifest ID of a development window")
        keys = [args.date]
    keys = keys[: args.windows]
    runs = args.seed and [args.seed] or settings()["seeds"]
    jobs = [
        (m, s, k, args.cycles, args.role, args.checkpoint, folder)
        for k in keys
        for m in methods
        for s in (runs if m in LEARNED else [0])
    ]
    order = np.random.default_rng(settings()["seed_order"]).permutation(len(jobs))
    rows = []
    for i, results in enumerate(pool.map(replay_job, [jobs[j] for j in order]), 1):
        rows.extend(results)
        if i % 10 == 0 or i == len(jobs):
            print(f"Replayed {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(folder / "windows.csv", index=False)
    print(
        df[df.cycles == args.cycles]
        .groupby("method")
        .agg({k: "max" if k == "overload_peak" else "mean" for k in SCORES})
    )
