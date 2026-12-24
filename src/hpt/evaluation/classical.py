"""Fit on development data and replay model-based comparators using the public executor."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from hpt.config import RUNS, TRAJECTORIES, CYCLES, SPEC, sha
from hpt.control.baselines import METHODS, local_error
from hpt.control.execution import IEEE123Feeder, NeuralController
from hpt.data.trajectories import Trajectory, read_manifest, verify_trajectory_archives
from hpt.evaluation.replay import replay_window, selected_networks
from hpt.forecasting.solar import forecast_net, tensor
from hpt.physics.ieee123 import plant_model
from hpt.physics.metrics import phase_power

OUT = RUNS / "classical_v1"
FIT = OUT / "calibration.npz"
RISK = 0.05
SAMPLES = (45, 225, 405, 585, 765, 945)


def calibrated_parameters():
    model, net = plant_model(), forecast_net()
    frame = read_manifest()
    train, error_train, error_val, validations = [], [], [], []
    for split in ("train", "validation"):
        rows = frame[frame.split == split]
        with np.load(TRAJECTORIES / (split + ".npz")) as archive:
            for row in rows.itertuples():
                tr = Trajectory.from_archive(archive, row.id, row.slot, model, net)
                for i in SAMPLES:
                    plant = tr.plant(i)
                    a = tr.initial
                    history = tr.d["past"][i]
                    power = phase_power(tr.d["truth"][i])
                    nominal = phase_power(
                        np.vstack((history[-1], tr.ref[i, :4])).mean(0)
                    )
                    y = plant.evaluate(a, np.vstack((nominal, power)))
                    n = 2 * model.original_n
                    # Error in each lower/upper voltage margin against a held action.
                    adverse = (y[0, 1 : n + 1] - y[1:, 1 : n + 1].min(0)).clip(0)
                    if split == "train":
                        error_train.append(adverse)
                        j = plant.jac(a, nominal, None)
                        e = np.repeat(local_error(plant, a, history), 3)
                        train.append((y[0] + j @ (-0.1 * a), j * e, n))
                    else:
                        error_val.append(adverse)
                        validations.append(
                            (plant, a, local_error(plant, a, history), power)
                        )
    # Per-node scales from training, one joint (all nodes / five seconds)
    # multiplier from validation. The guarantee is empirical on these anchors.
    scale = np.maximum(np.quantile(error_train, 0.9, axis=0), 1e-5)
    mult = np.quantile(
        (np.asarray(error_val) / scale).max(1), 1 - RISK, method="higher"
    )
    base = np.stack([item[0] for item in train])
    jac = np.stack([item[1] for item in train])
    n = train[0][2]
    weights = np.ones(base.shape[1] - 1)
    weights[:n] = 400.0
    weights[n:] = 5.0

    def objective(k):
        y = base + jac @ k
        slack = np.minimum(0, y[:, 1:]) * weights
        loss = np.mean(y[:, 0] / 50 + np.sum(slack**2, axis=1)) + 0.001 * (k @ k)
        adj = np.column_stack((np.full(len(y), 1 / 50), 2 * slack * weights))
        grad = np.einsum("ij,ijk->k", adj, jac) / len(y) + 0.002 * k
        return loss, grad

    opt = minimize(
        objective,
        np.zeros(54),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-15.0, 15.0)] * 54,
        options={"maxiter": 400, "ftol": 1e-9},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    # Lock a scalar gain multiplier using observed joint violation frequency
    # on held-out calibration anchors. Test rollout remains fully chronological.
    from hpt.physics.safety import disk

    candidates = []
    for factor in (0.25, 0.5, 1.0, 1.5, 2.0):
        flags, costs = [], []
        for plant, a, e, power in validations:
            candidate = disk(0.9 * a + factor * opt.x * np.repeat(e, 3))[0]
            y = plant.evaluate(candidate, power)
            flags.append(y[:, 1 : 1 + n].min() < 0)
            costs.append(y[:, 0].mean())
        candidates.append((float(np.mean(flags)), float(np.mean(costs)), factor))
    risk, _, factor = min(candidates, key=lambda row: (max(0, row[0] - RISK), row[1]))
    return dict(
        gain=factor * opt.x.reshape(18, 3),
        band=scale * mult,
        gain_candidates=np.array(candidates),
        gain_factor=factor,
        gain_calibration_risk=risk,
        train_anchors=len(train),
        validation_anchors=len(error_val),
        empirical_coverage=np.mean((np.asarray(error_val) <= scale * mult).all(1)),
        risk=RISK,
        gain_objective=opt.fun,
    )


def run_window(job):
    """Run either a calibrated controller or a selected neural seed on one window."""
    method, row, cycles, output, seed = job
    split, key = row["split"], row["id"]
    folder = str(seed) if seed is not None else method
    target = output / folder / split / (key + ".json")
    if target.exists():
        return json.loads(target.read_text())

    torch.set_num_threads(1)
    with threadpool_limits(1), torch.inference_mode():
        model, reference_net = plant_model(), forecast_net()
        with np.load(TRAJECTORIES / (split + ".npz")) as archive:
            trajectory = Trajectory.from_archive(archive, key, row["slot"], model, reference_net)
        record = dict(split=split, id=key, date=int(row["date"]))
        if seed is None:
            with np.load(FIT) as calibration:
                controller = METHODS[method](calibration)
            predictor = reference_net
            record.update(method=method, cycles=cycles)
        else:
            actor, predictor, epoch = selected_networks(method, seed, model)
            controller = NeuralController(actor)
            record.update(seed=seed, epoch=epoch)

        def predict(history):
            return predictor(tensor(history[None])).numpy()[0]

        def reference(history):
            return reference_net(tensor(history[None])).numpy()[0]

        metrics = replay_window(
            trajectory, controller, IEEE123Feeder(), predict, reference,
            cycles=cycles, count_outcomes=seed is None,
        )
        record.update(metrics)

    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as tmp:
        json.dump(record, tmp, default=float)
    os.replace(tmp.name, target)
    return record


def replay_joint(args):
    if args.workers < 1:
        raise ValueError("Expected positive worker count")
    splits = ("test_may", "test_september")
    verify_trajectory_archives(splits)
    rows = read_manifest().query("split in @splits").to_dict("records")
    jobs = [
        ("joint", row, CYCLES, OUT / "joint_replay", seed)
        for row in rows for seed in SPEC["seeds"]
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_window, jobs))
    print(f"Replayed {len(jobs)} selected joint seed/windows")


def main(args):
    if (
        args.workers < 1
        or not 1 <= args.cycles <= CYCLES
        or (args.windows is not None and args.windows < 1)
    ):
        raise ValueError("Invalid workers / cycles / windows")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        verify_trajectory_archives(("train", "validation", *args.splits))
        if not FIT.exists():
            with torch.inference_mode():
                info = calibrated_parameters()
            with NamedTemporaryFile(dir=OUT, delete=False) as tmp:
                np.savez(tmp, **info)
            os.replace(tmp.name, FIT)
        output = OUT / sha(FIT)[:12] / f"cycles_{args.cycles}"
        jobs = []
        manifest = read_manifest()
        for split in args.splits:
            rows = manifest.query("split==@split")
            for row in rows.head(args.windows or len(rows)).to_dict("records"):
                for method in args.methods:
                    jobs.append((method, row, args.cycles, output, None))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_window, jobs))
    data = pd.DataFrame(results)
    metrics = [
        "kwh",
        "voltage_s",
        "overload_s",
        "vpeak",
        "opeak",
        "ms_p50",
        "ms_p95",
        "issued",
        "timeout",
        "solver_error",
        "rejected",
    ]
    summary = (
        data.groupby(["method", "split", "date"])[metrics]
        .mean()
        .groupby(["method", "split"])
        .mean()
    )
    label = (
        "_".join(args.splits)
        + "_"
        + "_".join(args.methods)
        + "_"
        + str(args.windows or "all")
    )
    summary.to_csv(output / (label + "_summary.csv"))
    print(summary.to_string(), flush=True)
