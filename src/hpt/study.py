"""The coordination study shares run.py with the original forecast/actor experiments."""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from hpt.config import LEARNED, PANELS, RUNS, VERSIONS


def configure(subs, replay, training):
    prepare = subs.add_parser(
        "prepare", help="Build G3 training and monitor labels from locked inputs"
    )
    prepare.add_argument(
        "--windows", type=int, help="Limit each split, for smoke tests"
    )
    training.add_argument("--config", choices=VERSIONS)
    training.add_argument("--seed", type=int)
    training.add_argument(
        "--smoke", action="store_true", help="Separate one-date CUDA integration test"
    )
    evaluate = subs.add_parser(
        "evaluate", help="Time and replay a G3 panel or an individual method"
    )
    evaluate.add_argument("--windows", type=int)
    evaluate.add_argument("--seed", type=int)
    for cmd in (evaluate, replay):
        cmd.add_argument(
            "--config",
            choices=(*VERSIONS, *PANELS),
            default="comparison" if cmd is evaluate else None,
        )
        cmd.add_argument(
            "--method",
            help="Override panel, e.g. S9, S11, S14, QP, EnhancedSOCP, FirstIPOPT",
        )
        cmd.add_argument(
            "--role", choices=("initial", "selected", "last"), default="selected"
        )
        cmd.add_argument(
            "--date", help="Window identifier from data/coordination/manifest.csv"
        )
        cmd.add_argument("--cycles", type=int, default=1080)
        cmd.add_argument("--checkpoint", type=Path)
    for cmd in (prepare, training, evaluate, replay):
        cmd.add_argument(
            "--workers", type=int, default=1, help="Independent date workers"
        )
    report = subs.add_parser(
        "report", help="Rebuild G3 reference tables or aggregate a fresh replay"
    )
    report.add_argument("--input", type=Path, help="Fresh windows.csv")
    report.add_argument("--plot", action="store_true")


def run(args, parser):
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "1"
    work = RUNS / "coordination"
    if args.command == "report":
        import pandas as pd

        from hpt.evaluation.report import aggregate, archived

        if args.input:
            result = aggregate(pd.read_csv(args.input))
            result.to_csv(args.input.with_name("summary.csv"), index=False)
        else:
            result = archived(work / "tables", args.plot)
        print(result.to_string(index=False))
        return
    from hpt.data.panel import TRADITIONAL, dates, settings

    seeds = settings()["seeds"]
    if getattr(args, "seed", None) is not None:
        if args.seed not in seeds:
            parser.error(f"Choose a seed from {seeds}")
        seeds = [args.seed]
    if args.workers < 1 or (
        getattr(args, "windows", None) is not None and args.windows < 1
    ):
        parser.error("Window and worker counts must be positive")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        if args.command == "prepare":
            from hpt.training.labels import CACHE, prepare_day

            CACHE.mkdir(parents=True, exist_ok=True)
            jobs = [
                (k, split)
                for name, split in (("train", "train"), ("monitor", "validation"))
                for k in dates(name)[: args.windows]
            ]
            for i, key in enumerate(pool.map(prepare_day, jobs), 1):
                print(i, len(jobs), key, flush=True)
        elif args.command == "train":
            import torch

            from hpt.training.coordination import fit

            if len(args.gpus) != 1 or not 0 <= args.gpus[0] < torch.cuda.device_count():
                parser.error("Choose one visible CUDA device per process")
            root = work / ("smoke" if args.smoke else "training") / args.config
            for seed in seeds:
                fit(
                    args.config,
                    seed,
                    f"cuda:{args.gpus[0]}",
                    pool,
                    root,
                    smoke=args.smoke,
                )
        else:
            from hpt.evaluation.coordination import evaluate

            if args.method and args.method not in LEARNED + TRADITIONAL:
                parser.error(f"Choose from {LEARNED + TRADITIONAL}")
            if not 1 <= args.cycles <= 1080:
                parser.error("Use 1 to 1080 cycles")
            if (
                args.method
                and args.config in VERSIONS
                and args.method != args.config.upper()
            ):
                parser.error("Use a matching method and configuration")
            if args.checkpoint and args.role != "selected":
                parser.error("--checkpoint replaces the published model. Omit --role.")
            target = args.method or args.config.upper()
            if args.role != "selected" and not (
                target == "S14" or (target in ("S12", "S13") and args.role == "initial")
            ):
                parser.error("Initial states exist for S12–14, last states for S14")
            folder = work / "replay" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder.mkdir(parents=True)
            print(folder, flush=True)
            evaluate(args, folder, pool)
