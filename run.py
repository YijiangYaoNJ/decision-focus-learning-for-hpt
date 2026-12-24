"""Public entry points for the locked IEEE123 six-HPT comparison."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from hpt import study
from hpt.config import REFERENCE, SPEC, sha
from hpt.config import RUNS as WORK


def verify():
    for manifest in ("checksums.sha256", "coordination.sha256"):
        for line in (ROOT / manifest).read_text().splitlines():
            expected, name = line.split("  ", 1)
            if sha(ROOT / name) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
    import pandas as pd

    from hpt.evaluation import tables as results

    output = WORK / "tables"
    results.main(output)
    for source in REFERENCE.glob("*.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(source),
            pd.read_csv(output / source.name),
            check_exact=False,
            rtol=1e-9,
            atol=1e-10,
        )
    from hpt.evaluation.report import archived

    archived(WORK / "coordination" / "tables")
    print("Verified legacy tables and coordination panels.")


def replay(args):
    import torch

    from hpt.evaluation.replay import evaluate, selected_networks
    from hpt.physics.ieee123 import plant_model

    torch.set_num_threads(1)
    name = f"{args.arm}_{args.seed}"
    actor, fore, epoch = selected_networks(args.arm, args.seed, plant_model())
    size = "full" if args.windows is None else f"first_{args.windows}"
    output = WORK / "replay" / name / size
    output.mkdir(parents=True, exist_ok=True)
    stats = evaluate(actor, fore, args.split, output, epoch, max_windows=args.windows)
    print(json.dumps(stats, indent=2))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    classic = subs.add_parser(
        "baselines", help="Fit and replay the three IEEE123 model-based comparators"
    )
    classic.add_argument(
        "--methods",
        nargs="+",
        choices=["ofo", "gain", "chance_opf"],
        default=["ofo", "gain", "chance_opf"],
    )
    classic.add_argument(
        "--splits",
        nargs="+",
        choices=["validation", "test_may", "test_september"],
        default=["test_may", "test_september"],
    )
    classic.add_argument("--workers", type=int, default=1)
    classic.add_argument(
        "--cycles",
        type=int,
        default=SPEC["window_seconds"] // SPEC["coordination_seconds"],
    )
    classic.add_argument(
        "--windows", type=int, help="Process the first N windows per split"
    )
    reference = subs.add_parser(
        "baselines-joint", help="Replay the locked joint seeds on the baseline machine"
    )
    reference.add_argument("--workers", type=int, default=1)
    report = subs.add_parser(
        "baselines-report",
        help="Pair full-length baseline windows with the published joint DFL",
    )
    report.add_argument(
        "results",
        type=Path,
        help="Folder containing the three method folders (cycles_1080)",
    )
    report.add_argument(
        "--joint-replays", type=Path, help="Same-machine joint_replay directory"
    )
    subs.add_parser(
        "verify", help="Check artifacts and reproduce the archived metric tables on CPU"
    )
    rep = subs.add_parser(
        "replay", help="Issue commands with a released checkpoint on a test split"
    )
    rep.add_argument("--arm", choices=SPEC["arms"])
    rep.add_argument("--seed", type=int)
    rep.add_argument("--split", choices=("test_may", "test_september"))
    rep.add_argument(
        "--windows", type=int, help="Optional positive limit, in manifest order"
    )
    training = subs.add_parser(
        "train", help="Run all paired arms and validation-based stopping on Linux/CUDA"
    )
    training.add_argument("--gpus", type=int, nargs="+", required=True)
    study.configure(subs, rep, training)
    args = parser.parse_args()
    if args.command == "replay":
        if args.method and not args.config:
            args.config = "comparison"
        if args.config and (args.arm or args.split):
            parser.error("--arm and --split are for the original replay only")
        if not args.config:
            if (
                args.checkpoint
                or args.date
                or args.role != "selected"
                or args.cycles != 1080
                or args.workers != 1
            ):
                parser.error("Use --config or --method to replay a coordination study")
            args.arm = args.arm or "joint"
            args.split = args.split or "test_may"
    if args.command in ("prepare", "evaluate", "report") or getattr(
        args, "config", None
    ):
        return study.run(args, parser)
    if args.command == "replay":
        args.seed = 11 if args.seed is None else args.seed
        if args.seed not in SPEC["seeds"]:
            parser.error("Unknown original experiment seed")
    elif args.command == "train" and (args.seed is not None or args.smoke):
        parser.error("Use --config s12, s13 or s14 with --seed or --smoke")
    if args.command == "baselines-joint":
        from hpt.evaluation.classical import replay_joint

        replay_joint(args)
    elif args.command == "baselines-report":
        from hpt.evaluation.baseline_report import report

        report(args.results, args.joint_replays)
    elif args.command == "baselines":
        from hpt.evaluation.classical import main as compare

        compare(args)
    elif args.command == "verify":
        verify()
    elif args.command == "replay":
        if args.windows is not None and args.windows < 1:
            parser.error("--windows must be positive")
        replay(args)
    else:
        if sys.platform != "linux" or any(i < 0 for i in args.gpus):
            parser.error("Training requires Linux and nonnegative CUDA device indices")
        target = WORK / "retrain"
        target.mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            HPT_TRAIN_OUTPUT=str(target),
            PYTHONPATH=str(ROOT / "src")
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "hpt.training.runner",
                "launch",
                *map(str, args.gpus),
            ],
            env=env,
            check=True,
        )
        from hpt.evaluation import tables as results

        results.main(WORK / "retrained_tables", source=target)


if __name__ == "__main__":
    main()
