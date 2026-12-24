"""Compare complete common windows to archived neural replays, weighting each date equally."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hpt.config import CYCLES, REFERENCE
from hpt.control.baselines import METHODS
from hpt.data.trajectories import read_manifest
from hpt.evaluation.tables import METRICS, september_block_means


def report(root, joint_replays=None):
    root = Path(root)
    manifest = read_manifest()
    choices = json.loads((REFERENCE / "selection.json").read_text())
    summary, windows, intervals = [], [], []
    for split in ("test_may", "test_september"):
        expected = set(manifest.loc[manifest.split == split, "id"])
        for method in METHODS:
            files = sorted((root / method / split).glob("*.json"))
            if not files:
                continue
            data = pd.DataFrame(json.loads(f.read_text()) for f in files)
            ids = set(data.id)
            if (
                len(ids) != len(data)
                or not ids <= expected
                or not (data.cycles == CYCLES).all()
            ):
                raise ValueError(f"Invalid {method} {split} window records")
            if (
                not np.isfinite(data[METRICS]).all().all()
                or (data[METRICS] < 0).any().any()
                or (data.ms_p95 < data.ms_p50).any()
                or (data[["voltage_s", "overload_s"]] > CYCLES * 5).any().any()
                or set(data.method) != {method}
                or set(data.split) != {split}
            ):
                raise ValueError("Invalid physical metrics or mislabeled baseline")
            for row in data.itertuples():
                if row.issued + row.rejected + row.timeout + row.solver_error != CYCLES:
                    raise ValueError(row.id)
            neural = []
            for name, epoch in choices.items():
                if not name.startswith("joint_"):
                    continue
                if joint_replays is None:
                    raw = pd.read_csv(REFERENCE / name / f"{split}_{epoch}.csv")
                else:
                    seed = int(name.split("_")[1])
                    raw = pd.DataFrame(
                        json.loads(
                            (
                                Path(joint_replays)
                                / str(seed)
                                / split
                                / (key + ".json")
                            ).read_text()
                        )
                        for key in sorted(ids)
                    )
                    if (
                        set(raw.seed) != {seed}
                        or set(raw.epoch) != {epoch}
                        or set(raw.id) != ids
                        or set(raw.split) != {split}
                    ):
                        raise ValueError("Joint control pairing mismatch")
                matched = raw.loc[raw.id.isin(ids)]
                if matched.id.duplicated().any() or set(matched.id) != ids:
                    raise ValueError(f"Incomplete or duplicate pairing for {name} {split}")
                neural.append(
                    matched[["id", "date", *METRICS, "issued"]]
                )
                windows.append(
                    neural[-1].assign(
                        method="joint", split=split, seed=int(name.split("_")[1])
                    )
                )
            joint = pd.concat(neural).groupby(["id", "date"]).mean()
            windows.append(data.assign(seed="deterministic"))
            baseline = data.set_index(["id", "date"]).sort_index()
            if not baseline.index.equals(joint.index):
                raise ValueError("Missing paired neural record")
            comparable = ["kwh", "voltage_s", "vpeak", "overload_s", "opeak", "issued"]
            if joint_replays is not None:
                comparable.extend(["ms_p50", "ms_p95"])
            daily = (baseline[comparable] - joint[comparable]).groupby("date").mean()
            daily.to_csv(root / f"{method}_{split}_minus_joint_by_date.csv")
            if split == "test_september" and ids == expected:
                bounds = np.quantile(september_block_means(daily), [0.025, 0.975], axis=0)
                intervals.extend(
                    dict(
                        method=method,
                        metric=key,
                        delta=daily[key].mean(),
                        lower=lo,
                        upper=hi,
                    )
                    for key, lo, hi in zip(daily, bounds[0], bounds[1])
                )
            means = (
                baseline[METRICS + ["issued", "timeout", "rejected", "solver_error"]]
                .groupby("date")
                .mean()
                .mean()
            )
            summary.append(
                dict(
                    method=method,
                    split=split,
                    windows=len(ids),
                    expected=len(expected),
                    complete=(ids == expected),
                    dates=len(daily),
                    joint_source="same_machine" if joint_replays else "archive",
                    **means.to_dict(),
                    **{"minus_joint_" + k: v for k, v in daily.mean().items()},
                )
            )
    if not summary:
        raise ValueError("No full-length completed windows under this path")
    table = pd.DataFrame(summary)
    table.to_csv(root / "comparison.csv", index=False)
    pd.concat(windows, ignore_index=True).drop_duplicates(
        ["split", "method", "seed", "id"]
    ).to_csv(root / "window_metrics.csv", index=False)
    if intervals:
        pd.DataFrame(intervals).to_csv(
            root / "september_paired_intervals.csv", index=False
        )
    print(table.to_string(index=False))
