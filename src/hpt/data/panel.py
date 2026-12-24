"""Locked G3 inputs. No local research tree or writable reference data required."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from hpt.config import CHECKPOINTS, DATA, RISK, ROOT, RUNS, SCORES, VERSIONS

INPUTS = DATA / "coordination"
WEIGHTS = CHECKPOINTS / "coordination"
WORK = RUNS / "coordination"
TRADITIONAL = (
    "Droop",
    "Sensitivity",
    "QP",
    "MarginQP",
    "AnalyticSOCP",
    "EnhancedSOCP",
    "ACOPF",
    "FirstIPOPT",
)


def settings(version="s14"):
    def load(name):
        return json.loads((ROOT / "configs" / (name + ".json")).read_text())

    if version.lower() not in VERSIONS:
        raise ValueError(version)
    return load("coordination") | load(version.lower())


@lru_cache(1)
def manifest():
    rows = pd.read_csv(INPUTS / "manifest.csv").set_index("id", verify_integrity=True)
    if rows.date.nunique() != 589 or rows.split.value_counts().to_dict() != {
        "train": 451,
        "validation": 138,
    }:
        raise ValueError("Expected one window per Oahu date in the frozen split")
    if rows.monitor.sum() != 24 or (rows.monitor & (rows.split != "validation")).any():
        raise ValueError("Invalid selection subset")
    return rows


def dates(split):
    df = manifest()
    return df.index[df.monitor if split == "monitor" else df.split == split].tolist()


@lru_cache(1)
def context():
    import torch

    from hpt.forecasting.solar import build_pv
    from hpt.physics.ieee123 import plant_model

    torch.set_num_threads(1)
    net = build_pv("tcn")
    net.load_state_dict(
        torch.load(WEIGHTS / "tcn.pt", map_location="cpu", weights_only=True)
    )
    return plant_model("G3"), net.eval()


def observations(archive, key, split):
    from hpt.data.trajectories import make_index

    row = manifest().loc[key]
    if row.split != split:
        raise ValueError(f"{key} is not a {split} window")
    return make_index(
        archive[key + "_pv"], int(row.slot), 240 if split == "train" else 1080
    )


class Window:
    def __init__(self, key, model, split):
        self.key = key
        with np.load(INPUTS / (split + ".npz")) as archive:
            self.data = observations(archive, key, split)
            self.taps = tuple(archive[key + "_taps"])
            self.initial = archive[key + "_initial"].astype(float)
        self.model = model
        self.frames = {}

    def frame(self, i):
        from hpt.physics.power_flow import BatchAC

        slot = int(self.data["slot"][i])
        if slot not in self.frames:
            self.frames[slot] = BatchAC(self.model, slot, self.taps)
        return self.frames[slot]


def summarize_days(days):
    metrics = {k: float(np.mean([r[k] for r in days])) for k in SCORES}
    metrics["overload_peak"] = max(d["overload_peak"] for d in days)
    metrics["eligible"] = all(
        metrics[k] <= b for k, b in zip(RISK, settings()["caps"], strict=True)
    )
    return metrics
