"""Forecast-conditional reserves for the local G3 joint operating region."""

from functools import lru_cache

import numpy as np

from hpt.control.coordination import ResidualPaths
from hpt.control.joint_region import layout
from hpt.control.observations import feature

EQUIPMENT = slice(-112, -18)  # 94 unfolded rows immediately before the disks


@lru_cache(maxsize=2)
def residual_bank(path, exclude=-1):
    with np.load(path) as z:
        mask = z["fold"] != exclude
        return ResidualPaths(z["features"][mask], z["error"][mask])


def row_features(sites, history, rows):
    # No look-ahead measurements. Each source trajectory is evaluated at the
    # previously executed command. Forecast data include seconds 1 through 5.
    unit, kind, phase, _ = layout(tuple(sites))
    a = rows[:, EQUIPMENT]
    scenarios = a[1:].reshape(-1, 5, 94)
    lower = scenarios.min(0).T
    upper = scenarios.max(0).T
    nominal = scenarios[0].T
    now = a[0, :, None]
    history_features = np.r_[
        feature(history),
        np.abs(np.diff(history, axis=0)).sum(0),
        2 * (history[-1] - history[-2]),
    ]
    x = np.column_stack(
        (
            np.eye(5)[kind],
            np.eye(4)[phase],
            np.eye(6)[unit],
            now,
            nominal,
            10 * (nominal - now),
            10 * (nominal - lower),
            10 * (upper - nominal),
            np.broadcast_to(history_features, (94, len(history_features))),
        )
    )
    return x, lower
