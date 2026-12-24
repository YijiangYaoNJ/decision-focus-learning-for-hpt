"""Causal one-second actuator clock for five-second dispatch intervals."""

from math import ceil, isfinite
from typing import NamedTuple

import numpy as np

PERIOD = 5
CHANGE = 1e-6


class Release(NamedTuple):
    command: np.ndarray
    issued: bool
    lag: int
    changed_s: float


def select_release(old, proposal, certified, ready_s, clock="actual"):
    """changed_s records an online-ready candidate even if alignment withholds it."""
    if clock not in ("actual", "aligned", "label", "paired-label"):
        raise ValueError(f"Unknown release clock: {clock}")
    if clock == "paired-label" and ready_s >= 1:
        raise RuntimeError(
            "Offline 1s-clock label no longer matches measured computation; stop for audit."
        )
    changed = certified and np.max(np.abs(proposal - old)) > CHANGE
    online = changed and isfinite(ready_s) and 0 <= ready_s < PERIOD
    changed_s = ready_s if online else float("nan")
    if clock in ("label", "paired-label") and changed:
        return Release(proposal, True, 1, changed_s)
    if online and (clock == "actual" or ready_s <= PERIOD - 1):
        lag = ceil(ready_s) if clock == "actual" else PERIOD - 1
        return Release(proposal, True, lag, changed_s)
    return Release(old, False, PERIOD, changed_s)


def applied_cycle(old, release):
    return np.where(np.arange(5)[:, None] < release.lag, old, release.command)
