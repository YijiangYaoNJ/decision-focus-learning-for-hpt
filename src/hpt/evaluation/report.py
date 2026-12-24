"""Rebuild the four archived comparisons without installing a solver or PyTorch."""

import numpy as np
import pandas as pd

from hpt.config import LEARNED, PANELS, RISK, ROOT
from hpt.config import SCORES as METRICS
from hpt.data.panel import dates, settings

FILES = ROOT / "results/coordination"


def aggregate(rows):
    if rows.duplicated(["method", "seed", "window", "cycles"]).any():
        raise ValueError("Duplicate method, seed, window and horizon")
    if not np.isfinite(rows[METRICS]).all().all():
        raise ValueError("Invalid physical outcome")
    return rows.groupby(["method", "cycles"], as_index=False).agg(
        dates=("window", "nunique"),
        seeds=("seed", "nunique"),
        **{k: (k, "max" if k == "overload_peak" else "mean") for k in METRICS},
    )


def paired(rows):
    # One record per date. Average seed pairs before resampling dates.
    days = rows.groupby(["method", "window"])[METRICS].mean()
    results = []
    for method in ("S12", "S13", "EnhancedSOCP"):
        diff = days.loc["S14"] - days.loc[method]
        rng = np.random.default_rng(61023)
        ix = rng.integers(len(diff), size=(5000, len(diff)))
        for k in METRICS:
            samples = diff[k].to_numpy()[ix].mean(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975])
            results.append(
                dict(
                    reference=method,
                    metric=k,
                    mean_delta=diff[k].mean(),
                    lower=low,
                    upper=high,
                    improved_dates=int((diff[k] < 0).sum()),
                )
            )
    return pd.DataFrame(results)


def archived(output, plot=False):
    output.mkdir(exist_ok=True, parents=True)
    cfg = settings()
    expected = set(dates("validation"))
    panels = []
    for panel, preset in (
        ("s12", "s12-panel"),
        ("s12_p0", "s12-p0"),
        ("s13", "s13-panel"),
        ("s14", "comparison"),
    ):
        folder = FILES / panel
        if panel != "s12_p0":
            curves = pd.read_csv(folder / "curves.csv")
            updates = pd.read_csv(folder / "updates_mean.csv")
            if set(curves.seed) != set(cfg["seeds"]) or set(updates.seed) != set(
                cfg["seeds"]
            ):
                raise ValueError(f"Incomplete training histories for {panel}")
            if not (updates.steps == 170).all():
                raise ValueError("Missing updates")
            for seed in cfg["seeds"]:
                h = curves[curves.seed == seed]
                np.testing.assert_array_equal(h.epoch, np.arange(len(h)))
                np.testing.assert_array_equal(
                    updates[updates.seed == seed].epoch, h.epoch.iloc[1:]
                )
                if plot:
                    chosen = pd.read_csv(folder / "stability.csv")
                    pos = int(chosen.loc[chosen.seed == seed, "selected"].iloc[0])
                    draw(
                        h.reset_index(drop=True),
                        updates[updates.seed == seed].set_index("epoch").objective,
                        pos,
                        output / f"{panel}_{seed}.png",
                        24,
                    )
        for period, cycles in (("", 240), ("_90", 1080)):
            for label in ["", "checkpoint_"] if panel == "s14" else [""]:
                rows = pd.read_csv(folder / f"{label}windows{period}.csv")
                if label:
                    ref = pd.read_csv(folder / f"windows{period}.csv")
                    cols = ["window", "seed", *METRICS]
                    pd.testing.assert_frame_equal(
                        rows.loc[rows.method == "S14", cols].reset_index(drop=True),
                        ref.loc[ref.method == "S14", cols].reset_index(drop=True),
                    )
                    rows = rows.loc[rows.method == "last"].assign(method="S14")
                if set(rows.method) != ({"S14"} if label else set(PANELS[preset])):
                    raise ValueError(f"Incomplete method list for {panel}")
                if not rows.cycles.eq(cycles).all():
                    raise ValueError("Wrong replay horizon")
                for method, group in rows.groupby("method"):
                    seeds = cfg["seeds"] if method in LEARNED else [0]
                    if set(zip(group.seed, group.window)) != {
                        (s, w) for s in seeds for w in expected
                    }:
                        raise ValueError(f"Incomplete panel {panel}/{method}")
                table = aggregate(rows)
                table.insert(0, "panel", panel + ("_last" if label else ""))
                panels.append(table)
                if panel == "s14" and not label:
                    paired(rows).to_csv(output / f"paired_{cycles}.csv", index=False)
                if cycles == 240:
                    scores = rows.groupby(["method", "seed"])[RISK].mean()
                    scores["overload_peak"] = rows.groupby(
                        ["method", "seed"]
                    ).overload_peak.max()
                    scores["eligible"] = (scores[RISK] <= cfg["caps"]).all(axis=1)
                    scores.to_csv(output / f"{panel}_{label}eligibility.csv")
    result = pd.concat(panels, ignore_index=True)
    result.to_csv(output / "summary.csv", index=False)
    return result


def draw(h, batch, pos, path, count):
    """One panel per quantity so a change of units cannot hide a tradeoff."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 4, figsize=(15, 6), layout="constrained")
    fields = [
        ("loss", "Mean batch objective"),
        ("train_objective", "Fixed train objective"),
        ("dev_objective", "Fixed dev objective"),
        ("loop_kwh", "Energy loss (kWh)"),
        ("loop_voltage_s", "Voltage excursion (s)"),
        ("loop_voltage_area", "Severity (pu s)"),
        ("loop_overload_s", "Overload (s)"),
        ("loop_overload_peak", "Worst excess (%)"),
    ]
    for ax, (k, name) in zip(axes.flat, fields):
        if k == "loss" and batch.empty:
            ax.set_axis_off()
            continue
        y = batch if k == "loss" else h[k]
        if k == "loop_overload_peak":
            y = y * 100
        ax.plot(
            y.index, y, ".-", color="#036966" if k.startswith("loop") else "#305784"
        )
        ax.axvline(pos, color="#ba4a10", lw=1, ls="--")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_title(name, loc="left", fontsize=11)
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"{h.iloc[0]['method']}   /   Seed {h.iloc[0]['seed']}   /   Epochs, no smoothing   /   {count} closed-loop dates, 20 min   /   Selected epoch {pos}"
    )
    fig.savefig(path.with_suffix(".tmp.png"), dpi=125)
    plt.close(fig)
    (path.with_suffix(".tmp.png")).replace(path)
