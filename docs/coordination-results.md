# What the shared-port comparisons show

**S14 reduced the worst observed overload relative to S13 and enhanced analytic SOCP. It spent more seconds overloaded than either.** S12 had a smaller peak and lower mean losses than selected S14. These are development comparisons, with no claim of a consistent safety or energy advantage.

## The same 138 development windows

The table uses [the S14 comparison](../results/coordination/s14/windows_90.csv). For each learned method there are 690 windows (five paired seeds × 138 dates). Enhanced SOCP has one run per date. The last row uses the extra 690 final-checkpoint evaluations from [the paired file](../results/coordination/s14/checkpoint_windows_90.csv), which also contains the same 690 selected rows. Count those selected rows only once.

| Controller | Voltage (s) | Excursion (p.u.·s) | Overload (s) | Worst excess | Loss (kWh) | Sampled median / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Enhanced SOCP | 13.239 | 0.01835 | 4.428 | 23.813% | 72.94210 | 61.74 / 204.22 |
| S12 | 13.487 | 0.01976 | 3.523 | 4.273% | 72.94142 | 48.84 / 92.07 |
| S13 | 13.480 | 0.01958 | 1.552 | 8.966% | 73.00508 | 50.82 / 120.44 |
| S14 selected | 13.475 | 0.02002 | 8.938 | 5.376% | 72.94519 | 56.59 / 159.57 |
| S14 last | 13.583 | 0.02042 | 6.164 | 4.091% | 72.94412 | — |

Times are the 138 matched `sampled` calls per method in [timing.csv](../results/coordination/s14/timing.csv). The separate `miss` sample targets difficult conditions. Neither is a pooled latency distribution over all replay cycles.

Every five seconds the controller returns a joint command for six devices, three phases and three controls per phase. The measured runtime determines the first whole second at which a changed command can take effect. At or beyond five seconds the previous command persists. The learned controller has no additional online rejection or search stage. Each second is scored under observed inputs with nonlinear AC and converter losses. Counts are seconds with any violation, not sums over buses. Peak is the maximum fractional excess over all dates and seeds, displayed as a percentage. Other physical outcomes are means per window. Runtime differences can change the closed loop even with identical model weights.

## Selection and uncertainty

The 20-minute prefix is scored separately. For each seed, the three limits on mean voltage duration, mean excursion and mean overload duration are 33.8375 s, 0.18974 p.u.·s and 35.092 s. The maximum allowed overload fraction is 0.00097073 (about 0.0971%). Exact values are in [coordination.json](../configs/coordination.json). **0/5 selected S14 models passed all four criteria.** The 90-minute peak is a separate stress result.

| Seed | 11 | 23 | 37 | 53 | 71 |
|---|---:|---:|---:|---:|---:|
| S12 selected epoch | 4 | 4 | 11 | 4 | 4 |
| S13 selected epoch | 0 | 0 | 0 | 0 | 0 |
| S14 selected epoch | 25 | 10 | 1 | 15 | 0 |
| S14 final epoch | 33 | 18 | 10 | 23 | 10 |

Epoch zero is the inherited initialization. The [epoch batch means](../results/coordination/s14/updates_mean.csv) track the actual optimized objective. [Curves](../results/coordination/s14/curves.csv) also provide fixed training and development probes and 24-date closed-loop selection metrics. A lower training objective does not imply fewer seconds overloaded. Epoch means use no smoothing. Adaptive weights and different batches affect comparability across epochs.

`run.py report` also computes S14 minus each reference by first averaging within date, then resampling 138 dates 5,000 times. Its 2.5% and 97.5% quantiles describe variation across these dates. For 90-minute energy versus enhanced SOCP, the mean change was +0.00309 kWh (interval −0.00392 to +0.00935). The paired peak statistic describes the mean of per-date peaks, distinct from the global worst case in the table. Selection used 24 of these dates, so these intervals are descriptive.

## Earlier comparisons

These are independent timed runs of the same development panel. Use each panel's own reference, including its own S12 results.

| Archive | Question | Example 90-minute outcome |
|---|---|---|
| [S12](../results/coordination/s12/windows_90.csv) | How do S9, S11, S12 and successive QP compare? | S12 averaged 3.53 seconds overloaded versus 7.47 for S9 and 61.31 for QP. |
| [S12 solver panel](../results/coordination/s12_p0/windows_90.csv) | Does a non-learned optimizer suffice? | Analytic SOCP averaged 12.93 seconds of voltage violations versus 13.48 for S12, with a higher peak overload. Margin QP and AC-OPF are also included. |
| [S13](../results/coordination/s13/windows_90.csv) | How do directional sharing and first-feasible IPOPT behave? | S13 averaged 1.54 seconds overloaded versus 3.52 for S12. Its worst overload increased. |

These comparisons include forecast design, solver implementation and release timing. They do not isolate the causal effect of a neural component or establish an intrinsic failure of a solver family.
