# IEEE123 six-HPT classical comparisons

Each method acts on the same 86 held-out 90-minute windows. The May set contains four new dates and eleven windows. The September set contains 75 new windows from thirty historically used dates. The baseline implementation and reproduction commands are in [the experimental protocol](../../docs/classical-baselines.md).

The server is an AMD EPYC 7713 CPU system. NumPy 1.26.4, SciPy 1.16.3, pandas 2.2.3 and PyTorch 2.3.1 were used with one numerical thread per worker. We ran 32 baseline workers and 16 neural replay workers. All three published joint seeds were replayed on CPU with the original weights and executor. These are timing measurements on a shared server. Each window starts from its archived initial command. No neural weights were updated.

The gain and OPF calibrations use 408 training and 54 validation operating points. Of five gain multipliers, 1.5 selected the lowest calibration cost among those with the least violation. Even this setting had 12 of 54 five-second calibration periods with a voltage violation. The OPF voltage-error band covered 52 of 54 calibration periods across all monitored bounds and seconds. Coverage of forecast error at a calibration anchor and closed-loop voltage compliance are distinct quantities.

The date-balanced summaries use kWh per 90 minutes, seconds in violation or overload per 90 minutes, and milliseconds per decision. Positive differences in the paired tables indicate that the baseline measured higher than joint DFL. The reported P50 and P95 are window percentiles averaged over dates. The September intervals resample three-day circular blocks and condition on the three selected neural seeds.

- `comparison.csv` gives paired baseline and joint differences. Each complete comparison includes every expected window for its split.
- `window_metrics.csv` contains the underlying strategy/seed/window measurements.
- `*_minus_joint_by_date.csv` and `september_paired_intervals.csv` contain date-paired differences.
- `classical_1123_final.tgz` preserves the per-window server records. `calibration.npz` contains the gains, candidate calibration scores, empirical voltage bands and coverage.

## Findings

All 258 traditional-controller windows and all 258 locked DFL seed/windows completed. The table uses September date means.

| Method | Loss (kWh/90 min) | Voltage violation (s/90 min) | HPT overload (s/90 min) | Window P50 / P95 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Joint DFL | 74.668 | 438.2 | 189.3 | 15.8 / 24.8 |
| Online feedback optimization | 75.519 | 304.1 | 270.0 | 8.7 / 10.6 |
| Incremental gains | 77.736 | 3328.7 | 396.6 | 7.3 / 7.7 |
| Empirical chance-constrained AC-OPF | 74.448 | 108.5 | 190.1 | 349.0 / 2734.2 |

Relative to joint DFL, chance OPF reduced voltage violations by 329.7 seconds per window (date-block 95% interval 188.7–485.7 seconds saved). Its mean loss was 0.220 kWh lower; the paired interval for OPF minus DFL was −0.427 to +0.029 kWh. The DFL median decision time was approximately 22 times shorter. Both ran with a five-second deadline. OFO achieved faster decisions and fewer voltage-violation seconds than DFL, with higher loss and longer overload duration. The gain controller had only about five commands accepted and issued per 1,080 decisions on average in September under the shared acceptance rule. These comparisons describe achieved operating points. May, with four dates, is descriptive.
