# Model-based comparators on the six-HPT IEEE123 feeder

Run `python run.py baselines --workers 4` for all three methods on both test splits. Run `python run.py baselines --splits validation --windows 1 --cycles 4` for a short installation check. All solvers use CPU; set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 before launching workers. Use comparable CPU allocations for timing studies.

| Method | What is optimized | Measurements and constraints |
| --- | --- | --- |
| ofo | Centralized incremental primal-dual feedback with a loss gradient and accumulating constraint multipliers | Re-evaluates the previous issued action under current PV. Reuses the operating-point Jacobian within one load/tap frame until the action moves by 0.10 normalized units. Projects each proposal into the command disk and box. |
| gain | 54 offline-fitted gains, one per station, phase and actuator; L-BFGS-B minimizes linearized loss plus voltage and capability penalties. Validation selects a global multiplier. | Local phase-voltage error updates all three controls from 90% of their last issued values. Upper and lower command bounds and the series disk apply. |
| chance_opf | Reduced-space nonlinear AC-OPF with empirical, simultaneous voltage margins. SLSQP minimizes network plus converter loss at mean nominal PV over the held interval. | Warm-starts from the previous action. Computes per-bound scales on training data, then uses the validation 95th percentile of the maximum normalized adverse margin error across nodes and seconds. Retains the lowest-loss feasible iterate found within the solve; one proposed action goes to the common executor. |

These are HPT adaptations of [online feedback optimization](https://doi.org/10.1109/TPWRS.2025.3585607), [incremental Volt/Var gain design](https://doi.org/10.1109/TPWRS.2025.3569572) and [chance-constrained unbalanced AC-OPF](https://arxiv.org/abs/2207.09520). The risk target is empirical. Calibration at sampled initial commands does not establish a distribution-free coverage guarantee for new commanded actions. The gain calibration selects the cheapest candidate meeting the 5% target, or the least violating candidate if none qualify. A multiplier selected this way does not guarantee compliance in replay.

## Protocol

- Use the 68 expanded training trajectories and nine validation trajectories. Sample six predetermined cycles per window for offline fitting (408 train and 54 validation anchors). Every anchor uses that window's initial command, the selected cycle's load, PV and taps. The gain fit uses a linearization at these anchors; candidate multipliers are evaluated with nonlinear AC on the five realized samples. The OPF error scales distinguish the two bounds for every monitored voltage. Calibration is saved in `runs/classical_v1/calibration.npz`.
- For each test method, start each window from its archived command. Share the frozen site forecast, common independent forecast safety screen, 5-second deadline, 1-second AC replay, and issued-command history. The two feedback laws are measurement-only; the chance OPF explicitly uses the forecast. The deployment interval contains the observed instant and the following four seconds, as in the published replay.
- Count elapsed time from feature/forecast calculation through the common check. If the check rejects a command, the optimizer returns no feasible iterate, or the deadline expires, keep the previously issued command. Record these outcomes separately.
- The test contains 11 May and 75 September 90-minute windows. Write one JSON per completed window under `runs/classical_v1/<calibration hash>/cycles_1080/<method>/<split>/`. Rerunning the same command resumes completed windows. Use a fresh output namespace after changing the algorithm or data. Short validation runs have a separate cycle-count folder.
- `python run.py baselines-report <path-to-cycles_1080>` pairs each available complete window to the same window from all three published joint DFL seeds. The CSV reports baseline minus joint DFL; negative energy or risk differences favor the baseline. Average windows within a date and then give dates equal weight. A partial split is flagged. Cross-machine timings are descriptive; a latency superiority claim requires matched load and hardware. The published joint forecaster includes dispatch training, while the classical methods get the frozen initialization; comparison to the published joint arm measures the whole system.
- For same-machine comparisons run `python run.py baselines-joint --workers 4` and pass `--joint-replays runs/classical_v1/joint_replay` to `baselines-report`. This replays the three validation-selected joint checkpoints through the published neural evaluator. Each pairing uses the same window's mean across the three seeds. Timings include forecasting and checks; the reported latency statistics first compute a percentile within each window and then average over dates.

## Rebuild the published tables without running a solver

From the repository root, extract the original per-window records into the ignored
work directory and regenerate the nine comparison tables. The two archive roots
correspond to the classical and neural jobs on the same server.

```sh
mkdir -p work/archived
tar -xzf results/classical_ieee123/classical_1123_final.tgz -C work/archived
python run.py baselines-report work/archived/ieee123_classical_1123v1/runs/classical_v1/8ca61dfed40e/cycles_1080 --joint-replays work/archived/ieee123_classical_joint_1123/runs/classical_v1/joint_replay
```

The generated tables are written alongside the classical window records.
For a short live replay using the published calibration, copy
`results/classical_ieee123/calibration.npz` to `runs/classical_v1/calibration.npz`
before running the installation check above. Starting without this file refits
the controllers from the training and validation partitions.
