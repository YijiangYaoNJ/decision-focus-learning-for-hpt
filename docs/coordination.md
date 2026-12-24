# Reproduce the shared-port study

This study learns how to constrain a joint dispatch. The original [forecast/actor study](../README.md#original-forecast-and-actor-study) uses a different device and release protocol. Run all examples at the repository root. Use a clean environment.

## 1. Inspect the archived evidence

```bash
git clone --depth 1 https://github.com/YijiangYaoNJ/decision-focus-learning-for-hpt.git
cd decision-focus-learning-for-hpt
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
```

Record the commit printed above. No submodules, Git LFS, other checkout, or external data path is required. Only the optional [original migration audit](migration.md) compares two checkouts. Its historical fixtures are never imported by S14.

```bash
python -m pip install numpy==1.26.4 pandas==2.2.3
python run.py verify
python run.py report
```

Verification covers both checksum lists, the original ten reference tables, distinct method/seed/date pairs, both horizons and epoch coverage. The report writes recalculated summaries, eligibility by seed and paired differences under `runs/coordination/tables/`. See [interpretation](coordination-results.md). No neural network inference is involved in this step.

## 2. Replay a published decision

Use Linux and Python 3.12 for the solver stack. Install CPU PyTorch for replay **or** the CUDA wheel in step 3 for training. The IPOPT bridge uses the CasADi 3.7.2 Linux library with MUMPS. The other controllers do not load IPOPT.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests
python run.py report --plot
python run.py replay --config s14 --seed 11 --windows 1 --cycles 240
python run.py evaluate --method EnhancedSOCP --date 20100319_57600 --cycles 240
```

For the first S14 window above (`20100319_57600`), the archive records 15.691099 kWh, zero voltage-violation seconds and zero overload seconds. This is a pipeline check, not evidence about stressed conditions. The unit tests also exercise archived high-overload states with a fixed release second. A live replay measures elapsed time, so crossing a whole-second deadline can change the trajectory.

`--date` takes a manifest ID. `--windows N` takes the first N dates in manifest order. The default is all 138 windows, all five seeds for learned methods, and 1,080 five-second cycles. Start small. A full S14 comparison comprises 2,208 trajectories or 2,384,640 timed decisions. Each replay writes a fresh folder under `runs/coordination/replay/`. Use `python run.py report --input runs/coordination/replay/<run-id>/windows.csv` to summarize it.

| Reproduce | Command | Included methods |
|---|---|---|
| Earlier learned limits | `python run.py evaluate --config s12-panel` | S9, S11, S12, QP |
| Solver comparison | `python run.py evaluate --config s12-p0` | S12, AnalyticSOCP, MarginQP, ACOPF |
| Multistep update | `python run.py evaluate --config s13-panel` | S12, S13, EnhancedSOCP, FirstIPOPT |
| Split relaxations | `python run.py evaluate --config comparison` | S12, S13, S14, EnhancedSOCP |
| Final checkpoint | `python run.py evaluate --config s14 --role last` | S14 final epoch per seed |

`--method` selects a single method. Droop and Sensitivity are also available as control checks. The archived G3 panels do not contain full results for those two. QP uses the point forecast, while the margin QP, analytic cones, IPOPT and learned region controllers use the scenario builder. ACOPF can improve its incumbent until the time budget. FirstIPOPT releases the first feasible change. Compare within the named panel, especially when timing affects the issued command.

Each fresh NPZ contains one row per cycle. `actions` is the retained command, `codes` is solver status and `first_best_s` is populated for solvers that return these timestamps. The eleven columns of `values` are voltage seconds, integrated voltage excursion, overload seconds, peak fractional overload, Wh, elapsed seconds, lag in seconds, issued flag, controller diagnostics (two columns) and maximum change. A missing diagnostic is stored as NaN.

## 3. Rebuild the training data and run S14

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip check
python -c "import torch; assert torch.cuda.is_available(), 'CUDA device required for training'"
python run.py prepare --windows 1
python run.py train --config s14 --seed 11 --gpus 0 --smoke
python run.py replay --config s14 --seed 11 --checkpoint runs/coordination/smoke/s14/S14_11/e1.pt --windows 1 --cycles 2
```

Smoke mode uses the first training and monitor dates, one optimizer update and the normal 240-cycle monitor. It tests the pipeline only. Full runs use a separate output tree.

```bash
python run.py prepare --workers 4
python run.py train --config s14 --gpus 0 --workers 4
```

Preparation reuses complete date caches. Allow about 11 GiB for regenerated labels and geometry, plus space for checkpoints and replays. Use one visible GPU per process. Omit `--seed` for all five in sequence or select 11, 23, 37, 53 or 71. Workers parallelize independent dates. AC adjoints use CUDA, while graph and conic solves, timed release and CPU closed-loop validation retain the reference implementations. Repeating a command resumes from the saved optimizer, schedule and dual state. Use a fresh output root or archive the old run before changing code or inputs. Check the chosen epoch in `runs/coordination/training/s14/S14_11/selection.json`. To evaluate a new run pass the corresponding `eN.pt` with `--checkpoint` and the same version and seed. Without that flag replay always uses the published index.

## 4. What is trained

- [Inputs](../data/coordination/manifest.csv) contain 451 training dates and 138 development dates. The 24 monitor dates are a subset of development. Training archives retain the used 20 minutes plus history. The validation archive retains the full 90 minutes plus history. The manifest describes the source windows before cropping.
- [Label construction](../src/hpt/training/labels.py) rebuilds 48 states per training date and 12 per monitor date using the archived anchor actions, previous commands and matched forecast values. The residual bank excludes the corresponding date fold during training. The six-channel TCN and quantile states are frozen. Online decisions recompute forecasts from history.
- [Dispatch](../src/hpt/control/dispatch.py) builds operating margins and sensitivities from the three-phase feeder. The graph model uses equipment rows and their coupling to predict the coefficients of a concave lower envelope. [Conic dispatch](../src/hpt/control/joint_region.py) jointly chooses the 54 controls. Local linearization and slack mean that the AC constraints can still be violated.
- S9 uses the S8 checkpoint with preventive shunt cones. S11 uses current-based constraints. S12 adds row-specific reserve. S13 adds directional sharing and two future dispatches in training. S14 separates the nominal physical and forecast-risk relaxations and prices local overload. [Checkpoint index](../checkpoints/coordination/index.csv) records all roles. S9 and S11 are replay references. S12, S13 and S14 support retraining from their exact epoch-zero states. S13 and S14 inherit S12, not a random initialization. Reproduction starts at these states, not from pretraining every precursor.
- [Offline feedback](../src/hpt/training/decision.py) combines supervision on AC probes with a physical decision loss, using AC adjoints and a local conic solution derivative. Multistep feedback stops gradients through the relinearized state. It includes a held-command stress calculation. It is not a full derivative through a continuous 90-minute simulation.
- [Training](../src/hpt/training/coordination.py) uses 21,648 training states, batch size 128, 170 updates per epoch and 16 feedback samples per full batch. Epoch zero is eligible. Selection minimizes the largest normalized safety ratio floored at one, then energy, then epoch on the 24-date closed loop. The best available model can still fail the thresholds. The 50-epoch cap, 10-epoch minimum and patience of eight are in [the shared configuration](../configs/coordination.json).

## Extending the study

Keep method-specific code under `src/hpt/control` or `src/hpt/training`. Reuse [window loading](../src/hpt/data/panel.py), [the clock](../src/hpt/control/clock.py), [the feeder](../src/hpt/physics/ieee123.py) and [replay](../src/hpt/evaluation/coordination.py). Extend the existing configuration and method selection in [study.py](../src/hpt/study.py). Historical inputs, protocols and results are read-only. New runs belong in `runs/`. No second project checkout or custom server scripts are required.
