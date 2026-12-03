# Ebro Remote Experiment Pipeline

## Run

From the repository root, with the processed Ebro files present:

```bash
bash scripts/rebuttal/run_ebro_all.sh --smoke
bash scripts/rebuttal/run_ebro_all.sh --workers 2
```

The first command runs a reduced isolated smoke test. The second runs the full tuning and evaluation workflow. Re-run the same full command after an interruption to resume; validated jobs and completed stages are reused. The default is two concurrent jobs; increase to at most four with `--workers 4` only if the server has sufficient free memory.

The runner creates `.venv` using Python 3.10 or 3.11 and installs `requirements-ebro-cpu.txt` if the environment lacks the required packages. No GPU, data API credentials, Demetra, SLURM, or `xargs` is needed. It requires package-index access for first-time dependency installation.

## Data And Protocol

The full experiment currently uses only:

- `data/processed/ebro_vGearAndFlag/cpr_gfw_2024.parquet`
- `data/processed/ebro_vGearAndFlag/cpr_gfw_2025.parquet`

The current centralized year selection is 2024-2025. The 2022 and 2023 Ebro files are not used. Preflight checks columns, date bounds, complete daily cell coverage, coordinate identity, duplicates, finite covariates, and nonnegative counts; configs and selections are fingerprinted against these parquet files.

The held-out test weeks remain May 1-7, 8-14, 15-21, 22-28 and November 1-7, 8-14, 15-21, 22-28, 2025. Venice's first validation week pair overlaps test days (May 1-4 and November 1-2); to preserve a strict validation/test boundary, Ebro uses four contiguous seven-day validation weeks wholly before those test windows: April 17-23, April 24-30, October 18-24, and October 25-31. Red-LGCP uses seeds 1-2 for tuning and 1-10 for its test runs. Neural grid searches use seed 0 as in the existing reviewer-1 protocol, then fit final validation/test windows with seeds 1-10. Deterministic baselines are fit once per window.

## Automatic Stages

The Bash entry point validates data, tunes Red-LGCP sequentially (learning rate, spatial lengthscale, temporal lengthscale, then tau), tunes Poisson GLM and Hurdle GLM parameters, and tunes GNN/ConvLSTM variants using validation only. It writes immutable final config snapshots with selected values, generates the 80 Red-LGCP test configs, trains Red-LGCP and all neural variants, creates LAP/GCMP/GLM/Hurdle-GLM predictions, scores Red-LGCP, tunes baseline activity thresholds on validation, and writes test summaries and paired tests.

Each expensive stage is sequential with respect to other stages. Independent jobs within a stage are bounded by `--workers`; BLAS/OpenMP/PyTorch worker threads are constrained to one. Per-run completion requires a valid marker, loadable checkpoint, complete seven-day prediction grid, and parseable core metrics.

## Outputs

Full results are written under `reports/rebuttal/ebro/`:

- `tuning/`: grids, progress checkpoints, selected parameters, validation threshold curve
- `final_configs/`: selected parameter snapshots, per-run Red-LGCP configs, neural run manifest
- `runs/`: model checkpoints, predictions, metrics, and diagnostics
- `baselines/`: predictions, selected thresholds, and per-window metrics
- `scores/`: Red-LGCP likelihood/CRPS scores
- `results/`: per-window metrics, monthly summary, paired tests, and `tables.md`
- `logs/<run-id>/`: stage logs, timings, and per-job logs
- `state/full/`: resume state and run identifier

Smoke outputs are isolated under `reports/rebuttal/ebro_smoke/` and are never mixed with full results.
