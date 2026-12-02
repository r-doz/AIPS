#!/usr/bin/env python3
"""Tune Ebro GNN-hurdle and ConvLSTM variants on the 4 validation weeks.

Outputs selected hyperparameters and then trains all variants on validation/test weeks.
Uses the existing reviewer-1 neural tuning implementation with Ebro configs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

import r1_neural_hurdle as tuning


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["grid", "final", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = ROOT / "reports/rebuttal/ebro"
    tuning.OUT = out
    tuning.PRED_DIR = out / "baselines"
    tuning.HP_DIR = out / "tuning/neural"
    tuning.MODELS = {
        "GNN-hurdle": {
            "kind": "gnn",
            "head": "hurdle",
            "config": "config/rebuttal/ebro_gnn.yaml",
            "grid": {
                "hidden_dim": [16, 32, 64],
                "num_layers": [1, 2, 3],
                "lr": [1e-4, 1e-3, 1e-2, 1e-1],
            },
            "criterion": "relative",
        },
        "ConvLSTM-lag": {
            "kind": "convlstm",
            "head": "poisson",
            "config": "config/rebuttal/ebro_convlstm.yaml",
            "grid": {"seq_length": [3, 7, 14], "lr": [1e-3, 1e-2]},
            "criterion": "mean_ll",
        },
        "ConvLSTM-lag-hurdle": {
            "kind": "convlstm",
            "head": "hurdle",
            "config": "config/rebuttal/ebro_convlstm.yaml",
            "grid": {"seq_length": [3, 7, 14], "lr": [1e-3, 1e-2]},
            "criterion": "mean_ll",
        },
    }
    import os

    os.environ["R1_WORKERS"] = str(args.workers)
    (out / "tuning/neural").mkdir(parents=True, exist_ok=True)
    (out / "baselines").mkdir(parents=True, exist_ok=True)
    if args.stage in ("grid", "all"):
        for name in tuning.MODELS:
            tuning.grid_stage(name, tuning.MODELS[name])
    if args.stage in ("final", "all"):
        tuning.final_stage(list(tuning.MODELS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
