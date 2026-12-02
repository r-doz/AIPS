#!/usr/bin/env python3
"""Generate validation/test predictions for all Ebro baselines.

Models: LAP, GCMP, Poisson GLM, Hurdle GLM, GNN, GNN-hurdle,
ConvLSTM-lag, and ConvLSTM-lag-hurdle.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

from r1_common import (
    ALL_WEEKS,
    SEEDS,
    VAL_WEEKS,
    cell_key,
    hurdle_mean,
    hurdle_scores,
    load_module,
)
from r1_neural import load_cfg, make_tasks, run_tasks

OUT = ROOT / "reports/rebuttal/ebro"
PRED = OUT / "baselines"
GLM_CONFIG = ROOT / "config/rebuttal/ebro_glm.yaml"
GNN_CONFIG = "config/rebuttal/ebro_gnn.yaml"
CONVLSTM_CONFIG = "config/rebuttal/ebro_convlstm.yaml"


def panel() -> pd.DataFrame:
    base = ROOT / "data/processed/ebro_vGearAndFlag/cpr_gfw"
    df = pd.concat(
        [pd.read_parquet(ROOT / f"{base}_{year}.parquet") for year in (2024, 2025)],
        ignore_index=True,
    )
    df["date"] = pd.to_datetime(df["date"])
    df["ci"], df["cj"] = cell_key(df.longitude, df.latitude)
    return df.sort_values(["ci", "cj", "date"]).reset_index(drop=True)


def lap_gcmp(df: pd.DataFrame) -> list[pd.DataFrame]:
    p = df.copy()
    g = p.groupby(["ci", "cj"])["ais_vessels_count"]
    p["LAP"] = g.shift(1)
    p["GCMP"] = (g.cumsum() - p["ais_vessels_count"]) / p.groupby(
        ["ci", "cj"]
    ).cumcount()
    out = []
    from r1_common import TEST_WEEKS

    weeks = [("val",) + w for w in VAL_WEEKS] + [("test",) + w for w in TEST_WEEKS]
    for model in ("LAP", "GCMP"):
        for split, name, start, end, month in weeks:
            q = p[(p.date >= start) & (p.date <= end)].copy()
            out.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "seed": 1,
                        "split": split,
                        "week": name,
                        "month": month,
                        "date": q.date,
                        "ci": q.ci,
                        "cj": q.cj,
                        "y": q.ais_vessels_count.astype(float),
                        "rate": q[model],
                    }
                )
            )
    return out


def glm_predictions() -> pd.DataFrame:
    mod = load_module("ebro_glm", str(ROOT / "scripts/14_train_window_poisson_glm.py"))
    cfg = yaml.safe_load(GLM_CONFIG.read_text())
    raw = mod.load_parquet_years(str(ROOT / cfg["parquet_path"]), cfg["years"])
    raw["date"] = pd.to_datetime(raw["date"])
    if cfg.get("lag_features") is None:
        cfg["lag_features"] = {
            "enabled": True,
            "mode": "observed_past",
            "target_col": "ais_vessels_count",
            "date_col": "date",
            "cell_cols": ["longitude", "latitude"],
            "cell_lags": [1, 7],
            "cell_rolling_windows": [7],
            "daily_total_lags": [1, 7],
            "daily_total_rolling_windows": [7],
            "fillna_value": 0.0,
        }
    win, feats = mod.build_window_dataframe(raw, cfg)
    ci, cj = cell_key(win.longitude, win.latitude)
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import PoissonRegressor

    rows = []
    for split, name, start, end, month in ALL_WEEKS:
        tr, te = mod.make_split_masks(
            dates=win["date"],
            split_strategy="fixed_test_window",
            train_fraction=cfg["train_fraction"],
            random_seed=cfg["data_seed"],
            test_start_date=start,
            test_end_date=end,
        )
        X = win[feats].values.astype(np.float32)
        y = win[cfg["target_col"]].values.astype(np.float32)
        scaler = StandardScaler().fit(X[tr])
        model = PoissonRegressor(alpha=cfg["poisson_alpha"], max_iter=cfg["max_iter"])
        model.fit(scaler.transform(X[tr]), y[tr])
        rows.append(
            pd.DataFrame(
                {
                    "model": "GLM",
                    "seed": 1,
                    "split": split,
                    "week": name,
                    "month": month,
                    "date": pd.to_datetime(win["date"].values[te]).normalize(),
                    "ci": ci[te],
                    "cj": cj[te],
                    "y": y[te].astype(float),
                    "rate": np.clip(model.predict(scaler.transform(X[te])), 0, None),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def hurdle_glm_predictions() -> pd.DataFrame:
    mod = load_module(
        "ebro_hurdle_glm", str(ROOT / "scripts/rebuttal/r1_hurdle_glm.py")
    )
    mod.BASE_CONFIG = str(GLM_CONFIG.relative_to(ROOT))
    mod.OUT = OUT
    mod.PRED_DIR = PRED
    mod.HP_DIR = OUT / "tuning/hurdle_glm"
    mod.main()
    path = PRED / "hurdle_glm.parquet"
    return pd.read_parquet(path)


def neural_predictions(args: argparse.Namespace) -> pd.DataFrame:
    gnn_cfg = load_cfg("gnn", GNN_CONFIG)
    conv_cfg = load_cfg("convlstm", CONVLSTM_CONFIG)
    from r1_common import TEST_WEEKS

    test = [("test",) + w for w in TEST_WEEKS]
    val = [("val",) + w for w in VAL_WEEKS]
    tasks = (
        make_tasks("GNN", "gnn", "poisson", gnn_cfg, val + test, SEEDS)
        + make_tasks("GNN-hurdle", "gnn", "hurdle", gnn_cfg, val + test, SEEDS)
        + make_tasks("ConvLSTM-lag", "convlstm", "poisson", conv_cfg, val + test, SEEDS)
        + make_tasks(
            "ConvLSTM-lag-hurdle", "convlstm", "hurdle", conv_cfg, val + test, SEEDS
        )
    )
    os_workers = getattr(args, "workers", 6)
    import os

    os.environ["R1_WORKERS"] = str(os_workers)
    return run_tasks(tasks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-neural", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    PRED.mkdir(parents=True, exist_ok=True)
    parts = lap_gcmp(panel())
    parts.append(glm_predictions())
    parts.append(hurdle_glm_predictions())
    if not args.skip_neural:
        parts.append(neural_predictions(args))
    pred = pd.concat(parts, ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"])
    pred.to_parquet(PRED / "ebro_predictions.parquet", index=False)
    yaml.safe_dump(
        {"models": sorted(pred.model.unique()), "rows": len(pred)},
        (PRED / "ebro_predictions.yaml").open("w"),
        sort_keys=False,
    )
    print(f"Saved {len(pred):,} prediction rows → {PRED / 'ebro_predictions.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
