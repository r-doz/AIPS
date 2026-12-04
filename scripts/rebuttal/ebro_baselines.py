#!/usr/bin/env python3
"""Generate validation/test predictions for all Ebro baselines.

Models: LAP, GCMP, Poisson GLM, Hurdle GLM, GNN, GNN-hurdle,
ConvLSTM-lag, and ConvLSTM-lag-hurdle.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

from r1_common import cell_key, load_module
from ebro_protocol import (
    ALL_WEEKS,
    PARQUET_BASE,
    YEARS,
    baseline_fingerprint,
    dataset_fingerprint,
)

OUT = ROOT / "reports/rebuttal/ebro"
PRED = OUT / "baselines"
GLM_CONFIG = ROOT / "config/rebuttal/ebro_glm.yaml"
GNN_CONFIG = "config/rebuttal/ebro_gnn.yaml"
CONVLSTM_CONFIG = "config/rebuttal/ebro_convlstm.yaml"


def panel() -> pd.DataFrame:
    base = ROOT / PARQUET_BASE.removesuffix(".parquet")
    df = pd.concat(
        [pd.read_parquet(ROOT / f"{base}_{year}.parquet") for year in YEARS],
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
    for model in ("LAP", "GCMP"):
        for split, name, start, end, month in ALL_WEEKS:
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
    selected_path = OUT / "tuning/poisson_glm_selected.yaml"
    selected = yaml.safe_load(selected_path.read_text())["selected"]
    cfg.update(selected)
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
    mod.VAL_WEEKS = [week[1:] for week in ALL_WEEKS if week[0] == "val"]
    hp_path = OUT / "tuning/hurdle_glm_selected.yaml"
    selected = yaml.safe_load(hp_path.read_text())["selected"]
    features = mod.Features()
    rows = []
    for split, name, start, end, month in ALL_WEEKS:
        Xtr, ytr, Xte, yte, wte = features.split(selected["window_size"], start, end)
        positive = ytr > 0
        p = mod.fit_logit(
            Xtr, positive.astype(int), selected["alpha_logit"]
        ).predict_proba(Xte)[:, 1]
        lam = mod.predict_ztp(
            mod.fit_ztp(Xtr[positive], ytr[positive], selected["alpha_ztp"]), Xte
        )
        ci, cj = cell_key(wte.longitude, wte.latitude)
        rows.append(
            pd.DataFrame(
                {
                    "model": "Hurdle GLM",
                    "seed": 1,
                    "split": split,
                    "week": name,
                    "month": month,
                    "date": pd.to_datetime(wte["date"].values).normalize(),
                    "ci": ci,
                    "cj": cj,
                    "y": yte,
                    "p": p,
                    "lam": lam,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def saved_baseline(name: str, build) -> pd.DataFrame:
    destination = PRED / f"{name.lower().replace(' ', '_')}.parquet"
    fingerprint = dataset_fingerprint()
    model_fingerprint = baseline_fingerprint(name)
    if destination.is_file():
        try:
            frame = pd.read_parquet(destination)
            groups = frame.groupby(["seed", "split", "week"]).size()
            if (
                len(groups) == len(ALL_WEEKS)
                and (groups == 86 * 7).all()
                and "dataset_fingerprint" in frame
                and frame.dataset_fingerprint.eq(fingerprint).all()
                and "model_fingerprint" in frame
                and frame.model_fingerprint.eq(model_fingerprint).all()
            ):
                print(f"[{name}] reuse validated output {destination}", flush=True)
                return frame
        except (OSError, ValueError, KeyError, pd.errors.ArrowInvalid):
            pass
    frame = build()
    frame["dataset_fingerprint"] = fingerprint
    frame["model_fingerprint"] = model_fingerprint
    groups = frame.groupby(["seed", "split", "week"]).size()
    if len(groups) != len(ALL_WEEKS) or not (groups == 86 * 7).all():
        raise RuntimeError(
            f"Incomplete {name} predictions: {len(groups)}/{len(ALL_WEEKS)} windows"
        )
    temporary = destination.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(destination)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()

    PRED.mkdir(parents=True, exist_ok=True)
    current_panel = panel()
    parts = [
        saved_baseline(
            model,
            lambda model=model: pd.concat(
                [
                    part
                    for part in lap_gcmp(current_panel)
                    if part.model.iloc[0] == model
                ],
                ignore_index=True,
            ),
        )
        for model in ("LAP", "GCMP")
    ]
    parts.append(saved_baseline("GLM", glm_predictions))
    parts.append(saved_baseline("Hurdle GLM", hurdle_glm_predictions))
    pred = pd.concat(parts, ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"])
    destination = PRED / "classical_predictions.parquet"
    temp = destination.with_suffix(".tmp.parquet")
    pred.to_parquet(temp, index=False)
    temp.replace(destination)
    yaml.safe_dump(
        {"models": sorted(pred.model.unique()), "rows": len(pred)},
        (PRED / "classical_predictions.yaml").open("w"),
        sort_keys=False,
    )
    print(f"Saved {len(pred):,} prediction rows → {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
