#!/usr/bin/env python3
"""Tune Ebro Poisson GLM and Hurdle GLM on validation-only weeks."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import gammaln
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
from ebro_protocol import VAL_WEEKS, YEARS, dataset_fingerprint

OUT = ROOT / "reports/rebuttal/ebro/tuning"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_progress(path: Path, fingerprint: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
        if "week" in frame.columns and "dataset_fingerprint" in frame.columns:
            if frame.dataset_fingerprint.eq(fingerprint).all():
                return frame
        path.replace(path.with_name(f"{path.name}.stale-{int(time.time())}"))
        return pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        corrupt = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
        path.replace(corrupt)
        return pd.DataFrame()


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    search = load_module(
        "ebro_hparam_search",
        ROOT / "scripts/51c_baseline_hparam_rerun_2weeks_before_salinity.py",
    )
    search.YEARS = YEARS
    search.BASE_GLM_CONFIG = "config/rebuttal/ebro_glm.yaml"
    search.BASELINE_COVARIATE_COLS = [
        "salinity",
        "chl",
        "thetao",
        "is_holiday",
        "is_weekend",
        "cell_lag_1",
        "cell_lag_7",
    ]
    validation_jobs = [
        {"label": name, "test_start": start, "test_end": end}
        for name, start, end, _month in VAL_WEEKS
    ]
    fingerprint = dataset_fingerprint()
    search.RESULTS_DIR_NAME = "reports/rebuttal/ebro/tuning/poisson_glm"
    results = ROOT / search.RESULTS_DIR_NAME
    results.mkdir(parents=True, exist_ok=True)
    glm_mod = load_module(
        "ebro_window_glm", ROOT / "scripts/14_train_window_poisson_glm.py"
    )
    glm_progress = results / "glm_grid_progress.csv"
    glm_rows = load_progress(glm_progress, fingerprint)
    cfg = glm_mod.load_config(str(ROOT / "config/rebuttal/ebro_glm.yaml"))
    cfg["years"] = YEARS
    cfg["covariate_cols"] = search.BASELINE_COVARIATE_COLS
    raw = glm_mod.load_parquet_years(str(ROOT / cfg["parquet_path"]), YEARS)
    raw["date"] = pd.to_datetime(raw["date"])
    for week in validation_jobs:
        prior = (
            glm_rows[glm_rows.week == week["label"]]
            if not glm_rows.empty and "week" in glm_rows
            else pd.DataFrame()
        )
        if (
            len(prior) == len(search.GLM_WINDOW_SIZE_GRID) * len(search.GLM_ALPHA_GRID)
            and prior.notna().all().all()
        ):
            continue
        week_rows = []
        for window_size in search.GLM_WINDOW_SIZE_GRID:
            window_cfg = dict(cfg, window_size=window_size)
            frame, features = glm_mod.build_window_dataframe(raw, window_cfg)
            train, valid = glm_mod.make_split_masks(
                dates=frame.date,
                split_strategy="fixed_test_window",
                train_fraction=cfg["train_fraction"],
                random_seed=cfg["data_seed"],
                test_start_date=week["test_start"],
                test_end_date=week["test_end"],
            )
            X = frame[features].to_numpy(dtype=np.float32)
            y = frame[cfg["target_col"]].to_numpy(dtype=np.float32)
            scaler = StandardScaler().fit(X[train])
            X_train, X_valid = scaler.transform(X[train]), scaler.transform(X[valid])
            y_train, y_valid = y[train], y[valid]
            dates = frame.date.to_numpy()[valid]
            for alpha_value in search.GLM_ALPHA_GRID:
                model = PoissonRegressor(alpha=alpha_value, max_iter=cfg["max_iter"])
                model.fit(X_train, y_train)
                rate = np.clip(model.predict(X_valid), 1e-12, None)
                log_likelihood = float(
                    np.mean(y_valid * np.log(rate) - rate - gammaln(y_valid + 1))
                )
                daily = pd.DataFrame(
                    {"date": dates, "observed": y_valid, "predicted": rate}
                )
                daily = daily.groupby("date", as_index=False)[
                    ["observed", "predicted"]
                ].sum()
                rmse_daily = float(
                    np.sqrt(np.mean((daily.observed - daily.predicted) ** 2))
                )
                week_rows.append(
                    {
                        "week": week["label"],
                        "window_size": window_size,
                        "poisson_alpha": alpha_value,
                        "mean_ll_obs": log_likelihood,
                        "rmse_daily": rmse_daily,
                    }
                )
        current = pd.DataFrame(week_rows)
        current["dataset_fingerprint"] = fingerprint
        glm_rows = pd.concat(
            [
                glm_rows[glm_rows.week != week["label"]]
                if "week" in glm_rows
                else glm_rows,
                current,
            ],
            ignore_index=True,
        )
        temp = glm_progress.with_suffix(".tmp.csv")
        glm_rows.to_csv(temp, index=False)
        temp.replace(glm_progress)
    expected_glm = (
        len(validation_jobs)
        * len(search.GLM_WINDOW_SIZE_GRID)
        * len(search.GLM_ALPHA_GRID)
    )
    if (
        len(glm_rows) != expected_glm
        or glm_rows.duplicated(["week", "window_size", "poisson_alpha"]).any()
    ):
        raise RuntimeError(
            f"Poisson GLM tuning incomplete: {len(glm_rows)}/{expected_glm} rows"
        )
    glm_rows.to_csv(results / "glm_grid_results.csv", index=False)
    glm_scores = search.compute_relative_scores(
        glm_rows,
        week_col="week",
        group_cols=["window_size", "poisson_alpha"],
        metrics_directions=search.METRIC_DIRECTIONS,
    )
    glm_scores.to_csv(results / "glm_scores.csv", index=False)
    if glm_scores.empty:
        raise RuntimeError("Poisson GLM tuning produced no eligible setting")
    best_glm = glm_scores.iloc[0]
    window_size, alpha = int(best_glm.window_size), float(best_glm.poisson_alpha)
    yaml.safe_dump(
        {
            "selected": {
                "window_size": int(window_size),
                "poisson_alpha": float(alpha),
            },
            "validation_weeks": [w["label"] for w in validation_jobs],
            "criterion": "relative mean log-likelihood and daily-total RMSE",
            "dataset_fingerprint": dataset_fingerprint(),
        },
        (OUT / "poisson_glm_selected.yaml").open("w"),
        sort_keys=False,
    )

    hurdle = load_module("ebro_hurdle_grid", ROOT / "scripts/rebuttal/r1_hurdle_glm.py")
    hurdle.BASE_CONFIG = "config/rebuttal/ebro_glm.yaml"
    hurdle.HP_DIR = OUT / "hurdle_glm"
    hurdle.HP_DIR.mkdir(parents=True, exist_ok=True)
    features = hurdle.Features()
    hurdle_progress = hurdle.HP_DIR / "hurdle_glm_grid_progress.csv"
    hurdle_rows = load_progress(hurdle_progress, fingerprint)
    for week in VAL_WEEKS:
        name = week[0]
        prior = (
            hurdle_rows[hurdle_rows.week == name]
            if not hurdle_rows.empty and "week" in hurdle_rows
            else pd.DataFrame()
        )
        expected_per_week = len(hurdle.W_GRID) * len(hurdle.ALPHA_GRID) ** 2
        if len(prior) == expected_per_week and prior.notna().all().all():
            continue
        hurdle.VAL_WEEKS = [week]
        current = hurdle.grid_search(features)
        current["dataset_fingerprint"] = fingerprint
        hurdle_rows = pd.concat(
            [
                hurdle_rows[hurdle_rows.week != name]
                if "week" in hurdle_rows
                else hurdle_rows,
                current,
            ],
            ignore_index=True,
        )
        temp = hurdle_progress.with_suffix(".tmp.csv")
        hurdle_rows.to_csv(temp, index=False)
        temp.replace(hurdle_progress)
    expected_hurdle = len(VAL_WEEKS) * len(hurdle.W_GRID) * len(hurdle.ALPHA_GRID) ** 2
    if len(hurdle_rows) != expected_hurdle:
        raise RuntimeError(
            f"Hurdle GLM tuning incomplete: {len(hurdle_rows)}/{expected_hurdle} rows"
        )
    grid = hurdle_rows
    grid.to_csv(hurdle.HP_DIR / "hurdle_glm_grid.csv", index=False)
    scores = hurdle._hp.compute_relative_scores(
        grid,
        week_col="week",
        group_cols=["window_size", "alpha_logit", "alpha_ztp"],
        metrics_directions=hurdle._hp.METRIC_DIRECTIONS,
    )
    scores.to_csv(hurdle.HP_DIR / "hurdle_glm_scores.csv", index=False)
    if scores.empty:
        raise RuntimeError("Hurdle GLM grid produced no eligible setting")
    best = scores.iloc[0]
    selected = {
        "window_size": int(best.window_size),
        "alpha_logit": float(best.alpha_logit),
        "alpha_ztp": float(best.alpha_ztp),
    }
    yaml.safe_dump(
        {
            "selected": selected,
            "grid": {
                "window_size": hurdle.W_GRID,
                "alpha_logit": hurdle.ALPHA_GRID,
                "alpha_ztp": hurdle.ALPHA_GRID,
            },
            "criterion": "relative mean hurdle log-likelihood and daily-total RMSE",
            "dataset_fingerprint": dataset_fingerprint(),
        },
        (OUT / "hurdle_glm_selected.yaml").open("w"),
        sort_keys=False,
    )
    print(f"Selected Poisson GLM: window_size={window_size}, alpha={alpha}")
    print(f"Selected Hurdle GLM: {selected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
