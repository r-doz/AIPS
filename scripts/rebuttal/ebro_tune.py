#!/usr/bin/env python3
"""Coordinate-search tuning for Red-LGCP on the Ebro validation weeks.

Stages: lr -> spatial lengthscale -> temporal lengthscale -> tau.
Uses seed 1-2 and the four validation weeks before May/November 2025.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from svgp_residual import ROOT

OUT = ROOT / "reports/rebuttal/ebro/tuning"
VAL_WEEKS = [
    ("2025_val_may_w1", "2025-04-21", "2025-04-27"),
    ("2025_val_may_w2", "2025-04-28", "2025-05-04"),
    ("2025_val_nov_w1", "2025-10-20", "2025-10-26"),
    ("2025_val_nov_w2", "2025-10-27", "2025-11-02"),
]
GRID = {
    "lr": [0.01, 0.001, 0.0001],
    "spatial_ls": [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4],
    "temporal_ls": [0.005, 0.01, 0.02, 0.04],
}
DEFAULT = {"lr": 0.001, "spatial_ls": 0.2, "temporal_ls": 0.01}


def key(setting: dict) -> str:
    return (
        f"lr{setting['lr']:g}_ls{setting['spatial_ls']:g}_lt{setting['temporal_ls']:g}"
    )


def apply_setting(base: dict, setting: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["lr"] = float(setting["lr"])
    spatial = cfg["model"]["spatial_kernels"]
    spatial[0]["hyperparameters"]["lengthscale"] = float(setting["spatial_ls"])
    temporal = cfg["model"]["temporal_kernels"]
    rbf = next(k for k in temporal if k["type"].lower() == "rbf")
    rbf["hyperparameters"]["lengthscale"] = float(setting["temporal_ls"])
    cfg["ebro_tuning_setting"] = key(setting)
    return cfg


def selection(stage: str) -> dict:
    path = OUT / f"selection_{stage}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Run selection for stage {stage}: {path}")
    return yaml.safe_load(path.read_text())["selected"]


def make(stage: str) -> None:
    base = yaml.safe_load((ROOT / "config/rebuttal/ebro_redlgcp.yaml").read_text())
    parameter = stage
    previous = (
        None if stage == "lr" else ("lr" if stage == "spatial_ls" else "spatial_ls")
    )
    start = DEFAULT if previous is None else selection(previous)
    jobs = []
    for value in GRID[stage]:
        setting = {**start, stage: value}
        k = key(setting)
        for seed in (1, 2):
            for name, start_date, end_date in VAL_WEEKS:
                cfg = apply_setting(base, setting)
                cfg.update(
                    np_seed=seed,
                    data_seed=seed,
                    torch_seed=seed,
                    test_start_date=start_date,
                    test_end_date=end_date,
                    run_name=name,
                    model_family=name,
                    report_root=str(OUT / "runs" / k / f"seed_{seed}" / "runs"),
                )
                path = OUT / "configs" / k / f"seed_{seed}" / f"{name}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                yaml.safe_dump(cfg, path.open("w"), sort_keys=False)
                run = OUT / "runs" / k / f"seed_{seed}" / "runs" / name
                complete = (
                    any(
                        p.glob("model.pt") and p.glob("hurdle_predictions.csv")
                        for p in run.glob("*")
                    )
                    if run.exists()
                    else False
                )
                if not complete:
                    jobs.append(str(path))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"jobs_{stage}.txt").write_text("".join(j + "\n" for j in jobs))
    print(f"[make {stage}] {len(jobs)} runs")


def is_complete(run_dir: Path) -> bool:
    return any(
        (p / "model.pt").exists() and (p / "hurdle_predictions.csv").exists()
        for p in run_dir.glob("*")
    )


def select(stage: str) -> None:
    previous = (
        None if stage == "lr" else ("lr" if stage == "spatial_ls" else "spatial_ls")
    )
    start = DEFAULT if previous is None else selection(previous)
    settings = [{**start, stage: value} for value in GRID[stage]]
    rows = []
    missing = {}
    for setting in settings:
        k = key(setting)
        for seed in (1, 2):
            for name, *_ in VAL_WEEKS:
                run = OUT / "runs" / k / f"seed_{seed}" / "runs" / name
                complete = (
                    next((p for p in run.glob("*") if (p / "model.pt").exists()), None)
                    if run.exists()
                    else None
                )
                if complete is None:
                    missing.setdefault(k, []).append(f"seed_{seed}/{name}")
                    continue
                df = pd.read_csv(complete / "hurdle_predictions.csv")
                ll = df.get("log_lik")
                rmse = float(
                    yaml.safe_load((complete / "metrics_nogate.yaml").read_text()).get(
                        "rmse_daily", np.nan
                    )
                )
                if ll is not None:
                    mean_ll = float(np.asarray(ll, float).mean())
                else:
                    mean_ll = float(
                        yaml.safe_load(
                            (complete / "metrics_nogate.yaml").read_text()
                        ).get("log_lik", np.nan)
                    )
                rows.append(
                    {
                        "setting": k,
                        "seed": seed,
                        "week": name,
                        "log_lik": mean_ll,
                        "rmse_daily_nogate": rmse,
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No completed tuning runs found")
    agg = (
        df.groupby(["setting", "week"])[["log_lik", "rmse_daily_nogate"]]
        .mean()
        .reset_index()
    )
    for metric, higher in (("log_lik", True), ("rmse_daily_nogate", False)):

        def relative(x: pd.Series, metric_higher: bool = higher) -> pd.Series:
            lo, hi = float(x.min()), float(x.max())
            if hi - lo < 1e-12:
                z = pd.Series(1.0, index=x.index)
            elif metric_higher:
                z = (x - lo) / (hi - lo)
            else:
                z = (hi - x) / (hi - lo)
            return z

        agg[f"rel_{metric}"] = agg.groupby("week", sort=False)[metric].transform(
            relative
        )
    table = agg.groupby("setting")[["rel_log_lik", "rel_rmse_daily_nogate"]].mean()
    table["combined_relative_score"] = table.mean(axis=1)
    table = table.sort_values("combined_relative_score", ascending=False)
    table.to_csv(OUT / f"selection_{stage}.csv")
    best = table.index[0]
    sel = next(s for s in settings if key(s) == best)
    yaml.safe_dump(
        {
            "stage": stage,
            "parameter": stage,
            "selected": sel,
            "selected_key": best,
            "missing": missing,
        },
        (OUT / f"selection_{stage}.yaml").open("w"),
        sort_keys=False,
    )
    print(table)
    print(f"Selected {stage}: {sel}")


def tune_tau() -> None:
    stage = selection("temporal_ls")
    k = key(stage)
    tau_grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    acc, f1 = [], []
    for seed in (1, 2):
        for name, *_ in VAL_WEEKS:
            run = OUT / "runs" / k / f"seed_{seed}" / "runs" / name
            run = next(
                (p for p in run.glob("*") if (p / "hurdle_predictions.csv").exists()),
                None,
            )
            if run is None:
                continue
            df = pd.read_csv(run / "hurdle_predictions.csv")
            obs = df.observed.to_numpy() > 0
            threshold = np.clip(
                tau_grid[None, :] + df.p_active_std.to_numpy()[:, None], 1e-6, 1.0
            )
            pred = df.p_active_mean.to_numpy()[:, None] >= threshold
            tp = (pred & obs[:, None]).sum(0)
            npred = pred.sum(0)
            prec = np.divide(tp, npred, out=np.zeros(len(tau_grid)), where=npred > 0)
            rec = tp / obs.sum() if obs.sum() else np.zeros(len(tau_grid))
            acc.append((pred == obs[:, None]).mean(0))
            f1.append(
                np.divide(
                    2 * prec * rec,
                    prec + rec,
                    out=np.zeros(len(tau_grid)),
                    where=(prec + rec) > 0,
                )
            )
    curve = pd.DataFrame(
        {"tau": tau_grid, "val_accuracy": np.mean(acc, 0), "val_f1": np.mean(f1, 0)}
    )
    ia, jf = int(np.argmax(curve.val_accuracy)), int(np.argmax(curve.val_f1))
    result = {
        "setting": k,
        "tau_acc": float(tau_grid[ia]),
        "tau_f1": float(tau_grid[jf]),
        "val_accuracy": float(curve.val_accuracy[ia]),
        "val_f1": float(curve.val_f1[jf]),
    }
    curve.to_csv(OUT / "tau_curve.csv", index=False)
    yaml.safe_dump(result, (OUT / "tau.yaml").open("w"), sort_keys=False)
    print(result)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "select", "tau"])
    ap.add_argument("stage", nargs="?", choices=["lr", "spatial_ls", "temporal_ls"])
    args = ap.parse_args()
    if args.step in ("make", "select") and args.stage is None:
        ap.error("stage is required for make/select")
    if args.step == "make":
        make(args.stage)
    elif args.step == "select":
        select(args.stage)
    else:
        tune_tau()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
