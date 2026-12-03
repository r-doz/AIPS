#!/usr/bin/env python3
"""Tune Red-LGCP on Ebro validation weeks; stages inherit previous selections."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import ebro_protocol
from svgp_residual import ROOT

OUT = ROOT / "reports/rebuttal/ebro/tuning"
GRID = {
    "lr": [0.01, 0.001, 0.0001],
    "spatial_ls": [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4],
    "temporal_ls": [0.005, 0.01, 0.02, 0.04],
}
DEFAULT = {"lr": 0.001, "spatial_ls": 0.2, "temporal_ls": 0.01}


def setting_key(setting: dict) -> str:
    return (
        f"lr{setting['lr']:g}_ls{setting['spatial_ls']:g}_lt{setting['temporal_ls']:g}"
    )


def selected(stage: str) -> dict:
    path = OUT / f"selection_{stage}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing prior-stage selection: {path}")
    result = yaml.safe_load(path.read_text())
    if result.get("dataset_fingerprint") != ebro_protocol.dataset_fingerprint():
        raise ValueError(f"Selection {path} belongs to a different Ebro dataset")
    return result["selected"]


def configured(base: dict, params: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["lr"] = float(params["lr"])
    spatial = [
        kernel
        for kernel in cfg["model"]["spatial_kernels"]
        if kernel["type"].lower() == "rbf"
    ]
    long_kernel = max(
        spatial, key=lambda kernel: float(kernel["hyperparameters"]["lengthscale"])
    )
    long_kernel["hyperparameters"]["lengthscale"] = float(params["spatial_ls"])
    temporal = next(
        kernel
        for kernel in cfg["model"]["temporal_kernels"]
        if kernel["type"].lower() == "rbf"
    )
    temporal["hyperparameters"]["lengthscale"] = float(params["temporal_ls"])
    cfg["ebro_tuning_setting"] = setting_key(params)
    return cfg


def make(stage: str) -> None:
    base = yaml.safe_load((ROOT / "config/rebuttal/ebro_redlgcp.yaml").read_text())
    if base.get("years") != ebro_protocol.YEARS:
        raise ValueError(
            f"Config years {base.get('years')} differ from protocol {ebro_protocol.YEARS}"
        )
    fingerprint = ebro_protocol.dataset_fingerprint()
    base["ebro_data_fingerprint"] = fingerprint
    previous_stage = {"lr": None, "spatial_ls": "lr", "temporal_ls": "spatial_ls"}[
        stage
    ]
    previous = (
        DEFAULT if previous_stage is None else {**DEFAULT, **selected(previous_stage)}
    )
    jobs = []
    for value in GRID[stage]:
        params = {**DEFAULT, **previous, stage: value}
        key = setting_key(params)
        for seed in ebro_protocol.TUNING_SEEDS:
            for name, start, end, _month in ebro_protocol.VAL_WEEKS:
                cfg = configured(base, params)
                cfg.update(
                    np_seed=seed,
                    data_seed=seed,
                    torch_seed=seed,
                    test_start_date=start,
                    test_end_date=end,
                    run_name=name,
                    model_family=name,
                    report_root=str(OUT / "runs" / key / f"seed_{seed}" / "runs"),
                )
                path = OUT / "configs" / key / f"seed_{seed}" / f"{name}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                jobs.append(str(path))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"jobs_{stage}.txt").write_text("".join(f"{job}\n" for job in jobs))
    print(f"[make {stage}] wrote {len(jobs)} config paths")


def select(stage: str) -> None:
    previous_stage = {"lr": None, "spatial_ls": "lr", "temporal_ls": "spatial_ls"}[
        stage
    ]
    previous = (
        DEFAULT if previous_stage is None else {**DEFAULT, **selected(previous_stage)}
    )
    params_grid = [{**DEFAULT, **previous, stage: value} for value in GRID[stage]]
    import ik_score
    from ebro_train_many import config_hash, valid_run

    ik_score.BASE = OUT
    rows = []
    missing = {}
    for params in params_grid:
        key = setting_key(params)
        for seed in ebro_protocol.TUNING_SEEDS:
            for name, *_ in ebro_protocol.VAL_WEEKS:
                run_parent = OUT / "runs" / key / f"seed_{seed}" / "runs" / name
                config_path = OUT / "configs" / key / f"seed_{seed}" / f"{name}.yaml"
                run = (
                    next(
                        (
                            path
                            for path in run_parent.glob("*")
                            if valid_run(path, config_hash(config_path), 86 * 7)
                        ),
                        None,
                    )
                    if run_parent.exists() and config_path.is_file()
                    else None
                )
                if run is None:
                    missing.setdefault(key, []).append(f"seed_{seed}/{name}")
                    continue
                score = ik_score.score((key, run))
                metrics = yaml.safe_load((run / "metrics_nogate.yaml").read_text())
                rows.append(
                    {
                        "setting": key,
                        "seed": seed,
                        "week": name,
                        "log_lik": float(score["log_lik"]),
                        "rmse_daily_nogate": float(metrics["rmse_daily"]),
                    }
                )

    expected_runs = (
        len(params_grid)
        * len(ebro_protocol.TUNING_SEEDS)
        * len(ebro_protocol.VAL_WEEKS)
    )
    frame = pd.DataFrame(rows)
    if (
        len(frame) != expected_runs
        or frame.duplicated(["setting", "seed", "week"]).any()
    ):
        raise RuntimeError(
            f"Tuning {stage} incomplete: {len(frame)}/{expected_runs}; missing={missing}"
        )
    week_scores = (
        frame.groupby(["setting", "week"])[["log_lik", "rmse_daily_nogate"]]
        .mean()
        .reset_index()
    )
    for metric, higher in (("log_lik", True), ("rmse_daily_nogate", False)):

        def normalize(values: pd.Series, maximize: bool = higher) -> pd.Series:
            low, high = float(values.min()), float(values.max())
            if high - low < 1e-12:
                return pd.Series(1.0, index=values.index)
            return (
                (values - low) / (high - low)
                if maximize
                else (high - values) / (high - low)
            )

        week_scores[f"relative_{metric}"] = week_scores.groupby("week")[
            metric
        ].transform(normalize)
    scores = week_scores.groupby("setting")[
        ["relative_log_lik", "relative_rmse_daily_nogate"]
    ].mean()
    scores["combined_relative_score"] = scores.mean(axis=1)
    scores = scores.sort_values("combined_relative_score", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / f"selection_{stage}.csv")
    winner = scores.index[0]
    params = next(item for item in params_grid if setting_key(item) == winner)
    yaml.safe_dump(
        {
            "stage": stage,
            "selected": params,
            "selected_key": winner,
            "missing": missing,
            "dataset_fingerprint": ebro_protocol.dataset_fingerprint(),
        },
        (OUT / f"selection_{stage}.yaml").open("w"),
        sort_keys=False,
    )
    print(scores)
    print(f"Selected {stage}: {params}")


def tune_tau() -> None:
    params = selected("temporal_ls")
    key = setting_key(params)
    from ebro_train_many import config_hash, valid_run

    threshold_grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    accuracies, f1_scores = [], []
    for seed in ebro_protocol.TUNING_SEEDS:
        for name, *_ in ebro_protocol.VAL_WEEKS:
            parent = OUT / "runs" / key / f"seed_{seed}" / "runs" / name
            cfg_path = OUT / "configs" / key / f"seed_{seed}" / f"{name}.yaml"
            run = (
                next(
                    (
                        path
                        for path in parent.glob("*")
                        if valid_run(path, config_hash(cfg_path), 86 * 7)
                    ),
                    None,
                )
                if parent.exists() and cfg_path.is_file()
                else None
            )
            if run is None:
                raise RuntimeError(
                    f"Missing valid validation run for seed {seed}, {name}"
                )
            pred = pd.read_csv(run / "hurdle_predictions.csv")
            observed = pred.observed.to_numpy() > 0
            threshold = np.clip(
                threshold_grid[None, :] + pred.p_active_std.to_numpy()[:, None],
                1e-6,
                1.0,
            )
            active = pred.p_active_mean.to_numpy()[:, None] >= threshold
            true_positive = (active & observed[:, None]).sum(axis=0)
            predicted_positive = active.sum(axis=0)
            precision = np.divide(
                true_positive,
                predicted_positive,
                out=np.zeros(len(threshold_grid)),
                where=predicted_positive > 0,
            )
            recall = (
                true_positive / observed.sum()
                if observed.sum()
                else np.zeros(len(threshold_grid))
            )
            accuracies.append((active == observed[:, None]).mean(axis=0))
            f1_scores.append(
                np.divide(
                    2 * precision * recall,
                    precision + recall,
                    out=np.zeros(len(threshold_grid)),
                    where=(precision + recall) > 0,
                )
            )

    accuracy_curve = np.mean(accuracies, axis=0)
    f1_curve = np.mean(f1_scores, axis=0)
    curve = pd.DataFrame(
        {"tau": threshold_grid, "val_accuracy": accuracy_curve, "val_f1": f1_curve}
    )
    best_accuracy, best_f1 = int(np.argmax(accuracy_curve)), int(np.argmax(f1_curve))
    result = {
        "setting": key,
        "tau_acc": float(threshold_grid[best_accuracy]),
        "tau_f1": float(threshold_grid[best_f1]),
        "val_accuracy": float(accuracy_curve[best_accuracy]),
        "val_f1": float(f1_curve[best_f1]),
        "dataset_fingerprint": ebro_protocol.dataset_fingerprint(),
    }
    curve.to_csv(OUT / "tau_curve.csv", index=False)
    yaml.safe_dump(result, (OUT / "tau.yaml").open("w"), sort_keys=False)
    print(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["make", "select", "tau"])
    parser.add_argument("stage", nargs="?", choices=["lr", "spatial_ls", "temporal_ls"])
    args = parser.parse_args()
    if args.step in ("make", "select") and args.stage is None:
        parser.error("stage is required for make/select")
    if args.step == "make":
        make(args.stage)
    elif args.step == "select":
        select(args.stage)
    else:
        tune_tau()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
