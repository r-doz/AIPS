#!/usr/bin/env python3
"""Validation-tune baseline thresholds and aggregate the Ebro test results."""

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

from r1_common import (  # noqa: E402
    TAU_GRID,
    gate,
    holm,
    hurdle_mean,
    hurdle_scores,
    paired_test,
    point_metrics,
    poisson_scores,
)
from ebro_protocol import dataset_fingerprint

OUT = ROOT / "reports/rebuttal/ebro"
BASELINE_MODELS = [
    "LAP",
    "GCMP",
    "GLM",
    "Hurdle GLM",
    "GNN",
    "GNN-hurdle",
    "ConvLSTM",
    "ConvLSTM-lag",
    "ConvLSTM-lag-hurdle",
]
METRICS = ["mae_obs", "rmse_obs", "wasserstein", "accuracy", "f1", "log_lik", "crps"]
HIGHER = {
    "mae_obs": False,
    "rmse_obs": False,
    "wasserstein": False,
    "accuracy": True,
    "f1": True,
    "log_lik": True,
    "crps": False,
}


def prob_active(frame: pd.DataFrame) -> np.ndarray:
    if "p" in frame and frame["p"].notna().all():
        return frame.p.to_numpy(float)
    return -np.expm1(-frame.rate.to_numpy(float))


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def tune_thresholds(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, curves = [], []
    for model, frame in predictions.groupby("model", sort=False):
        validation = frame[frame.split == "val"]
        if validation.empty:
            raise ValueError(f"No validation predictions for baseline {model}")
        accuracy, f1 = [], []
        for (_seed, _week), group in validation.groupby(["seed", "week"]):
            observed = group.y.to_numpy() > 0
            active_prob = prob_active(group)
            active = active_prob[:, None] >= TAU_GRID[None, :]
            tp = (active & observed[:, None]).sum(axis=0)
            predicted = active.sum(axis=0)
            precision = np.divide(
                tp, predicted, out=np.zeros(len(TAU_GRID)), where=predicted > 0
            )
            recall = tp / observed.sum() if observed.sum() else np.zeros(len(TAU_GRID))
            accuracy.append((active == observed[:, None]).mean(axis=0))
            f1.append(
                np.divide(
                    2 * precision * recall,
                    precision + recall,
                    out=np.zeros(len(TAU_GRID)),
                    where=(precision + recall) > 0,
                )
            )
        curve = pd.DataFrame(
            {
                "tau": TAU_GRID,
                "val_accuracy": np.mean(accuracy, axis=0),
                "val_f1": np.mean(f1, axis=0),
            }
        )
        i_acc, i_f1 = int(np.argmax(curve.val_accuracy)), int(np.argmax(curve.val_f1))
        rows.append(
            {
                "model": model,
                "tau_acc": float(TAU_GRID[i_acc]),
                "val_accuracy": float(curve.val_accuracy[i_acc]),
                "tau_f1": float(TAU_GRID[i_f1]),
                "val_f1": float(curve.val_f1[i_f1]),
            }
        )
        curves.append(curve.assign(model=model))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def score_baselines(
    predictions: pd.DataFrame, thresholds: pd.DataFrame
) -> pd.DataFrame:
    tau_by_model = thresholds.set_index("model").to_dict(orient="index")
    rows = []
    test = predictions[predictions.split == "test"]
    for (model, seed, week, month), group in test.groupby(
        ["model", "seed", "week", "month"], sort=False
    ):
        tau = tau_by_model[model]
        observed, dates = group.y.to_numpy(float), group.date.to_numpy()
        p_active = prob_active(group)
        hurdle = "p" in group and group.p.notna().all()
        if hurdle:
            p, lam = group.p.to_numpy(float), group.lam.to_numpy(float)
            mean = hurdle_mean(p, lam)
            forecast = gate(mean, p, tau["tau_f1"], dates, redistribute=True)
            log_likelihood, crps = hurdle_scores(observed, p, lam)
        else:
            rate = group.rate.to_numpy(float)
            forecast = np.where(p_active >= tau["tau_f1"], rate, 0.0)
            log_likelihood, crps = poisson_scores(observed, rate)
        metrics = point_metrics(observed, forecast, dates)
        binary_accuracy = point_metrics(
            observed, (p_active >= tau["tau_acc"]).astype(float), dates
        )["accuracy"]
        rows.append(
            {
                "model": model,
                "seed": int(seed),
                "week": week,
                "month": month,
                **metrics,
                "accuracy": binary_accuracy,
                "log_lik": float(np.mean(log_likelihood)),
                "crps": float(np.mean(crps)),
            }
        )
    return pd.DataFrame(rows)


def redlgcp_scores(tau: dict) -> pd.DataFrame:
    scores_path = OUT / "scores/redlgcp_scores.csv"
    if not scores_path.is_file():
        raise FileNotFoundError(f"Missing Red-LGCP score file: {scores_path}")
    scores = pd.read_csv(scores_path)
    expected = 10 * 8
    if len(scores) != expected or scores.run.duplicated().any():
        raise ValueError(
            f"Expected {expected} unique Red-LGCP scores; found {len(scores)}"
        )
    rows = []
    for item in scores.to_dict(orient="records"):
        run = ROOT / item["run"]
        pred = pd.read_csv(run / "hurdle_predictions.csv")
        activity = pred.p_active_mean.to_numpy(float) >= np.clip(
            float(tau["tau_acc"]) + pred.p_active_std.to_numpy(float), 1e-6, 1.0
        )
        observed = pred.observed.to_numpy(float) > 0
        metrics = yaml.safe_load((run / "metrics_higher.yaml").read_text())
        rows.append(
            {
                "model": "Red-LGCP",
                "seed": int(item["seed"]),
                "week": item["week"],
                "month": item["month"],
                "mae_obs": item["mae_obs"],
                "rmse_obs": item["rmse_obs"],
                "wasserstein": item["wasserstein"],
                "accuracy": float(np.mean(activity == observed)),
                "f1": metrics["f1"],
                "log_lik": item["log_lik"],
                "crps": item["crps"],
            }
        )
    return pd.DataFrame(rows)


def validate_coverage(frame: pd.DataFrame) -> None:
    tests = frame[frame.split == "test"] if "split" in frame else frame
    for model in BASELINE_MODELS:
        group = tests[tests.model == model]
        seeds = 1 if model in ("LAP", "GCMP", "GLM", "Hurdle GLM") else 10
        counts = group.groupby(["seed", "week"]).size()
        if (
            len(counts) != seeds * 8
            or counts.nunique() != 1
            or counts.iloc[0] != 86 * 7
        ):
            raise ValueError(
                f"Incomplete Ebro test predictions for {model}: {len(counts)} groups, expected {seeds * 8}"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Evaluate only smoke outputs; never mixes with full results.",
    )
    args = ap.parse_args()
    base = ROOT / "reports/rebuttal/ebro_smoke" if args.smoke else OUT
    pred_paths = [
        base / "baselines/classical_predictions.parquet",
        base / "baselines/neural_hurdle.parquet",
    ]
    predictions = pd.concat(
        [pd.read_parquet(path) for path in pred_paths if path.is_file()],
        ignore_index=True,
    )
    if predictions.empty:
        raise FileNotFoundError("No Ebro baseline prediction parquet files were found")
    if not args.smoke and (
        "dataset_fingerprint" not in predictions
        or not predictions.dataset_fingerprint.eq(dataset_fingerprint()).all()
    ):
        raise ValueError(
            "Baseline predictions do not match the current Ebro parquet files"
        )
    if not args.smoke:
        validate_coverage(predictions)
    thresholds, curves = tune_thresholds(predictions)
    per_baseline = score_baselines(predictions, thresholds)
    results_dir = base / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    threshold_dir = base / "baselines"
    atomic_csv(thresholds, threshold_dir / "thresholds.csv")
    atomic_csv(curves, threshold_dir / "tau_curves.csv")
    atomic_csv(per_baseline, threshold_dir / "per_window_per_seed.csv")

    if args.smoke:
        print(f"Smoke baseline evaluation saved under {results_dir}")
        return 0

    tau = yaml.safe_load((OUT / "tuning/tau.yaml").read_text())
    red = redlgcp_scores(tau)
    combined = pd.concat([red, per_baseline], ignore_index=True)
    atomic_csv(combined, results_dir / "per_window_per_seed.csv")
    grouped = combined.groupby(["model", "month"])[METRICS]
    summary = grouped.agg(["mean", lambda values: values.std(ddof=0)])
    summary_path = results_dir / "summary.csv"
    summary_tmp = summary_path.with_name(f".{summary_path.name}.tmp")
    summary.to_csv(summary_tmp)
    summary_tmp.replace(summary_path)

    weekly = combined.groupby(["model", "week"])[METRICS].mean().reset_index()
    test_rows = []
    for baseline in BASELINE_MODELS:
        a = weekly[weekly.model == "Red-LGCP"].set_index("week")
        b = weekly[weekly.model == baseline].set_index("week")
        for metric in METRICS:
            test_rows.append(
                {
                    "baseline": baseline,
                    "metric": metric,
                    "red_lgcp_mean": a[metric].mean(),
                    "baseline_mean": b[metric].mean(),
                    **paired_test(a[metric], b[metric], HIGHER[metric]),
                }
            )
    tests = pd.DataFrame(test_rows)
    tests["p_holm"] = tests.groupby("metric", group_keys=False).p.apply(holm)
    atomic_csv(tests, results_dir / "paired_tests.csv")

    lines = [
        "# Ebro experiment results",
        "",
        f"Red-LGCP tuning: {tau}",
        "",
        "Mean and population standard deviation over 4 test weeks x 10 seeds for neural models; ",
        "deterministic baselines use one fit per week. Thresholds were selected on validation only.",
        "",
        "| Model | Month | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for (model, month), group in combined.groupby(["model", "month"], sort=False):
        values = [
            f"{group[metric].mean():.4f} +/- {group[metric].std(ddof=0):.4f}"
            for metric in METRICS
        ]
        lines.append(f"| {model} | {month} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Red-LGCP paired tests",
            "",
            "Weeks won out of 8; p-values Holm-adjusted per metric.",
            "",
            "| Baseline | Metric | Weeks won | p | Holm p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in tests.itertuples(index=False):
        lines.append(
            f"| {row.baseline} | {row.metric} | {row.weeks_won}/8 | {row.p:.4f} | {row.p_holm:.4f} |"
        )
    table_path = results_dir / "tables.md"
    table_tmp = table_path.with_name(f".{table_path.name}.tmp")
    table_tmp.write_text("\n".join(lines) + "\n")
    table_tmp.replace(table_path)
    print(f"Final tables and metrics saved under {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
