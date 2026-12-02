#!/usr/bin/env python3
"""Tune baseline thresholds and evaluate Red-LGCP plus all baselines on Ebro test weeks."""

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
    TAU_GRID,
    hurdle_mean,
    hurdle_scores,
    poisson_scores,
    point_metrics,
)

OUT = ROOT / "reports/rebuttal/ebro"


def tune_tau(val: pd.DataFrame) -> dict:
    acc, f1 = [], []
    for (_, _seed, _week), g in val.groupby(["split", "seed", "week"]):
        y = g.y.to_numpy() > 0
        pa = (
            g.p.to_numpy()
            if "p" in g and g.p.notna().all()
            else 1 - np.exp(-g.rate.to_numpy())
        )
        pred = pa[:, None] >= TAU_GRID[None, :]
        tp = (pred & y[:, None]).sum(0)
        npred = pred.sum(0)
        prec = np.divide(tp, npred, out=np.zeros(len(TAU_GRID)), where=npred > 0)
        rec = tp / y.sum() if y.sum() else np.zeros(len(TAU_GRID))
        acc.append((pred == y[:, None]).mean(0))
        f1.append(
            np.divide(
                2 * prec * rec,
                prec + rec,
                out=np.zeros(len(TAU_GRID)),
                where=(prec + rec) > 0,
            )
        )
    curve = pd.DataFrame(
        {"tau": TAU_GRID, "val_accuracy": np.mean(acc, 0), "val_f1": np.mean(f1, 0)}
    )
    ia, jf = int(np.argmax(curve.val_accuracy)), int(np.argmax(curve.val_f1))
    return {
        "tau_acc": float(TAU_GRID[ia]),
        "tau_f1": float(TAU_GRID[jf]),
        "val_accuracy": float(curve.val_accuracy[ia]),
        "val_f1": float(curve.val_f1[jf]),
    }, curve


def baseline_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows, thresholds, curves = [], [], []
    for model, g in pred.groupby("model", sort=False):
        val = g[g.split == "val"]
        test = g[g.split == "test"]
        tau, curve = tune_tau(val)
        thresholds.append({"model": model, **tau})
        curves.append(curve.assign(model=model))
        if test.empty:
            continue
        hurdle = "p" in test and test.p.notna().all()
        for (seed, week, month), w in test.groupby(["seed", "week", "month"]):
            y = w.y.to_numpy()
            dates = w.date.to_numpy()
            if hurdle:
                pa, mean = w.p.to_numpy(), hurdle_mean(w.p.to_numpy(), w.lam.to_numpy())
                point = np.where(pa >= tau["tau_f1"], mean, 0.0)
                ll, crps = hurdle_scores(y, w.p.to_numpy(), w.lam.to_numpy())
            else:
                pa = 1 - np.exp(-w.rate.to_numpy())
                point = np.where(pa >= tau["tau_f1"], w.rate.to_numpy(), 0.0)
                ll, crps = poisson_scores(y, w.rate.to_numpy())
            m = point_metrics(y, point, dates)
            acc = point_metrics(y, (pa >= tau["tau_acc"]).astype(float), dates)[
                "accuracy"
            ]
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "week": week,
                    "month": month,
                    **m,
                    "accuracy": acc,
                    "log_lik": float(ll.mean()),
                    "crps": float(crps.mean()),
                }
            )
    pd.DataFrame(thresholds).to_csv(OUT / "baselines/thresholds.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(
        OUT / "baselines/tau_curves.csv", index=False
    )
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "baselines/per_window_per_seed.csv", index=False)
    return per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions",
        default="reports/rebuttal/ebro/baselines/ebro_predictions.parquet",
    )
    args = ap.parse_args()
    pred = pd.read_parquet(ROOT / args.predictions)
    per = baseline_table(pred)
    summary = per.groupby(["model", "month"]).agg(["mean", lambda s: s.std(ddof=0)])
    summary.to_csv(OUT / "baselines/summary.csv")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
