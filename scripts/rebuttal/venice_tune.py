"""Tune Red-LGCP on the Venice-Chioggia validation weeks and re-run its test weeks (rebuttal).

The Venice runs of newdata_make_configs.py use the hyperparameters chosen for the Gulf of Trieste. Here they
are re-tuned on Venice, on the paper's 4 validation weeks (the two 7-day blocks before each test month:
21-27 Apr, 28 Apr-4 May, 20-26 Oct, 27 Oct-2 Nov 2025; App. B.2), with seeds 1-2, by a coordinate search that
starts from the paper's settings and keeps the best value of each stage:
  A  learning rate                          {1e-2, 1e-3, 1e-4}       (re-validated in the paper, App. B.2)
  B  long spatial RBF lengthscale           {0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4} (3.2 and 6.4 added after 1.6, the
                                           largest value of the first grid, came out best)
  C  short-term temporal RBF lengthscale    {0.005, 0.01, 0.02, 0.04} (0.7 to 5.6 days)
Selection uses the paper's relative score (App. B.2, scripts/lgcp_lr_sweep_2weeks_before_salinity.py): per
validation week, the seed-mean log-likelihood (maximized) and daily-total RMSE (minimized) are min-max
normalized across the settings, averaged over the weeks, and the two are averaged. The log-likelihood is the
hurdle predictive one of the paper's tables (ik_score.score) and the RMSE is that of the ungated forecast
(metrics_nogate.yaml), as the paper's sweep scored the model before the gate; neither depends on the gate.
A setting with a failed run is not eligible.
Not tuned: the short spatial RBF lengthscale (0.01, far below the cell spacing of 0.26-0.40 standardized
units, so any smaller value is also a per-cell effect), the periodic kernel (its period is learned), M, the
classifier and the redistribution (rho = gamma = 1).

Gate threshold: tuned afterwards on the validation predictions of the selected setting as for the baselines
(r1_evaluate.tune_tau: grid 0.01-0.99, tau_acc maximizes the mean accuracy and tau_f1 the mean F1, ties to
the smallest), with Red-LGCP's rule (active when p >= tau + sigma, redistribution as in the paper). Test
weeks: accuracy at tau_acc; F1, MAE, RMSE and Wasserstein of the gated forecast at tau_f1, as the baselines
in the tables. Log-likelihood and CRPS do not depend on the gate.

Steps (reports/rebuttal/new_data/venice_tuning/run_venice_tuning.sh runs them in order; finished runs are
skipped, so the script can be restarted):
  make A|B|C|test    configs and jobs file of a stage (test: the 80 test runs with the selected setting)
  select A|B|C       score the stage's runs and select its best setting
  tau                tune the gate threshold
  evaluate           test-week tables and paired tests against the baselines
Output: reports/rebuttal/new_data/venice_tuning/
Usage (from scripts/rebuttal): python venice_tune.py <step> [stage]
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import ik_score
import newdata_evaluate as nd
from svgp_residual import ROOT

sys.path.insert(0, str(ROOT))
from src.models.hurdle_lgcp import apply_modulated_gate  # noqa: E402
from src.models.metrics_lgcp import evaluate_activity_metrics, evaluate_metrics  # noqa: E402

ND = ROOT / "reports/rebuttal/new_data"
OUT = ND / "venice_tuning"
ik_score.BASE = OUT  # posterior fields of the scored runs go to venice_tuning/scores/fields
SEEDS_VAL = [1, 2]
VAL_WEEKS = [("val_may_w1", "2025-04-21", "2025-04-27", "may"), ("val_may_w2", "2025-04-28", "2025-05-04", "may"),
             ("val_nov_w1", "2025-10-20", "2025-10-26", "november"), ("val_nov_w2", "2025-10-27", "2025-11-02", "november")]
DEFAULT = {"lr": 0.001, "space_ls": 0.2, "time_ls": 0.01}  # the paper's settings
GRID = {"A": ("lr", [0.01, 0.001, 0.0001]), "B": ("space_ls", [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]),
        "C": ("time_ls", [0.005, 0.01, 0.02, 0.04])}
PREVIOUS = {"A": None, "B": "A", "C": "B"}
TAU_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
Z, GAMMA, RHO = 1.0, 1.0, 1.0


def key(s: dict) -> str:
    return f"lr{s['lr']:g}_ls{s['space_ls']:g}_lt{s['time_ls']:g}"


def selected(stage: str | None) -> dict:
    if stage is None:
        return dict(DEFAULT)
    return yaml.safe_load(open(OUT / f"selection_{stage}.yaml"))["selected"]


def apply(c: dict, s: dict) -> dict:
    """The paper's config with the setting s: learning rate, long spatial and short temporal RBF lengthscales."""
    c = copy.deepcopy(c)
    c["lr"] = float(s["lr"])
    rbf_s = [k for k in c["model"]["spatial_kernels"] if k["type"].lower() == "rbf"]
    long_s = max(rbf_s, key=lambda k: float(k["hyperparameters"]["lengthscale"]))
    assert float(long_s["hyperparameters"]["lengthscale"]) == 0.2 and len(rbf_s) == 2
    long_s["hyperparameters"]["lengthscale"] = float(s["space_ls"])
    rbf_t = [k for k in c["model"]["temporal_kernels"] if k["type"].lower() == "rbf"]
    assert len(rbf_t) == 1 and float(rbf_t[0]["hyperparameters"]["lengthscale"]) == 0.01
    rbf_t[0]["hyperparameters"]["lengthscale"] = float(s["time_ls"])
    c["rebuttal_note"] = f"Venice tuning setting {key(s)}"
    return c


def base_config(seed: int, month: str) -> dict:
    win = "2025_may_01_07" if month == "may" else "2025_november_01_07"
    return yaml.safe_load(open(ND / f"configs/venice/seed_{seed}/{win}.yaml"))


def finished_run(report_root: Path, window: str) -> Path | None:
    """Newest complete run of a window (model and all metric files saved)."""
    runs = [p for p in sorted((report_root / window).glob("*")) if (p / "model.pt").exists() and (p / "metrics_nogate.yaml").exists()
            and (p / "hurdle_predictions.csv").exists()]
    return runs[-1] if runs else None


def val_root(k: str, seed: int) -> Path:
    return OUT / "runs" / k / f"seed_{seed}" / "runs"


def test_root(seed: int, k: str) -> Path:
    if k == key(DEFAULT):  # the paper's settings won: the existing Venice test runs are the tuned ones
        return ND / "runs/venice" / f"seed_{seed}" / "runs"
    return OUT / "test_runs" / k / f"seed_{seed}" / "runs"


# ---------------------------------------------------------------- make
def make(stage: str):
    jobs = []
    if stage == "test":
        s = selected("C")
        k = key(s)
        for f in sorted((ND / "configs/venice").glob("seed_*/*.yaml")):
            seed = int(f.parent.name.split("_")[1])
            c = apply(yaml.safe_load(open(f)), s)
            c["report_root"] = str(test_root(seed, k))
            if finished_run(Path(c["report_root"]), c["run_name"]):
                continue
            path = OUT / "test_configs" / k / f.parent.name / f.name
            path.parent.mkdir(parents=True, exist_ok=True)
            yaml.safe_dump(c, open(path, "w"), sort_keys=False)
            jobs.append(str(path))
    else:
        param, values = GRID[stage]
        start = selected(PREVIOUS[stage])
        for v in values:
            s = {**start, param: v}
            for seed in SEEDS_VAL:
                for week, a, b, month in VAL_WEEKS:
                    c = apply(base_config(seed, month), s)
                    c.update({"test_start_date": a, "test_end_date": b, "run_name": week, "model_family": week,
                              "report_root": str(val_root(key(s), seed))})
                    if finished_run(val_root(key(s), seed), week):
                        continue
                    path = OUT / "configs" / key(s) / f"seed_{seed}" / f"{week}.yaml"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    yaml.safe_dump(c, open(path, "w"), sort_keys=False)
                    jobs.append(str(path))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"jobs_{stage}.txt").write_text("".join(j + "\n" for j in jobs))
    print(f"[make {stage}] {len(jobs)} runs to train", flush=True)


# ---------------------------------------------------------------- select
def _score(job):
    k, run = job
    try:
        r = ik_score.score((k, run))
        r["rmse_daily_nogate"] = float(yaml.safe_load(open(run / "metrics_nogate.yaml"))["rmse_daily"])
        return r
    except Exception as exc:  # report; the setting becomes ineligible
        print(f"FAILED scoring {run}: {exc!r}", flush=True)
        return None


def score_runs(jobs: list[tuple[str, Path]], cache: Path, workers: int = 3) -> pd.DataFrame:
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run"])
    todo = [j for j in jobs if os.path.relpath(j[1], ROOT) not in set(old["run"])]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        new = [r for r in ex.map(_score, todo, chunksize=1) if r is not None]
    df = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    if len(df):
        df.to_csv(cache, index=False)
    return df


def select(stage: str):
    param, values = GRID[stage]
    start = selected(PREVIOUS[stage])
    settings = [{**start, param: v} for v in values]
    jobs, missing = [], {}
    for s in settings:
        for seed in SEEDS_VAL:
            for week, *_ in VAL_WEEKS:
                run = finished_run(val_root(key(s), seed), week)
                if run is None:
                    missing.setdefault(key(s), []).append(f"seed_{seed}/{week}")
                else:
                    jobs.append((key(s), run))
    sc = score_runs(jobs, OUT / "val_scores.csv")
    runs = {os.path.relpath(r, ROOT) for _, r in jobs}
    sc = sc[sc.run.isin(runs)].rename(columns={"variant": "setting"})
    ok = sc.groupby("setting")[["log_lik", "rmse_daily_nogate"]].apply(
        lambda g: len(g) == len(SEEDS_VAL) * len(VAL_WEEKS) and np.isfinite(g.to_numpy(float)).all())
    eligible = [key(s) for s in settings if ok.get(key(s), False)]
    w = sc[sc.setting.isin(eligible)].groupby(["setting", "week"])[["log_lik", "rmse_daily_nogate"]].mean().reset_index()
    for m, higher in (("log_lik", True), ("rmse_daily_nogate", False)):
        def norm(x, higher=higher):
            lo, hi = x.min(), x.max()
            if hi - lo < 1e-12:
                return pd.Series(1.0, index=x.index)
            return (x - lo) / (hi - lo) if higher else (hi - x) / (hi - lo)
        w[f"rel_{m}"] = w.groupby("week")[m].transform(norm)
    table = w.groupby("setting").agg(log_lik=("log_lik", "mean"), rmse_daily_nogate=("rmse_daily_nogate", "mean"),
                                     rel_log_lik=("rel_log_lik", "mean"), rel_rmse_daily=("rel_rmse_daily_nogate", "mean"))
    table["combined_relative_score"] = table[["rel_log_lik", "rel_rmse_daily"]].mean(axis=1)
    table = table.sort_values("combined_relative_score", ascending=False)
    best = table.index[0]
    sel = next(s for s in settings if key(s) == best)
    table.to_csv(OUT / f"selection_{stage}.csv")
    yaml.safe_dump({"stage": stage, "parameter": param, "values": values, "start": start, "selected": sel,
                    "selected_key": best, "not_eligible": {k: missing.get(k, ["failed or non-finite score"])
                                                           for k in [key(s) for s in settings] if k not in eligible}},
                   open(OUT / f"selection_{stage}.yaml", "w"), sort_keys=False)
    print(f"[select {stage}] {param}:\n{table.round(4).to_string()}\n→ selected {best}", flush=True)


# ---------------------------------------------------------------- gate threshold
def gate(df: pd.DataFrame, tau: float) -> np.ndarray:
    """Red-LGCP's gate (tau + z sigma, redistribution rho = gamma = 1), as threshold_sensitivity.py."""
    tau_vec = np.clip(tau + Z * df.p_active_std.to_numpy(), 1e-6, 1.0)
    return apply_modulated_gate(df.expected_count.to_numpy(), df.p_active_mean.to_numpy(), tau_vec,
                                df.date.to_numpy(), gamma=GAMMA, scale=RHO)


def active(df: pd.DataFrame, tau) -> np.ndarray:
    tau = np.asarray(tau, float)
    thr = np.clip(tau[None, :] + Z * df.p_active_std.to_numpy()[:, None], 1e-6, 1.0)
    return df.p_active_mean.to_numpy()[:, None] >= thr


def tune_tau():
    s = selected("C")
    acc, f1 = [], []
    for seed in SEEDS_VAL:
        for week, *_ in VAL_WEEKS:
            df = pd.read_csv(finished_run(val_root(key(s), seed), week) / "hurdle_predictions.csv")
            obs = df.observed.to_numpy() > 0
            pred = active(df, TAU_GRID)
            tp, npred, nobs = (pred & obs[:, None]).sum(0), pred.sum(0), obs.sum()
            prec = np.divide(tp, npred, out=np.zeros(len(TAU_GRID)), where=npred > 0)
            rec = tp / nobs if nobs else np.zeros(len(TAU_GRID))
            acc.append((pred == obs[:, None]).mean(0))
            f1.append(np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(TAU_GRID)), where=(prec + rec) > 0))
    curve = pd.DataFrame({"tau": TAU_GRID, "val_accuracy": np.mean(acc, 0), "val_f1": np.mean(f1, 0)})
    ia, i1 = int(np.argmax(curve.val_accuracy)), int(np.argmax(curve.val_f1))
    i3 = int(np.where(np.isclose(TAU_GRID, 0.3))[0][0])
    res = {"setting": key(s), "tau_acc": float(TAU_GRID[ia]), "val_accuracy": float(curve.val_accuracy[ia]),
           "tau_f1": float(TAU_GRID[i1]), "val_f1": float(curve.val_f1[i1]),
           "val_accuracy_at_0.3": float(curve.val_accuracy[i3]), "val_f1_at_0.3": float(curve.val_f1[i3])}
    curve.to_csv(OUT / "tau_curve.csv", index=False)
    yaml.safe_dump(res, open(OUT / "tau.yaml", "w"), sort_keys=False)
    print(f"[tau] {res}", flush=True)


# ---------------------------------------------------------------- evaluate
def evaluate():
    s, tau = selected("C"), yaml.safe_load(open(OUT / "tau.yaml"))
    k = key(s)
    jobs = []
    for seed in range(1, 11):
        for f in sorted((ND / "configs/venice" / f"seed_{seed}").glob("*.yaml")):
            run = finished_run(test_root(seed, k), f.stem)
            assert run is not None, f"missing test run seed_{seed}/{f.stem}"
            jobs.append((k, run))
    if k == key(DEFAULT):
        prob = pd.read_csv(ND / "scores/red_lgcp_scores.csv")
        prob = prob[prob.dataset == "venice"]
        assert len(prob) == 80
    else:
        prob = score_runs(jobs, OUT / "test_scores.csv")
        prob = prob[prob.run.isin({os.path.relpath(r, ROOT) for _, r in jobs})]
        assert len(prob) == 80, len(prob)
    prob = prob.set_index(["seed", "week"])
    rows, max_gap = [], 0.0
    for _, run in jobs:
        df = pd.read_csv(run / "hurdle_predictions.csv")
        y, dates = df.observed.to_numpy(), pd.to_datetime(df.date)
        assert np.allclose(gate(df, 0.3), df.pred_higher.to_numpy(), rtol=1e-4, atol=1e-6), run  # reproduces the run
        seed, week = int(run.parts[-4].split("_")[1]), run.parent.name
        m = evaluate_metrics(y, gate(df, tau["tau_f1"]), dates)
        a = evaluate_activity_metrics(y, active(df, [tau["tau_acc"]])[:, 0].astype(float))
        p = prob.loc[(seed, week)]
        saved = yaml.safe_load(open(run / "metrics_higher.yaml"))
        max_gap = max(max_gap, abs(evaluate_metrics(y, gate(df, 0.3), dates)["mae_obs"] - saved["mae_obs"]))
        base = {"dataset": "venice", "seed": seed, "week": week, "month": week.split("_")[1],
                "log_lik": float(p.log_lik), "crps": float(p.crps)}
        rows.append({**base, "model": "Red-LGCP (tuned)", "mae_obs": m["mae_obs"], "rmse_obs": m["rmse_obs"],
                     "wasserstein": m["wasserstein"], "accuracy": a["accuracy"], "f1": m["f1"]})
        if k != key(DEFAULT):
            rows.append({**base, "model": "Red-LGCP (tuned, τ = 0.3)", **{x: saved[x] for x in nd.METRICS[:5]}})
    print(f"τ = 0.3 reproduces the saved test runs (max MAE gap {max_gap:.2e})", flush=True)
    tuned = pd.DataFrame(rows)
    paper = pd.read_csv(ND / "results/per_window_per_seed.csv")
    paper = paper[(paper.dataset == "venice") & (paper.model == "Red-LGCP")].assign(model="Red-LGCP (paper settings)")
    base = pd.read_csv(ND / "baselines/venice_per_window.csv")
    per = pd.concat([tuned, paper, base], ignore_index=True)[["dataset", "model", "seed", "week", "month"] + nd.METRICS]
    res = OUT / "results"
    res.mkdir(parents=True, exist_ok=True)
    per.to_csv(res / "per_window_per_seed.csv", index=False)
    per.groupby(["model", "month"])[nd.METRICS].agg(["mean", nd.pstd]).to_csv(res / "summary.csv")
    models = ["Red-LGCP (tuned)"] + (["Red-LGCP (tuned, τ = 0.3)"] if k != key(DEFAULT) else []) + ["Red-LGCP (paper settings)"] + nd.BASELINES
    t = nd.tests(per, "Red-LGCP (tuned)", nd.BASELINES).assign(family="baselines")
    t2 = nd.tests(per, "Red-LGCP (tuned)", ["Red-LGCP (paper settings)"]).assign(family="tuning")
    pd.concat([t, t2], ignore_index=True).to_csv(res / "paired_tests.csv", index=False)
    sel = {st: yaml.safe_load(open(OUT / f"selection_{st}.yaml")) for st in GRID}
    md = ["# Venice–Chioggia: Red-LGCP tuned on the Venice validation weeks", "",
          f"Selected setting: learning rate {s['lr']:g}, long spatial RBF lengthscale {s['space_ls']:g}, "
          f"short-term temporal RBF lengthscale {s['time_ls']:g} (paper: {DEFAULT['lr']:g}, {DEFAULT['space_ls']:g}, {DEFAULT['time_ls']:g}); "
          f"gate thresholds τ_acc = {tau['tau_acc']:.2f}, τ_F1 = {tau['tau_f1']:.2f} (paper: 0.3).", ""]
    for st, v in sel.items():
        md.append(f"- Stage {st} ({v['parameter']} in {v['values']}): selected {v['selected'][v['parameter']]:g}"
                  + (f"; not eligible: {v['not_eligible']}" if v["not_eligible"] else ""))
    md += ["", "Mean over 4 test weeks × 10 seeds (Red-LGCP) or 4 test weeks (deterministic baselines); thresholds of all "
           "models tuned on the validation weeks (accuracy at τ_acc, the other point metrics at τ_F1); best in bold.", ""]
    md += nd.table(per, models) + [""]
    md += nd.test_lines(t, "Red-LGCP (tuned) vs each baseline: weeks out of 8 where Red-LGCP is better; exact Wilcoxon p, Holm-corrected over the 4 baselines")
    md += nd.test_lines(t2, "Red-LGCP (tuned) vs Red-LGCP (paper settings): weeks out of 8 where the tuned model is better; exact Wilcoxon p")
    (res / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "select", "tau", "evaluate"])
    ap.add_argument("stage", nargs="?", choices=["A", "B", "C", "test"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"make": lambda: make(args.stage), "select": lambda: select(args.stage), "tau": tune_tau, "evaluate": evaluate}[args.step]()


if __name__ == "__main__":
    main()
