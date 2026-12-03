#!/usr/bin/env python3
"""Tune Ebro GNN-hurdle and ConvLSTM variants on the 4 validation weeks.

Outputs selected hyperparameters and then trains all variants on validation/test weeks.
Uses the existing reviewer-1 neural tuning implementation with Ebro configs.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

import r1_neural_hurdle as tuning
import r1_neural
from ebro_protocol import ALL_WEEKS, FINAL_SEEDS, VAL_WEEKS, dataset_fingerprint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["grid", "final", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = ROOT / "reports/rebuttal/ebro"
    tuning.OUT = out
    tuning.PRED_DIR = out / "baselines"
    tuning.HP_DIR = out / "tuning/neural"
    tuning.VAL = [("val", *week) for week in VAL_WEEKS]
    tuning.VAL_WEEKS = VAL_WEEKS
    tuning.ALL_WEEKS = ALL_WEEKS
    tuning.SEEDS = FINAL_SEEDS
    tuning.MODELS = {
        "GNN": {
            "kind": "gnn",
            "head": "poisson",
            "config": "config/rebuttal/ebro_gnn.yaml",
            "grid": {
                "hidden_dim": [16, 32, 64],
                "num_layers": [1, 2, 3],
                "lr": [1e-4, 1e-3, 1e-2, 1e-1],
            },
            "criterion": "relative",
        },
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
        "ConvLSTM": {
            "kind": "convlstm",
            "head": "poisson",
            "config": "config/rebuttal/ebro_convlstm_base.yaml",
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
    os.environ.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    (out / "tuning/neural").mkdir(parents=True, exist_ok=True)
    (out / "baselines").mkdir(parents=True, exist_ok=True)
    if args.stage in ("grid", "all"):
        for name in tuning.MODELS:
            grid_stage_resumable(name, tuning.MODELS[name], max(1, args.workers))
    if args.stage in ("final", "all"):
        final_stage_resumable(list(tuning.MODELS), max(1, args.workers))
    return 0


def grid_stage_resumable(name: str, spec: dict, workers: int) -> None:
    hp_dir = tuning.HP_DIR
    keys = list(spec["grid"])
    raw_path = hp_dir / f"{name}_grid_progress.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        old = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raw_path.replace(
            raw_path.with_name(f"{raw_path.name}.corrupt-{int(time.time())}")
        )
        old = pd.DataFrame()
    fingerprint = dataset_fingerprint()
    if not old.empty and (
        "dataset_fingerprint" not in old
        or not old.dataset_fingerprint.eq(fingerprint).all()
    ):
        raw_path.replace(
            raw_path.with_name(f"{raw_path.name}.stale-{int(time.time())}")
        )
        old = pd.DataFrame()
    expected_weeks = len(tuning.VAL)
    for values in itertools.product(*spec["grid"].values()):
        hp = dict(zip(keys, values))
        key_tuple = tuple(hp[k] for k in keys)
        if not old.empty:
            present = old
            for k, value in hp.items():
                present = present[present[k] == value]
            if present.week.nunique() == expected_weeks:
                continue
        cfg = tuning.load_cfg(spec["kind"], spec["config"], hp)
        tasks = tuning.make_tasks(
            name, spec["kind"], spec["head"], cfg, tuning.VAL, [0], tags=hp
        )
        predictions = tuning.run_tasks(tasks, workers=workers)
        rows = tuning.week_scores(predictions, keys)
        rows["dataset_fingerprint"] = fingerprint
        for k, value in hp.items():
            rows[k] = value
        old = pd.concat([old, rows], ignore_index=True) if not old.empty else rows
        tmp = raw_path.with_suffix(".tmp.csv")
        old.to_csv(tmp, index=False)
        tmp.replace(raw_path)
        print(f"[{name}] saved grid setting {key_tuple}", flush=True)

    complete = old.groupby(keys).week.nunique()
    expected_settings = 1
    for values in spec["grid"].values():
        expected_settings *= len(values)
    if len(complete) != expected_settings or (complete != expected_weeks).any():
        raise RuntimeError(
            f"Incomplete neural tuning grid for {name}: {complete.to_dict()}"
        )
    old.to_csv(hp_dir / f"{name}_grid.csv", index=False)
    if spec["criterion"] == "relative":
        scores = tuning._hp.compute_relative_scores(
            old,
            week_col="week",
            group_cols=keys,
            metrics_directions=tuning._hp.METRIC_DIRECTIONS,
        )
        best, score = scores.iloc[0], float(scores.iloc[0].combined_relative_score)
    else:
        scores = (
            old.groupby(keys)
            .mean_ll_obs.mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        best, score = scores.iloc[0], float(scores.iloc[0].mean_ll_obs)
    scores.to_csv(hp_dir / f"{name}_scores.csv", index=False)
    selected = {
        k: (
            int(best[k])
            if k in ("hidden_dim", "num_layers", "seq_length")
            else float(best[k])
        )
        for k in keys
    }
    yaml.safe_dump(
        {
            "config": spec["config"],
            "head": spec["head"],
            "grid": spec["grid"],
            "seed": 0,
            "criterion": "App. B.2 relative score (mean_ll_obs, rmse_daily)"
            if spec["criterion"] == "relative"
            else "mean log-likelihood over the 4 validation weeks",
            "selected": selected,
            "score": score,
            "dataset_fingerprint": dataset_fingerprint(),
        },
        (hp_dir / f"{name}_selected.yaml").open("w"),
        sort_keys=False,
    )
    print(f"[{name}] selected {selected}", flush=True)


def _valid_task(group: pd.DataFrame, expected_rows: int, expected_values: dict) -> bool:
    if len(group) != expected_rows or group.duplicated(["date", "ci", "cj"]).any():
        return False
    return all(
        key in group and group[key].nunique() == 1 and group[key].iloc[0] == value
        for key, value in expected_values.items()
    )


def final_stage_resumable(names: list[str], workers: int) -> None:
    out, hp_dir = ROOT / "reports/rebuttal/ebro", tuning.HP_DIR
    prediction_path = tuning.PRED_DIR / "neural_hurdle.parquet"
    tuning.PRED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        old = (
            pd.read_parquet(prediction_path)
            if prediction_path.exists()
            else pd.DataFrame()
        )
    except (OSError, ValueError, pd.errors.ArrowInvalid):
        prediction_path.replace(
            prediction_path.with_name(
                f"{prediction_path.name}.corrupt-{int(time.time())}"
            )
        )
        old = pd.DataFrame()
    manifest = []
    tasks = []
    for name in names:
        spec = tuning.MODELS[name]
        selection_path = hp_dir / f"{name}_selected.yaml"
        if not selection_path.is_file():
            raise FileNotFoundError(f"Missing neural selection: {selection_path}")
        selection_data = yaml.safe_load(selection_path.read_text())
        if selection_data.get("dataset_fingerprint") != dataset_fingerprint():
            raise ValueError(
                f"Neural selection {selection_path} belongs to a different dataset"
            )
        selected = selection_data["selected"]
        cfg = tuning.load_cfg(spec["kind"], spec["config"], selected)
        cfg["ebro_data_fingerprint"] = dataset_fingerprint()
        run_metadata = {"dataset_fingerprint": dataset_fingerprint(), **selected}
        config_path = out / "final_configs/neural" / name / "selected_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        for task in tuning.make_tasks(
            name,
            spec["kind"],
            spec["head"],
            cfg,
            tuning.ALL_WEEKS,
            tuning.SEEDS,
            tags=run_metadata,
        ):
            manifest.append(
                {
                    "model": name,
                    "seed": task["seed"],
                    "split": task["split"],
                    "week": task["week"],
                    "start": task["start"],
                    "end": task["end"],
                    **run_metadata,
                    **selected,
                }
            )
            if not old.empty:
                key = (
                    (old.model == name)
                    & (old.seed == task["seed"])
                    & (old.split == task["split"])
                    & (old.week == task["week"])
                )
                existing = old.loc[key]
                if _valid_task(existing, 86 * 7, run_metadata):
                    continue
                if not existing.empty:
                    old = old.loc[~key].copy()
            tasks.append(task)
    pd.DataFrame(manifest).to_csv(
        out / "final_configs/neural/neural_run_manifest.csv", index=False
    )
    if not tasks:
        print("All neural final tasks already complete")
        return
    tmp_path = prediction_path.with_suffix(".tmp.parquet")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(
            pool.map(r1_neural.train_predict, tasks, chunksize=1), 1
        ):
            if not _valid_task(
                result,
                86 * 7,
                {
                    "dataset_fingerprint": dataset_fingerprint(),
                    **yaml.safe_load(
                        (hp_dir / f"{result.model.iloc[0]}_selected.yaml").read_text()
                    )["selected"],
                },
            ):
                raise RuntimeError(
                    f"Invalid neural result: {result.model.iloc[0]} seed={result.seed.iloc[0]} {result.week.iloc[0]}"
                )
            old = (
                pd.concat([old, result], ignore_index=True) if not old.empty else result
            )
            old.to_parquet(tmp_path, index=False)
            tmp_path.replace(prediction_path)
            print(
                f"[neural final {index}/{len(tasks)}] {result.model.iloc[0]} seed={result.seed.iloc[0]} {result.split.iloc[0]} {result.week.iloc[0]}",
                flush=True,
            )
    required = len(names) * len(tuning.SEEDS) * len(tuning.ALL_WEEKS)
    groups = (
        old[old.model.isin(names)].groupby(["model", "seed", "split", "week"]).size()
    )
    if len(groups) != required or (groups != 86 * 7).any():
        raise RuntimeError(
            f"Neural final results incomplete: {len(groups)}/{required} groups"
        )


if __name__ == "__main__":
    raise SystemExit(main())
