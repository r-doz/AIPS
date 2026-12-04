#!/usr/bin/env python3
"""Preflight, smoke-test, and output-integrity checks for the Ebro pipeline."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

from ebro_protocol import (
    ALL_WEEKS,
    DATASET,
    FINAL_SEEDS,
    PARQUET_BASE,
    TEST_WEEKS,
    VAL_WEEKS,
    YEARS,
    baseline_fingerprint,
    dataset_fingerprint,
)

BASE_COVARIATES = {"chl", "thetao", "salinity", "is_holiday", "is_weekend"}
NEURAL_MODELS = ["GNN", "GNN-hurdle", "ConvLSTM", "ConvLSTM-lag", "ConvLSTM-lag-hurdle"]
CLASSICAL_MODELS = ["LAP", "GCMP", "GLM", "Hurdle GLM"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_data() -> dict:
    base = ROOT / PARQUET_BASE
    files = []
    n_cells = None
    reference_cells = None
    required = {"date", "longitude", "latitude", "ais_vessels_count"} | BASE_COVARIATES
    for year in YEARS:
        path = base.with_name(f"{base.stem}_{year}{base.suffix}")
        require(path.is_file(), f"Missing Ebro parquet: {path}")
        frame = pd.read_parquet(path)
        missing = required - set(frame.columns)
        require(not missing, f"{path.name} missing required columns: {sorted(missing)}")
        dates = pd.to_datetime(frame.date).dt.normalize()
        cells = frame[["longitude", "latitude"]].drop_duplicates().shape[0]
        cell_set = set(
            map(tuple, frame[["longitude", "latitude"]].drop_duplicates().to_numpy())
        )
        n_cells = cells if n_cells is None else n_cells
        require(
            cells == n_cells,
            f"Grid cell count changed in {path.name}: {cells} vs {n_cells}",
        )
        if reference_cells is None:
            reference_cells = cell_set
        require(cell_set == reference_cells, f"Grid coordinates differ in {path.name}")
        expected_days = 366 if pd.Timestamp(year, 12, 31).dayofyear == 366 else 365
        require(
            dates.min() == pd.Timestamp(year, 1, 1)
            and dates.max() == pd.Timestamp(year, 12, 31),
            f"Unexpected date bounds in {path.name}",
        )
        require(
            dates.nunique() == expected_days, f"Unexpected day coverage in {path.name}"
        )
        require(
            not frame.duplicated(["date", "longitude", "latitude"]).any(),
            f"Duplicate date-cell rows in {path.name}",
        )
        require(
            bool(
                frame[list(BASE_COVARIATES) + ["ais_vessels_count"]].notna().all().all()
            ),
            f"Missing model values in {path.name}",
        )
        model_values = frame[list(BASE_COVARIATES) + ["ais_vessels_count"]].to_numpy(
            dtype=float
        )
        require(
            bool(np.isfinite(model_values).all())
            and bool((frame.ais_vessels_count >= 0).all()),
            f"Invalid non-finite or negative model values in {path.name}",
        )
        counts = frame.groupby(dates).size()
        require(
            bool((counts == cells).all()),
            f"Not every date has {cells} grid cells in {path.name}",
        )
        files.append(path)

    configs = sorted((ROOT / "config/rebuttal").glob("ebro_*.yaml"))
    require(bool(configs), "No Ebro model configs found")
    for path in configs:
        cfg = yaml.safe_load(path.read_text())
        require(
            cfg.get("years") == YEARS,
            f"{path.name} years differ from centralized years {YEARS}",
        )
        require(
            cfg.get("parquet_path") == PARQUET_BASE,
            f"{path.name} dataset path differs from {PARQUET_BASE}",
        )
        requested = set(cfg.get("covariate_cols", [])) - {"cell_lag_1", "cell_lag_7"}
        require(
            "fishing_block" not in requested,
            f"{path.name} requests absent fishing_block covariate",
        )
        require(
            requested <= required,
            f"{path.name} asks for unsupported raw features: {sorted(requested - required)}",
        )

    for _, val_start, val_end, _ in VAL_WEEKS:
        for _, test_start, test_end, _ in TEST_WEEKS:
            require(
                pd.Timestamp(val_end) < pd.Timestamp(test_start)
                or pd.Timestamp(val_start) > pd.Timestamp(test_end),
                f"Validation interval {val_start}..{val_end} overlaps {test_start}..{test_end}",
            )
    return {
        "dataset": DATASET,
        "years": YEARS,
        "dataset_fingerprint": dataset_fingerprint(),
        "files": [str(p.relative_to(ROOT)) for p in files],
        "cells": n_cells,
        "validation_weeks": VAL_WEEKS,
        "test_weeks": TEST_WEEKS,
    }


def smoke(out: Path, workers: int) -> None:
    (out / "SMOKE_OK").unlink(missing_ok=True)
    summary = validate_data()
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines").mkdir(parents=True, exist_ok=True)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    (out / "preflight.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))

    smoke_weeks = [
        ("val", *VAL_WEEKS[0]),
        ("test", *TEST_WEEKS[0]),
    ]

    base = yaml.safe_load((ROOT / "config/rebuttal/ebro_redlgcp.yaml").read_text())
    cfg = dict(base)
    cfg["ebro_data_fingerprint"] = dataset_fingerprint()
    cfg["num_steps"] = 2
    cfg["M_inducing"] = 16
    cfg["minibatch"] = 512
    cfg["num_mc"] = 2
    cfg["num_pred_samples"] = 4
    cfg["num_vis_samples"] = 4
    cfg["hurdle"] = dict(base["hurdle"], num_dropout_samples=2)
    smoke_configs = []
    for split, name, start, end, _month in smoke_weeks:
        run_cfg = dict(cfg)
        run_cfg.update(
            np_seed=1,
            data_seed=1,
            test_start_date=start,
            test_end_date=end,
            run_name=name,
            model_family=name,
            report_root=str(out / "runs/redlgcp"),
        )
        cfg_path = out / "configs" / f"redlgcp_{split}_smoke.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
        smoke_configs.append(cfg_path)
    jobs = out / "jobs_smoke.txt"
    jobs.write_text("".join(f"{path}\n" for path in smoke_configs))
    env = {
        **os.environ,
        "EBRO_JOB_LOG_DIR": str(out / "logs/jobs"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/rebuttal/ebro_train_many.py"),
            "--jobs",
            str(jobs),
            "--workers",
            "1",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )

    from ebro_train_many import config_hash, load_config, valid_run

    runs = []
    for cfg_path in smoke_configs:
        cfg = load_config(cfg_path)
        run_parent = out / "runs/redlgcp" / cfg["model_family"]
        run = next(
            (
                path
                for path in run_parent.glob("*")
                if valid_run(path, config_hash(cfg_path), 86 * 7)
            ),
            None,
        )
        if run is None:
            raise RuntimeError(f"No validated smoke run for {cfg_path}")
        require(
            (run / ".SUCCESS").is_file(),
            "Smoke Red-LGCP run did not pass output validation",
        )
        runs.append(run)
    import ik_score

    ik_score.BASE = out
    scores = [ik_score.score(("smoke", run)) for run in runs]
    # Restore the original precision for neural baselines
    import torch
    torch.set_default_dtype(torch.float32)
    pd.DataFrame(scores).to_csv(out / "scores/redlgcp_smoke.csv", index=False)

    import ebro_baselines
    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import StandardScaler

    ebro_baselines.OUT = out
    ebro_baselines.PRED = out / "baselines"
    panel = ebro_baselines.panel()
    deterministic = ebro_baselines.lap_gcmp(panel)
    smoke_names = {week[1] for week in smoke_weeks}
    classical_rows = [
        part for part in deterministic if part.week.iloc[0] in smoke_names
    ]

    glm_mod = ebro_baselines.load_module(
        "ebro_smoke_glm", str(ROOT / "scripts/14_train_window_poisson_glm.py")
    )
    glm_cfg = yaml.safe_load((ROOT / "config/rebuttal/ebro_glm.yaml").read_text())
    raw = glm_mod.load_parquet_years(str(ROOT / glm_cfg["parquet_path"]), YEARS)
    glm_frame, features = glm_mod.build_window_dataframe(raw, glm_cfg)
    for split, name, start, end, month in smoke_weeks:
        train_mask, test_mask = glm_mod.make_split_masks(
            dates=glm_frame.date,
            split_strategy="fixed_test_window",
            train_fraction=glm_cfg["train_fraction"],
            random_seed=glm_cfg["data_seed"],
            test_start_date=start,
            test_end_date=end,
        )
        scaler = StandardScaler().fit(glm_frame.loc[train_mask, features])
        poisson = PoissonRegressor(
            alpha=glm_cfg["poisson_alpha"], max_iter=glm_cfg["max_iter"]
        )
        poisson.fit(
            scaler.transform(glm_frame.loc[train_mask, features]),
            glm_frame.loc[train_mask, "ais_vessels_count"],
        )
        rate = np.clip(
            poisson.predict(scaler.transform(glm_frame.loc[test_mask, features])),
            0,
            None,
        )
        classical_rows.append(
            pd.DataFrame(
                {
                    "model": "GLM",
                    "seed": 1,
                    "split": split,
                    "week": name,
                    "month": month,
                    "date": glm_frame.loc[test_mask, "date"].to_numpy(),
                    "ci": 0,
                    "cj": 0,
                    "y": glm_frame.loc[test_mask, "ais_vessels_count"].to_numpy(),
                    "rate": rate,
                }
            )
        )

    hurdle_mod = ebro_baselines.load_module(
        "ebro_smoke_hurdle", str(ROOT / "scripts/rebuttal/r1_hurdle_glm.py")
    )
    hurdle_mod.__dict__["BASE_CONFIG"] = "config/rebuttal/ebro_glm.yaml"
    hurdle_features = hurdle_mod.Features()
    for split, name, start, end, month in smoke_weeks:
        Xtr, ytr, Xte, yte, wte = hurdle_features.split(3, start, end)
        positive = ytr > 0
        p = hurdle_mod.fit_logit(Xtr, positive.astype(int), 1e-2).predict_proba(Xte)[
            :, 1
        ]
        lam = hurdle_mod.predict_ztp(
            hurdle_mod.fit_ztp(Xtr[positive], ytr[positive], 1e-2), Xte
        )
        classical_rows.append(
            pd.DataFrame(
                {
                    "model": "Hurdle GLM",
                    "seed": 1,
                    "split": split,
                    "week": name,
                    "month": month,
                    "date": pd.to_datetime(wte.date).to_numpy(),
                    "ci": 0,
                    "cj": 0,
                    "y": yte,
                    "p": p,
                    "lam": lam,
                }
            )
        )
    classical = pd.concat(classical_rows, ignore_index=True)
    counts = classical.groupby(["model", "split", "week"]).size()
    require(
        len(counts) == 8 and bool((counts == summary["cells"] * 7).all()),
        "Smoke classical baseline coverage mismatch",
    )
    classical.to_parquet(out / "baselines/classical_predictions.parquet", index=False)

    import r1_neural
    import torch

    torch.set_num_threads(1)
    week = smoke_weeks
    neural_rows = []
    for kind, config, overrides, name, head in (
        (
            "gnn",
            "config/rebuttal/ebro_gnn.yaml",
            {"num_epochs": 1, "hidden_dim": 8, "num_layers": 1},
            "GNN",
            "poisson",
        ),
        (
            "gnn",
            "config/rebuttal/ebro_gnn.yaml",
            {"num_epochs": 1, "hidden_dim": 8, "num_layers": 1},
            "GNN-hurdle",
            "hurdle",
        ),
        (
            "convlstm",
            "config/rebuttal/ebro_convlstm_base.yaml",
            {"num_epochs": 1, "seq_length": 3},
            "ConvLSTM",
            "poisson",
        ),
        (
            "convlstm",
            "config/rebuttal/ebro_convlstm.yaml",
            {"num_epochs": 1, "seq_length": 3},
            "ConvLSTM-lag",
            "poisson",
        ),
        (
            "convlstm",
            "config/rebuttal/ebro_convlstm.yaml",
            {"num_epochs": 1, "seq_length": 3},
            "ConvLSTM-lag-hurdle",
            "hurdle",
        ),
    ):
        model_cfg = r1_neural.load_cfg(kind, config, overrides)
        tasks = r1_neural.make_tasks(name, kind, head, model_cfg, week, [1])
        for task in tasks:
            result = r1_neural.train_predict(task)
            require(
                len(result) == summary["cells"] * 7, f"Smoke {name} row count mismatch"
            )
            neural_rows.append(result)
    neural = pd.concat(neural_rows, ignore_index=True)
    neural.to_parquet(out / "baselines/neural_hurdle.parquet", index=False)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/rebuttal/ebro_evaluate.py"), "--smoke"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    (out / "SMOKE_OK").write_text(
        "Preflight, Red-LGCP, every baseline family/variant, scoring and smoke evaluation passed.\n"
    )
    print(f"Smoke checks passed. Artifacts are isolated under {out}")


def verify(stage: str, out: Path) -> None:
    if stage == "data":
        summary = validate_data()
        manifest_path = out / "dataset_manifest.yaml"
        require(manifest_path.is_file(), f"Missing data manifest {manifest_path}")
        manifest = yaml.safe_load(manifest_path.read_text())
        require(
            manifest.get("dataset_fingerprint") == summary["dataset_fingerprint"],
            "Ebro dataset changed since preflight; regenerate tuning and run configs",
        )
    elif stage.startswith("redlgcp_selection_"):
        suffix = stage.removeprefix("redlgcp_selection_")
        target = out / "tuning" / f"selection_{suffix}.yaml"
        selected = (
            yaml.safe_load(target.read_text()).get("selected", {})
            if target.is_file()
            else {}
        )
        require(
            target.is_file()
            and all(key in selected for key in ("lr", "spatial_ls", "temporal_ls")),
            f"Invalid selection {target}",
        )
        require(
            yaml.safe_load(target.read_text()).get("dataset_fingerprint")
            == dataset_fingerprint(),
            f"Stale dataset fingerprint in {target}",
        )
    elif stage == "redlgcp_tau":
        target = out / "tuning/tau.yaml"
        data = yaml.safe_load(target.read_text()) if target.is_file() else {}
        require(
            "tau_f1" in data
            and "tau_acc" in data
            and 0.01 <= float(data["tau_f1"]) <= 0.99
            and 0.01 <= float(data["tau_acc"]) <= 0.99,
            f"Missing/invalid {target}",
        )
        require(
            data.get("dataset_fingerprint") == dataset_fingerprint(),
            f"Stale dataset fingerprint in {target}",
        )
    elif stage == "baseline_tuning":
        required = {
            "poisson_glm_selected.yaml": {"window_size", "poisson_alpha"},
            "hurdle_glm_selected.yaml": {"window_size", "alpha_logit", "alpha_ztp"},
        }
        for name, keys in required.items():
            path = out / "tuning" / name
            data = yaml.safe_load(path.read_text()) if path.is_file() else {}
            require(
                keys <= set(data.get("selected", {})),
                f"Missing/invalid baseline selection {path}",
            )
            require(
                data.get("dataset_fingerprint") == dataset_fingerprint(),
                f"Stale dataset fingerprint in {path}",
            )
    elif stage == "neural_tuning":
        for model in NEURAL_MODELS:
            path = out / "tuning/neural" / f"{model}_selected.yaml"
            data = yaml.safe_load(path.read_text()) if path.is_file() else {}
            require(bool(data.get("selected")), f"Missing neural selection {model}")
            require(
                data.get("dataset_fingerprint") == dataset_fingerprint(),
                f"Stale neural selection {path}",
            )
    elif stage == "final_configs":
        jobs_path = out / "jobs_test.txt"
        require(jobs_path.is_file(), f"Missing {jobs_path}")
        configs = [Path(p) for p in jobs_path.read_text().splitlines() if p.strip()]
        require(
            len(configs) == 80, f"Expected 80 Red-LGCP test configs, got {len(configs)}"
        )
        config_pairs = []
        selected = yaml.safe_load(
            (out / "final_configs/selected_parameters.yaml").read_text()
        )
        require(
            selected.get("dataset_fingerprint") == dataset_fingerprint(),
            "Final parameter manifest dataset fingerprint mismatch",
        )
        tuning_selections = {
            "red_lgcp": yaml.safe_load((out / "tuning/selection_lr.yaml").read_text())[
                "selected"
            ],
            "red_lgcp_spatial": yaml.safe_load(
                (out / "tuning/selection_spatial_ls.yaml").read_text()
            )["selected"],
            "red_lgcp_temporal": yaml.safe_load(
                (out / "tuning/selection_temporal_ls.yaml").read_text()
            )["selected"],
            "red_lgcp_tau": yaml.safe_load((out / "tuning/tau.yaml").read_text()),
        }
        expected_red = {
            **tuning_selections["red_lgcp"],
            **tuning_selections["red_lgcp_spatial"],
            **tuning_selections["red_lgcp_temporal"],
        }
        require(
            selected["red_lgcp"] == expected_red,
            "Final manifest does not match sequential Red-LGCP selections",
        )
        require(
            selected["red_lgcp_tau"] == tuning_selections["red_lgcp_tau"],
            "Final tau differs from its validation selection",
        )
        for key, filename in (
            ("poisson_glm", "poisson_glm_selected.yaml"),
            ("hurdle_glm", "hurdle_glm_selected.yaml"),
        ):
            expected = yaml.safe_load((out / "tuning" / filename).read_text())[
                "selected"
            ]
            require(selected[key] == expected, f"Final {key} selection is stale")
        for model in NEURAL_MODELS:
            expected = yaml.safe_load(
                (out / "tuning/neural" / f"{model}_selected.yaml").read_text()
            )["selected"]
            require(
                selected["neural"].get(model) == expected,
                f"Final neural selection is stale for {model}",
            )
        for path in configs:
            cfg = yaml.safe_load(path.read_text())
            config_pairs.append((int(cfg["np_seed"]), cfg["run_name"]))
            require(
                cfg.get("years") == YEARS and cfg.get("parquet_path") == PARQUET_BASE,
                f"Dataset mismatch in final config {path}",
            )
            require(
                cfg.get("ebro_data_fingerprint") == dataset_fingerprint(),
                f"Stale dataset fingerprint in {path}",
            )
            require(
                float(cfg["lr"]) == float(selected["red_lgcp"]["lr"]),
                f"Selected learning rate not applied in {path}",
            )
            require(
                float(cfg["zero_gate"]["threshold"])
                == float(selected["red_lgcp_tau"]["tau_f1"]),
                f"Selected tau not applied in {path}",
            )
            spatial_rbfs = [
                kernel
                for kernel in cfg["model"]["spatial_kernels"]
                if kernel["type"].lower() == "rbf"
            ]
            long_spatial = max(
                spatial_rbfs,
                key=lambda kernel: float(kernel["hyperparameters"]["lengthscale"]),
            )
            require(
                float(long_spatial["hyperparameters"]["lengthscale"])
                == float(selected["red_lgcp"]["spatial_ls"]),
                f"Selected spatial lengthscale not applied in {path}",
            )
            temporal_rbf = next(
                k
                for k in cfg["model"]["temporal_kernels"]
                if k["type"].lower() == "rbf"
            )
            require(
                float(temporal_rbf["hyperparameters"]["lengthscale"])
                == float(selected["red_lgcp"]["temporal_ls"]),
                f"Selected temporal lengthscale not applied in {path}",
            )
        require(
            len(set(config_pairs)) == 80,
            "Final Red-LGCP configs contain duplicate seed/window pairs",
        )
        require(
            set(seed for seed, _ in config_pairs) == set(FINAL_SEEDS)
            and set(name for _, name in config_pairs)
            == {week[0] for week in TEST_WEEKS},
            "Final Red-LGCP configs do not cover the expected seed/window protocol",
        )
        for name in ("poisson_glm.yaml", "hurdle_glm.yaml"):
            require(
                (out / "final_configs/classical" / name).is_file(),
                f"Missing final config {name}",
            )
    elif stage == "neural_final":
        path = out / "baselines/neural_hurdle.parquet"
        require(path.is_file(), f"Missing {path}")
        frame = pd.read_parquet(path)
        require(
            "dataset_fingerprint" in frame
            and bool(frame.dataset_fingerprint.eq(dataset_fingerprint()).all()),
            "Neural prediction dataset fingerprint mismatch",
        )
        for model in NEURAL_MODELS:
            selected = frame[frame.model == model]
            selection_path = out / "tuning/neural" / f"{model}_selected.yaml"
            selection = yaml.safe_load(selection_path.read_text())
            for key, value in selection["selected"].items():
                require(
                    key in selected and bool(selected[key].eq(value).all()),
                    f"Selected neural parameter {key} not applied for {model}",
                )
            groups = selected.groupby(["seed", "split", "week"]).size()
            require(
                len(groups) == len(FINAL_SEEDS) * len(ALL_WEEKS)
                and bool((groups == 86 * 7).all()),
                f"Incomplete neural outputs for {model}",
            )
    elif stage == "classical_baselines":
        path = out / "baselines/classical_predictions.parquet"
        require(path.is_file(), f"Missing {path}")
        frame = pd.read_parquet(path)
        require(
            "dataset_fingerprint" in frame
            and bool(frame.dataset_fingerprint.eq(dataset_fingerprint()).all()),
            "Classical prediction dataset fingerprint mismatch",
        )
        for model in CLASSICAL_MODELS:
            selected = frame[frame.model == model]
            require(
                "model_fingerprint" in selected
                and bool(
                    selected.model_fingerprint.eq(baseline_fingerprint(model)).all()
                ),
                f"Classical model fingerprint mismatch for {model}",
            )
            groups = selected.groupby(["seed", "split", "week"]).size()
            require(
                len(groups) == len(ALL_WEEKS) and bool((groups == 86 * 7).all()),
                f"Incomplete outputs for {model}",
            )
    elif stage == "redlgcp_final":
        jobs_path = out / "jobs_test.txt"
        require(jobs_path.is_file(), f"Missing {jobs_path}")
        from ebro_train_many import config_hash, load_config, valid_run

        configs = [Path(p) for p in jobs_path.read_text().splitlines() if p.strip()]
        require(len(configs) == 80, f"Expected 80 test configs, got {len(configs)}")
        for config_path in configs:
            cfg = load_config(config_path)
            report = Path(cfg["report_root"])
            family = cfg["model_family"]
            candidates = list((report / family).glob(f"*_{cfg['run_name']}_*"))
            require(
                any(valid_run(p, config_hash(config_path), 86 * 7) for p in candidates),
                f"Missing or corrupt completed run for {config_path}",
            )
    elif stage == "redlgcp_scoring":
        path = out / "scores/redlgcp_scores.csv"
        require(path.is_file(), f"Missing score output {path}")
        scores = pd.read_csv(path)
        require(
            len(scores) == 80 and not scores.run.duplicated().any(),
            f"Incomplete/duplicate score output {path}",
        )
        require(
            set(scores.seed.astype(int)) == set(FINAL_SEEDS)
            and set(scores.week) == {week[0] for week in TEST_WEEKS},
            "Red-LGCP score output does not cover all seeds and test weeks",
        )
    elif stage == "final_evaluation":
        result_dir = out / "results"
        per_path = result_dir / "per_window_per_seed.csv"
        summary_path = result_dir / "summary.csv"
        tests_path = result_dir / "paired_tests.csv"
        table_path = result_dir / "tables.md"
        require(
            per_path.is_file()
            and summary_path.is_file()
            and tests_path.is_file()
            and table_path.is_file(),
            "Final evaluation files are incomplete",
        )
        per = pd.read_csv(per_path)
        #
        summary = pd.read_csv(
            summary_path,
            header=[0, 1],
            index_col=[0, 1],
        ).index.to_frame(index=False)
        #
        tests = pd.read_csv(tests_path)
        require(
            not per.duplicated(["model", "seed", "week"]).any(),
            "Final per-window metrics contain duplicate model/seed/week rows",
        )
        expected_tests = (len(CLASSICAL_MODELS) + len(NEURAL_MODELS)) * 7
        require(
            len(per) == 512, f"Expected 512 seed/week metric rows, found {len(per)}"
        )
        require(
            len(summary) == 20,
            f"Expected 20 model/month summaries, found {len(summary)}",
        )
        require(
            not summary.duplicated(["model", "month"]).any(),
            "Final summary contains duplicate model/month rows",
        )
        require(
            len(tests) == expected_tests,
            f"Expected {expected_tests} paired tests, found {len(tests)}",
        )
        require(
            table_path.stat().st_size > 100, "Final markdown table is empty or partial"
        )
    else:
        raise ValueError(f"Unknown stage verification: {stage}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--out", default="reports/rebuttal/ebro")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--out", default="reports/rebuttal/ebro_smoke")
    smoke_parser.add_argument("--workers", type=int, default=1)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--stage", required=True)
    verify_parser.add_argument("--out", default="reports/rebuttal/ebro")
    args = parser.parse_args()
    if args.command == "validate":
        summary = validate_data()
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        (out / "dataset_manifest.yaml").write_text(
            yaml.safe_dump(summary, sort_keys=False)
        )
        print(yaml.safe_dump(summary, sort_keys=False))
    elif args.command == "smoke":
        smoke(ROOT / args.out, max(1, args.workers))
    else:
        verify(args.stage, ROOT / args.out)
        print(f"Verified stage {args.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
