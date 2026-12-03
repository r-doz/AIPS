#!/usr/bin/env python3
"""Run config paths from a jobs file with bounded workers and resumable validation."""

from __future__ import annotations

import argparse
import concurrent.futures
from functools import lru_cache
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}
REQUIRED = (
    "params.yaml",
    "time_diagnostics.yaml",
    "model.pt",
    "hurdle_predictions.csv",
    "metrics.yaml",
    "metrics_nogate.yaml",
    "metrics_fixed.yaml",
    "metrics_lower.yaml",
    "metrics_higher.yaml",
)


@lru_cache(maxsize=4)
def cell_count(path: str) -> int:
    return int(
        pd.read_parquet(path, columns=["longitude", "latitude"])
        .drop_duplicates()
        .shape[0]
    )


def config_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: Path) -> dict:
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return cfg


def valid_predictions(
    run_dir: Path, prediction: pd.DataFrame, expected_rows: int
) -> bool:
    params = yaml.safe_load((run_dir / "params.yaml").read_text())
    start = pd.Timestamp(params["test_start_date"]).normalize()
    end = pd.Timestamp(params["test_end_date"]).normalize()
    expected_dates = pd.date_range(start, end, freq="D")
    if expected_rows % len(expected_dates):
        return False
    counts = pd.to_datetime(prediction.date).dt.normalize().value_counts()
    return (
        len(prediction) == expected_rows
        and len(counts) == len(expected_dates)
        and set(counts.index) == set(expected_dates)
        and bool((counts == expected_rows // len(expected_dates)).all())
    )


def valid_run(
    path: Path, expected_hash: str | None = None, expected_rows: int | None = None
) -> bool:
    try:
        marker = json.loads((path / ".SUCCESS").read_text())
        if expected_hash is not None and marker.get("config_sha256") != expected_hash:
            return False
        if not all(
            (path / name).is_file() and (path / name).stat().st_size > 0
            for name in REQUIRED
        ):
            return False
        checkpoint = torch.load(
            path / "model.pt", map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, dict) or not checkpoint.get("model_state"):
            return False
        pred = pd.read_csv(
            path / "hurdle_predictions.csv", usecols=["date", "observed"]
        )
        if pred.empty or pred.date.isna().any() or pred.observed.isna().any():
            return False
        if expected_rows is not None and not valid_predictions(
            path, pred, expected_rows
        ):
            return False
        for name in REQUIRED[4:]:
            metrics = yaml.safe_load((path / name).read_text())
            if not isinstance(metrics, dict) or not metrics:
                return False
            core_metrics = (
                "mae_obs",
                "rmse_obs",
                "wasserstein",
                "accuracy",
                "f1",
                "mean_ll_obs",
                "rmse_daily",
            )
            if any(
                key not in metrics
                or not isinstance(metrics[key], (int, float))
                or not math.isfinite(float(metrics[key]))
                for key in core_metrics
            ):
                return False
        return True
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        yaml.YAMLError,
        pd.errors.ParserError,
    ):
        return False


def run_one(config_path: Path, worker_id: int) -> tuple[str, int, str]:
    cfg = load_config(config_path)
    from ebro_protocol import dataset_fingerprint

    if cfg.get("ebro_data_fingerprint") != dataset_fingerprint():
        return str(config_path), 1, "config dataset fingerprint is missing or stale"
    digest = config_hash(config_path)
    start_date = pd.Timestamp(cfg["test_start_date"])
    end_date = pd.Timestamp(cfg["test_end_date"])
    years = cfg.get("years")
    years = years if isinstance(years, list) else [years]
    parquet = Path(cfg["parquet_path"])
    if not parquet.is_absolute():
        parquet = ROOT / parquet
    parquet = parquet.with_name(f"{parquet.stem}_{years[0]}{parquet.suffix}")
    n_cells = cell_count(str(parquet))
    expected_rows = ((end_date - start_date).days + 1) * n_cells
    report_root = Path(cfg["report_root"])
    if not report_root.is_absolute():
        report_root = ROOT / report_root
    family = str(cfg["model_family"])
    run_name = str(cfg["run_name"])
    run_parent = report_root / family
    candidates = (
        sorted(
            (p for p in run_parent.glob(f"*_{run_name}_*") if p.is_dir()), reverse=True
        )
        if run_parent.exists()
        else []
    )
    if any(valid_run(path, digest, expected_rows) for path in candidates):
        return str(config_path), 0, "already complete"

    log_dir = Path(
        os.environ.get("EBRO_JOB_LOG_DIR", ROOT / "reports/rebuttal/ebro/logs/jobs")
    )
    if not log_dir.is_absolute():
        log_dir = ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    safe = f"{family}_{run_name}_seed{cfg.get('np_seed', cfg.get('torch_seed', 1))}_{digest[:10]}"
    log_path = log_dir / f"{safe}.log"
    env = {**os.environ, **THREAD_ENV}
    env.setdefault("MPLBACKEND", "Agg")
    python = Path(sys.executable)
    command = [
        str(python),
        str(ROOT / "scripts/rebuttal/ebro_train.py"),
        "--config",
        str(config_path),
    ]
    start = time.time()
    with log_path.open("a") as log:
        log.write(
            f"\n[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] START worker={worker_id} config={config_path}\n"
        )
        log.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(
            f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] EXIT={result.returncode} seconds={time.time() - start:.1f}\n"
        )
        log.flush()
    if result.returncode:
        return str(config_path), result.returncode, f"failed; log={log_path}"

    candidates = sorted(
        (p for p in run_parent.glob(f"*_{run_name}_*") if p.is_dir()), reverse=True
    )
    target = next(
        (path for path in candidates if valid_outputs(path, expected_rows)), None
    )
    if target is None:
        return (
            str(config_path),
            1,
            f"training exited 0 but outputs failed validation; log={log_path}",
        )
    marker = {
        "config": str(
            config_path.relative_to(ROOT)
            if config_path.is_relative_to(ROOT)
            else config_path
        ),
        "config_sha256": digest,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prediction_rows": expected_rows,
    }
    tmp = target / ".SUCCESS.tmp"
    tmp.write_text(json.dumps(marker, indent=2) + "\n")
    tmp.replace(target / ".SUCCESS")
    return str(config_path), 0, f"completed; run={target}"


def valid_outputs(path: Path, expected_rows: int) -> bool:
    try:
        if not all(
            (path / name).is_file() and (path / name).stat().st_size > 0
            for name in REQUIRED
        ):
            return False
        checkpoint = torch.load(
            path / "model.pt", map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, dict) or not checkpoint.get("model_state"):
            return False
        pred = pd.read_csv(
            path / "hurdle_predictions.csv", usecols=["date", "observed"]
        )
        if pred.empty or pred.date.isna().any() or pred.observed.isna().any():
            return False
        if not valid_predictions(path, pred, expected_rows):
            return False
        for name in REQUIRED[4:]:
            metrics = yaml.safe_load((path / name).read_text())
            if not isinstance(metrics, dict) or not metrics:
                return False
            core_metrics = (
                "mae_obs",
                "rmse_obs",
                "wasserstein",
                "accuracy",
                "f1",
                "mean_ll_obs",
                "rmse_daily",
            )
            if any(
                key not in metrics
                or not isinstance(metrics[key], (int, float))
                or not math.isfinite(float(metrics[key]))
                for key in core_metrics
            ):
                return False
        return True
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        yaml.YAMLError,
        pd.errors.ParserError,
    ):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    jobs_file = args.jobs if args.jobs.is_absolute() else ROOT / args.jobs
    if not jobs_file.is_file():
        ap.error(f"Jobs file not found: {jobs_file}")
    jobs = []
    for raw in jobs_file.read_text().splitlines():
        value = raw.strip()
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Config listed in jobs file not found: {path}")
        jobs.append(path)
    if not jobs:
        print(f"No jobs in {jobs_file}")
        return 0
    failures = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        futures = {
            pool.submit(run_one, path, i % max(1, args.workers)): path
            for i, path in enumerate(jobs)
        }
        for future in concurrent.futures.as_completed(futures):
            config, code, message = future.result()
            print(f"[{code}] {config}: {message}", flush=True)
            if code:
                failures.append(config)
    if failures:
        print(f"Failed jobs ({len(failures)}/{len(jobs)}):", file=sys.stderr)
        for config in failures:
            print(f"  {config}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
