#!/usr/bin/env python3
"""Score the 80 Ebro Red-LGCP test runs and build seed/week tables."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

import ik_score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    base = ROOT / "reports/rebuttal/ebro"
    ik_score.BASE = base
    configs = [
        Path(p) for p in (base / "jobs_test.txt").read_text().splitlines() if p.strip()
    ]
    if len(configs) != 80:
        raise RuntimeError(f"Expected 80 final config paths, found {len(configs)}")
    from ebro_train_many import config_hash, load_config, valid_run

    jobs = []
    for config_path in configs:
        cfg = load_config(config_path)
        report = Path(cfg["report_root"])
        candidates = sorted(
            (report / cfg["model_family"]).glob(f"*_{cfg['run_name']}_*"), reverse=True
        )
        run = next(
            (
                path
                for path in candidates
                if valid_run(path, config_hash(config_path), 86 * 7)
            ),
            None,
        )
        if run is None:
            raise RuntimeError(f"No valid completed run for {config_path}")
        jobs.append(("ebro", run))
    if not jobs:
        raise RuntimeError("No Ebro Red-LGCP model.pt runs found")

    out = base / "scores"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "redlgcp_scores.csv"
    try:
        old = pd.read_csv(target) if target.exists() else pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError):
        target.rename(target.with_name(f"{target.name}.corrupt-{int(time.time())}"))
        old = pd.DataFrame()
    current_runs = {str(job[1].relative_to(ROOT)) for job in jobs}
    if not old.empty:
        old = old[old.run.isin(current_runs)]
    done = set(old["run"]) if not old.empty and "run" in old else set()
    pending = [job for job in jobs if str(job[1].relative_to(ROOT)) not in done]
    rows = old.to_dict(orient="records") if not old.empty else []
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = {ex.submit(ik_score.score, job): job for job in pending}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            tmp = target.with_suffix(".tmp.csv")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(target)
            print(f"Scored {len(rows)}/{len(jobs)}: {row['run']}", flush=True)
    df = pd.read_csv(target) if target.exists() else pd.DataFrame()
    if len(df) != 80 or df.run.duplicated().any():
        raise RuntimeError(f"Expected 80 unique scored Red-LGCP runs, found {len(df)}")
    print(f"Scored {len(df)} Red-LGCP runs → {out / 'redlgcp_scores.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
