#!/usr/bin/env python3
"""Score the 80 Ebro Red-LGCP test runs and build seed/week tables."""

from __future__ import annotations

import argparse
import os
import sys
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
    jobs = [
        (f"ebro", p.parent)
        for p in sorted((base / "runs/redlgcp").glob("seed_*/runs/*/*/model.pt"))
    ]
    if not jobs:
        raise RuntimeError("No Ebro Red-LGCP model.pt runs found")

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for part in ex.map(ik_score._one, jobs, chunksize=1) for r in part]

    out = base / "scores"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "redlgcp_scores.csv", index=False)
    print(f"Scored {len(df)} Red-LGCP runs → {out / 'redlgcp_scores.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
