#!/usr/bin/env python3
"""Create the 80 Red-LGCP test configs for the Ebro Delta (10 seeds x 8 weekly windows)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from svgp_residual import ROOT

VAL_WEEKS = [
    ("2025_val_may_w1", "2025-04-21", "2025-04-27", "may"),
    ("2025_val_may_w2", "2025-04-28", "2025-05-04", "may"),
    ("2025_val_nov_w1", "2025-10-20", "2025-10-26", "november"),
    ("2025_val_nov_w2", "2025-10-27", "2025-11-02", "november"),
]
TEST_WEEKS = [
    (
        f"2025_{month}_{day:02d}_{day + 6:02d}",
        f"2025-{month_no:02d}-{day:02d}",
        f"2025-{month_no:02d}-{day + 6:02d}",
        month,
    )
    for month, month_no in (("may", 5), ("november", 11))
    for day in (1, 8, 15, 22)
]


def base_config() -> dict:
    return yaml.safe_load((ROOT / "config/rebuttal/ebro_redlgcp.yaml").read_text())


def write(path: Path, cfg: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, path.open("w"), sort_keys=False)
    return str(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/rebuttal/ebro")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--only-validation", action="store_true")
    args = ap.parse_args()

    if "-" in args.seeds:
        lo, hi = map(int, args.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s]

    out = ROOT / args.out
    jobs = []
    weeks = VAL_WEEKS if args.only_validation else TEST_WEEKS
    for seed in seeds:
        for name, start, end, _month in weeks:
            cfg = copy.deepcopy(base_config())
            cfg.update(
                {
                    "np_seed": seed,
                    "data_seed": seed,
                    "torch_seed": seed,
                    "test_start_date": start,
                    "test_end_date": end,
                    "run_name": name,
                    "model_family": name,
                    "report_root": str(out / "runs/redlgcp" / f"seed_{seed}" / "runs"),
                }
            )
            rel = (
                Path("configs")
                / ("validation" if args.only_validation else "test")
                / f"seed_{seed}"
                / f"{name}.yaml"
            )
            jobs.append(write(out / rel, cfg))

    jobs_path = out / (
        "jobs_validation.txt" if args.only_validation else "jobs_test.txt"
    )
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    jobs_path.write_text("".join(job + "\n" for job in jobs))
    print(f"Wrote {len(jobs)} configs → {out}")
    print(f"Jobs → {jobs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
