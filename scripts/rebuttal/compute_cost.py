"""Computational cost of Red-LGCP and the baselines (rebuttal).

Reruns every method of Table 1 from its definitive per-run config on the same test week (seed 1,
15-21 November 2025: training on all days before it, prediction of the week), one after the other on the
same machine with one thread (OMP/MKL/OpenBLAS and torch), and records the wall-clock time of the whole
script (data preparation, fitting, prediction and the files it writes). Outputs go to
reports/rebuttal/compute_cost/runs; the definitive folders are not touched.
For Red-LGCP, ik_timing.py also splits the cost into training steps and test-set prediction.

Usage (from scripts/rebuttal): python compute_cost.py
Output: reports/rebuttal/compute_cost/timings.csv
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pandas as pd
import yaml

from svgp_residual import ROOT

OUT = ROOT / "reports/rebuttal/compute_cost"
WEEK = "2025_november_15_21"
METHODS = {  # name: (training script, definitive results folder)
    "LAP": ("13_evaluate_last_available_poisson.py", "seeded_monthly_windows/13_evaluate_last_available_poisson"),
    "GCMP": ("12b_global_cell_mean.py", "seeded_monthly_windows/12b_global_cell_mean"),
    "Poisson GLM": ("14_train_window_poisson_glm.py", "seeded_monthly_windows_salinity/14_train_window_poisson_glm"),
    "GNN": ("15_train_gnn.py", "seeded_monthly_windows_salinity_gnn_cellpoisson/15_train_gnn"),
    "ConvLSTM": ("18_train_convlstm.py", "seeded_monthly_windows_salinity/18_train_convlstm"),
    "Red-LGCP": ("11c_train_hurdle_lgcp.py", "seeded_monthly_windows_hurdle"),
}
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def main():
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (script, folder) in METHODS.items():
        cfg = yaml.safe_load(open(ROOT / "reports" / folder / "seed_1/configs" / f"{WEEK}.yaml"))
        cfg["report_root"] = str(OUT / "runs" / name.replace(" ", "_"))
        path = OUT / "configs" / f"{name.replace(' ', '_')}.yaml"
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
        t0 = time.perf_counter()
        with open(str(path) + ".log", "w") as log:
            code = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(path)],
                                  cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
        sec = time.perf_counter() - t0
        rows.append({"method": name, "seconds": round(sec, 1), "exit": code})
        print(f"{name:12s} {sec:8.1f} s  exit={code}", flush=True)
    # Red-LGCP: training steps and test-set prediction, from the same config
    red = OUT / "configs/Red-LGCP.yaml"
    subprocess.run([sys.executable, str(ROOT / "scripts/rebuttal/ik_timing.py"), "--config", str(red), "--M", "300",
                    "--steps", "50", "--out", str(OUT / "red_lgcp_split.csv")], cwd=ROOT, env=ENV, check=True)
    pd.DataFrame(rows).to_csv(OUT / "timings.csv", index=False)
    print(pd.read_csv(OUT / "red_lgcp_split.csv").to_string(index=False))


if __name__ == "__main__":
    main()
