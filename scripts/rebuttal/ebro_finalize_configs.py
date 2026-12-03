#!/usr/bin/env python3
"""Apply Ebro tuning selections and materialize immutable final Red-LGCP configs."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
from ebro_protocol import TEST_WEEKS, YEARS, dataset_fingerprint


def read_selection(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required tuning output: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("selected"), dict):
        raise ValueError(f"Invalid selection file: {path}")
    return data["selected"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/rebuttal/ebro")
    ap.add_argument("--seeds", default="1-10")
    args = ap.parse_args()

    out = ROOT / args.out
    tuning = out / "tuning"
    lr = read_selection(tuning / "selection_lr.yaml")
    spatial = read_selection(tuning / "selection_spatial_ls.yaml")
    temporal = read_selection(tuning / "selection_temporal_ls.yaml")
    tau_path = tuning / "tau.yaml"
    if not tau_path.is_file():
        raise FileNotFoundError(f"Missing required tuning output: {tau_path}")
    tau = yaml.safe_load(tau_path.read_text())
    final_setting = {**lr, **spatial, **temporal}
    if not all(name in final_setting for name in ("lr", "spatial_ls", "temporal_ls")):
        raise ValueError(f"Incomplete selected Red-LGCP parameters: {final_setting}")
    if tau.get("setting") != (
        f"lr{final_setting['lr']:g}_ls{final_setting['spatial_ls']:g}_lt{final_setting['temporal_ls']:g}"
    ):
        raise ValueError("tau.yaml was selected for a different Red-LGCP setting")
    fingerprint = dataset_fingerprint()
    for path in (
        tuning / "selection_lr.yaml",
        tuning / "selection_spatial_ls.yaml",
        tuning / "selection_temporal_ls.yaml",
        tau_path,
    ):
        saved = yaml.safe_load(path.read_text()).get("dataset_fingerprint")
        if saved != fingerprint:
            raise ValueError(f"Tuning output {path} belongs to a different dataset")

    if "-" in args.seeds:
        lo, hi = map(int, args.seeds.split("-"))
        seeds = list(range(lo, hi + 1))
    else:
        seeds = [int(value) for value in args.seeds.split(",") if value]
    base = yaml.safe_load((ROOT / "config/rebuttal/ebro_redlgcp.yaml").read_text())
    base["ebro_data_fingerprint"] = fingerprint
    if base["years"] != YEARS:
        raise ValueError(
            f"Config years {base['years']} differ from central Ebro years {YEARS}"
        )
    destination = out / "final_configs/redlgcp"
    destination.mkdir(parents=True, exist_ok=True)
    baseline_dir = out / "final_configs/classical"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    glm_selection = yaml.safe_load((tuning / "poisson_glm_selected.yaml").read_text())[
        "selected"
    ]
    hurdle_selection = yaml.safe_load(
        (tuning / "hurdle_glm_selected.yaml").read_text()
    )["selected"]
    for path in (
        tuning / "poisson_glm_selected.yaml",
        tuning / "hurdle_glm_selected.yaml",
    ):
        if yaml.safe_load(path.read_text()).get("dataset_fingerprint") != fingerprint:
            raise ValueError(
                f"Baseline selection {path} belongs to a different dataset"
            )
    glm_cfg = yaml.safe_load((ROOT / "config/rebuttal/ebro_glm.yaml").read_text())
    glm_cfg["ebro_data_fingerprint"] = fingerprint
    glm_cfg.update(glm_selection)
    (baseline_dir / "poisson_glm.yaml").write_text(
        yaml.safe_dump(glm_cfg, sort_keys=False)
    )
    hurdle_cfg = dict(glm_cfg)
    hurdle_cfg.update(hurdle_selection)
    (baseline_dir / "hurdle_glm.yaml").write_text(
        yaml.safe_dump(hurdle_cfg, sort_keys=False)
    )
    jobs = []
    for seed in seeds:
        for name, start, end, _month in TEST_WEEKS:
            cfg = copy.deepcopy(base)
            cfg["lr"] = float(final_setting["lr"])
            spatial_rbf = [
                k for k in cfg["model"]["spatial_kernels"] if k["type"].lower() == "rbf"
            ]
            max(spatial_rbf, key=lambda k: float(k["hyperparameters"]["lengthscale"]))[
                "hyperparameters"
            ]["lengthscale"] = float(final_setting["spatial_ls"])
            temporal_rbf = next(
                k
                for k in cfg["model"]["temporal_kernels"]
                if k["type"].lower() == "rbf"
            )
            temporal_rbf["hyperparameters"]["lengthscale"] = float(
                final_setting["temporal_ls"]
            )
            cfg["zero_gate"]["threshold"] = float(tau["tau_f1"])
            cfg.update(
                np_seed=seed,
                data_seed=seed,
                torch_seed=seed,
                test_start_date=start,
                test_end_date=end,
                run_name=name,
                model_family=name,
                report_root=str(out / "runs/redlgcp" / f"seed_{seed}" / "runs"),
                ebro_tuning={"selected": final_setting, "tau": tau},
            )
            path = destination / f"seed_{seed}" / f"{name}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            jobs.append(str(path))
    (out / "jobs_test.txt").write_text("".join(path + "\n" for path in jobs))
    (destination / "selected_parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "red_lgcp": final_setting,
                "tau": tau,
                "seeds": seeds,
                "test_weeks": [w[0] for w in TEST_WEEKS],
            },
            sort_keys=False,
        )
    )
    neural_names = [
        "GNN",
        "GNN-hurdle",
        "ConvLSTM",
        "ConvLSTM-lag",
        "ConvLSTM-lag-hurdle",
    ]
    neural_selections = {}
    for model in neural_names:
        path = out / "tuning/neural" / f"{model}_selected.yaml"
        data = yaml.safe_load(path.read_text())
        if data.get("dataset_fingerprint") != fingerprint:
            raise ValueError(f"Neural selection {path} belongs to a different dataset")
        neural_selections[model] = data["selected"]
    (out / "final_configs/selected_parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset": "ebro_vGearAndFlag",
                "dataset_fingerprint": fingerprint,
                "years": YEARS,
                "red_lgcp": final_setting,
                "red_lgcp_tau": tau,
                "poisson_glm": glm_selection,
                "hurdle_glm": hurdle_selection,
                "neural": neural_selections,
            },
            sort_keys=False,
        )
    )
    print(
        f"Wrote {len(jobs)} final configs using {final_setting} and tau_f1={tau['tau_f1']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
