#!/usr/bin/env python3
"""Train one Red-LGCP Ebro configuration using the unchanged central script."""

from __future__ import annotations

import argparse

import torch

from twostage_hurdle import load_train_module


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    mod = load_train_module()
    cfg = mod.base.load_config(args.config)
    cfg["kernel_config"]["spacetime_composition"] = cfg["model"].get(
        "spatial_composition", "sum"
    )
    if cfg.get("dtype", "float32") == "float64":
        set_dtype = torch.set_default_dtype
        torch.set_default_dtype = lambda _: set_dtype(torch.float64)
    mod.main(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
