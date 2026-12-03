"""Single source of truth for the Ebro experiment dataset and date protocol."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "ebro_vGearAndFlag"
PARQUET_BASE = "data/processed/ebro_vGearAndFlag/cpr_gfw.parquet"
YEARS = [2024, 2025]
TUNING_SEEDS = [1, 2]
FINAL_SEEDS = list(range(1, 11))

# Validation blocks are wholly before each held-out test month. The original Venice
# date ranges crossed into May 1-4 and Nov 1-2, so those days cannot be reused here.
VAL_WEEKS = [
    ("2025_val_may_w1", "2025-04-17", "2025-04-23", "may"),
    ("2025_val_may_w2", "2025-04-24", "2025-04-30", "may"),
    ("2025_val_nov_w1", "2025-10-18", "2025-10-24", "november"),
    ("2025_val_nov_w2", "2025-10-25", "2025-10-31", "november"),
]
TEST_WEEKS = [
    (
        f"2025_{month}_{day:02d}_{day + 6:02d}",
        f"2025-{month_number:02d}-{day:02d}",
        f"2025-{month_number:02d}-{day + 6:02d}",
        month,
    )
    for month, month_number in (("may", 5), ("november", 11))
    for day in (1, 8, 15, 22)
]
ALL_WEEKS = [("val", *week) for week in VAL_WEEKS] + [
    ("test", *week) for week in TEST_WEEKS
]


def dataset_paths() -> list[Path]:
    base = ROOT / PARQUET_BASE
    return [base.with_name(f"{base.stem}_{year}{base.suffix}") for year in YEARS]


@lru_cache(maxsize=1)
def dataset_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in dataset_paths():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Ebro parquet: {path}")
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def baseline_fingerprint(model: str) -> str:
    digest = hashlib.sha256(model.encode("utf-8"))
    if model == "GLM":
        selection = ROOT / "reports/rebuttal/ebro/tuning/poisson_glm_selected.yaml"
    elif model == "Hurdle GLM":
        selection = ROOT / "reports/rebuttal/ebro/tuning/hurdle_glm_selected.yaml"
    else:
        selection = None
    if selection is not None:
        if not selection.is_file():
            raise FileNotFoundError(f"Missing baseline tuning selection: {selection}")
        digest.update(selection.read_bytes())
    return digest.hexdigest()


def assert_validation_disjoint() -> None:
    for _, val_start, val_end, _ in VAL_WEEKS:
        for _, test_start, test_end, _ in TEST_WEEKS:
            if not (val_end < test_start or val_start > test_end):
                raise ValueError(
                    f"Validation interval {val_start}..{val_end} overlaps test {test_start}..{test_end}"
                )


assert_validation_disjoint()
