"""Anti-leakage and input validation for ROGII training runs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


REQUIRED_TRAIN_COLUMNS = {"id", "well", "target", "last_known_tvt", "pf_ancc", "md_since"}
TARGET_FORBIDDEN_FEATURES = {"id", "well", "target", "TVT", "TVT_input"}


def validate_dataset_root(dataset_root: Path) -> None:
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"
    sample_sub = dataset_root / "sample_submission.csv"
    missing = [p for p in (train_dir, test_dir, sample_sub) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Dataset root is missing required paths: {[str(p) for p in missing]}")


def validate_feature_frame(train_df: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_TRAIN_COLUMNS - set(train_df.columns))
    if missing:
        raise KeyError(f"Training feature frame is missing required columns: {missing}")
    if train_df["target"].isna().any():
        raise ValueError("Training target contains NaN values.")
    if train_df["well"].nunique() < 2:
        raise ValueError("At least two wells are required for grouped CV.")


def validate_feature_list(feature_names: Sequence[str]) -> None:
    bad = sorted(set(feature_names) & TARGET_FORBIDDEN_FEATURES)
    if bad:
        raise ValueError(f"Feature list contains forbidden leakage columns: {bad}")
    if any(c.lower() == "tvt" for c in feature_names):
        raise ValueError("Feature list contains raw TVT target column.")
    if not feature_names:
        raise ValueError("Feature list is empty.")


def validate_group_splits(groups: Iterable[str], splits: Sequence[tuple[np.ndarray, np.ndarray]]) -> None:
    group_arr = np.asarray(list(groups)).astype(str)
    seen_valid_wells: set[str] = set()
    for fold, (train_idx, valid_idx) in enumerate(splits):
        train_wells = set(group_arr[train_idx])
        valid_wells = set(group_arr[valid_idx])
        overlap = train_wells & valid_wells
        if overlap:
            raise ValueError(f"GroupKFold leakage in fold {fold}: train/valid overlap {sorted(overlap)[:10]}")
        seen_valid_wells.update(valid_wells)
    missing_valid = set(group_arr) - seen_valid_wells
    if missing_valid:
        raise ValueError(f"Some wells never appear in validation folds: {sorted(missing_valid)[:10]}")


def validate_no_eval_target_feature_leakage_from_source(source_module: Path) -> dict[str, object]:
    """Static guard against using eval-row TVT before target assignment.

    The recovered feature builder should only read eval-row `TVT` when assigning
    `result["target"]` after feature construction. This source-level guard is
    deterministic and avoids false positives from stochastic PF/DTW features.
    """

    text = source_module.read_text(encoding="utf-8")
    match = re.search(r"^def build_well\(.*?^def build_dataset\(", text, flags=re.M | re.S)
    if match is None:
        raise ValueError(f"Could not locate build_well source in {source_module}")

    build_well_src = match.group(0)
    target_pos = build_well_src.find("result['target']")
    if target_pos < 0:
        target_pos = build_well_src.find('result["target"]')
    if target_pos < 0:
        raise ValueError("build_well does not contain an explicit result['target'] assignment.")

    pre_target = build_well_src[:target_pos]
    forbidden_patterns = [
        r"ev\s*\[\s*['\"]TVT['\"]\s*\]\s*\.\s*(to_numpy|values|astype|iloc|loc)",
        r"ev\s*\.\s*TVT\s*\.\s*(to_numpy|values|astype|iloc|loc)",
        r"hw\s*\[\s*['\"]TVT['\"]\s*\]\s*\.\s*(to_numpy|values|astype|iloc|loc)",
        r"hw\s*\.\s*TVT\s*\.\s*(to_numpy|values|astype|iloc|loc)",
    ]
    hits: list[str] = []
    for pattern in forbidden_patterns:
        hits.extend(re.findall(pattern, pre_target))
    if hits:
        raise ValueError(
            "Potential target leakage: build_well appears to read eval-row TVT before target assignment."
        )

    return {
        "source_module": str(source_module),
        "build_well_checked": True,
        "target_assignment_offset": int(target_pos),
        "forbidden_patterns": forbidden_patterns,
    }
