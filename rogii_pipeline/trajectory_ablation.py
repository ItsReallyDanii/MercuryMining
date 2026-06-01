"""Trajectory feature ablations for v2 ROGII experiments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


RAW_TRAIN_TEST_SAFE_HORIZONTAL_COLUMNS: tuple[str, ...] = ("MD", "X", "Y", "Z", "GR", "TVT_input")
RAW_TRAIN_ONLY_HORIZONTAL_COLUMNS: tuple[str, ...] = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA", "TVT")
RAW_TRAIN_TEST_SAFE_TYPEWELL_COLUMNS: tuple[str, ...] = ("TVT", "GR")
RAW_TRAIN_ONLY_TYPEWELL_COLUMNS: tuple[str, ...] = ("Geology",)

RAW_TRAJECTORY_COLUMNS: tuple[str, ...] = ("X", "Y", "Z")
V1_TRAJECTORY_EXACT_COLUMNS: tuple[str, ...] = (
    "z",
    "dx",
    "dy",
    "dz",
    "dxy",
    "dzdmd",
    "dxdmd",
    "dydmd",
    "slp_z",
)
V1_TRAJECTORY_PREFIXES: tuple[str, ...] = (
    "spatial_",
    "dense_",
    "tvt_dense",
    "pf_z",
    "tvtF_",
    "tvtFw_",
    "tvtF50_",
    "bw_",
    "bww_",
    "bw50_",
)
FORBIDDEN_DIRECT_FEATURE_COLUMNS: frozenset[str] = frozenset({"TVT", "target", "TVT_input"})


@dataclass(frozen=True)
class FeatureSafetyReport:
    requested_count: int
    safe_count: int
    missing_from_train: tuple[str, ...]
    missing_from_test: tuple[str, ...]
    forbidden: tuple[str, ...]

    @property
    def is_safe(self) -> bool:
        return not self.missing_from_train and not self.missing_from_test and not self.forbidden


def identify_trajectory_columns(df: pd.DataFrame) -> list[str]:
    """Return observed raw/v1 trajectory or spatial columns.

    This is intentionally schema-driven. It detects columns that are present; it
    does not synthesize missing trajectory fields such as inclination or azimuth.
    """

    found: list[str] = []
    for col in df.columns:
        if col in RAW_TRAJECTORY_COLUMNS or col in V1_TRAJECTORY_EXACT_COLUMNS:
            found.append(col)
            continue
        if any(col.startswith(prefix) for prefix in V1_TRAJECTORY_PREFIXES):
            found.append(col)
    return found


def _as_bool_mask(mask: Iterable[bool], index: pd.Index) -> pd.Series:
    out = pd.Series(mask, index=index, dtype=bool)
    if len(out) != len(index):
        raise ValueError(f"ps_mask length {len(out)} does not match DataFrame length {len(index)}")
    return out


def _last_pre_ps_value(series: pd.Series, ps_mask: pd.Series) -> object:
    pre = series.loc[~ps_mask]
    if pre.empty:
        raise ValueError(f"Cannot anchor {series.name!r}: no pre-Prediction-Start rows are available.")
    valid = pre.dropna()
    if valid.empty:
        raise ValueError(f"Cannot anchor {series.name!r}: all pre-Prediction-Start values are NaN.")
    return valid.iloc[-1]


def mask_post_ps_trajectory(
    df: pd.DataFrame,
    ps_mask: Iterable[bool],
    columns: Sequence[str],
    method: str,
) -> pd.DataFrame:
    """Create a controlled post-PS trajectory variant.

    Supported methods:
    - ``keep``: return the input unchanged.
    - ``freeze_at_ps``: replace post-PS values with the last pre-PS value.
    - ``relative_from_ps``: replace post-PS values with deltas from the last
      pre-PS value.
    - ``drop``: remove the requested columns.
    """

    method = method.strip().lower()
    if method not in {"keep", "freeze_at_ps", "relative_from_ps", "drop"}:
        raise ValueError(f"Unsupported trajectory masking method: {method!r}")

    present = [c for c in columns if c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Trajectory columns not present in DataFrame: {missing}")

    if method == "keep":
        return df.copy()
    if method == "drop":
        return df.drop(columns=present).copy()

    out = df.copy()
    mask = _as_bool_mask(ps_mask, out.index)
    for col in present:
        anchor = _last_pre_ps_value(out[col], mask)
        if method == "freeze_at_ps":
            out.loc[mask, col] = anchor
        elif method == "relative_from_ps":
            out.loc[mask, col] = out.loc[mask, col] - anchor
    return out


def add_trajectory_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add PS-relative flags that are computable for train and test rows."""

    out = df.copy()
    if "TVT_input" not in out.columns:
        return out

    ps_mask = out["TVT_input"].isna()
    out["is_post_ps"] = ps_mask.astype(np.int8)
    if ps_mask.any():
        first_ps_pos = int(np.flatnonzero(ps_mask.to_numpy())[0])
        row_pos = np.arange(len(out), dtype=np.int32)
        out["rows_from_ps"] = row_pos - first_ps_pos
        out["rows_after_ps"] = np.maximum(row_pos - first_ps_pos, 0).astype(np.int32)
        if "MD" in out.columns:
            pre = out.loc[~ps_mask, "MD"].dropna()
            if not pre.empty:
                ps_md = float(pre.iloc[-1])
                out["md_since_ps"] = out["MD"].astype(float) - ps_md
                out["md_after_ps"] = np.maximum(out["md_since_ps"], 0.0)
    else:
        out["rows_from_ps"] = 0
        out["rows_after_ps"] = 0
        if "MD" in out.columns:
            out["md_since_ps"] = 0.0
            out["md_after_ps"] = 0.0
    return out


def validate_train_test_safe_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: Sequence[str],
    *,
    raise_on_error: bool = True,
) -> FeatureSafetyReport:
    """Validate that selected feature columns are train/test computable."""

    requested = tuple(dict.fromkeys(features))
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)
    missing_train = tuple(c for c in requested if c not in train_cols)
    missing_test = tuple(c for c in requested if c not in test_cols)
    forbidden = tuple(c for c in requested if c in FORBIDDEN_DIRECT_FEATURE_COLUMNS or c.lower() == "tvt")
    report = FeatureSafetyReport(
        requested_count=len(requested),
        safe_count=len(requested) - len(set(missing_train) | set(missing_test) | set(forbidden)),
        missing_from_train=missing_train,
        missing_from_test=missing_test,
        forbidden=forbidden,
    )
    if raise_on_error and not report.is_safe:
        raise ValueError(
            "Unsafe feature list: "
            f"missing_from_train={list(missing_train)}, "
            f"missing_from_test={list(missing_test)}, "
            f"forbidden={list(forbidden)}"
        )
    return report
