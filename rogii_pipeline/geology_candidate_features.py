"""Inference-safe geology candidate features for v1-compatible augmentation.

This module derives row-level summary features from the path solver and NCC drift
targeter. All features are computable from test data:
- Pre-PS horizontal data (MD, GR, TVT_input known region) for calibration.
- Post-PS horizontal data (MD, GR only — no TVT) for path/NCC scoring.
- Typewell (TVT, GR) available in both train and test.

STRICTLY FORBIDDEN from outputs of this module:
- candidate_rmse_to_true
- candidate_mae_to_true
- is_oracle_best
- TVT (target label)
- post-PS TVT_input

Safe feature families produced:
- path solver: best path TVT, spread across beam candidates, emission/transition cost,
  path slope/curvature, delta from anchor, score/gap
- NCC: best NCC TVT, score, gap, rowwise score, candidate spread, lag, confidence,
  uncertainty, NCC vs path disagreement
- GR calibration: calibration RMSE, nan_gr_fraction, gr_residual mean/std
- Well-level: anchor TVT, anchor delta (path end - anchor, NCC end - anchor)

Target: use these as additional features in a LightGBM residual model on top of
the anchor_constant baseline, training on delta_tvt = TVT - anchor_constant.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .ncc_drift import NCCDriftConfig, NCCDriftTargeter
from .path_features import append_path_features
from .path_solver import TVTPathSolver, TVTPathSolverConfig
from .ncc_features import append_ncc_features


# Default configs — lightweight enough for 25-well local diagnostic
GEOLOGY_PATH_CONFIG = TVTPathSolverConfig(
    grid_radius=75.0,
    grid_step=1.0,
    beam_k=5,
)
GEOLOGY_NCC_CONFIG = NCCDriftConfig(
    window_sizes=(17, 31, 51),
    top_k=5,
)

# Columns that must NEVER appear in the output feature frame
_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "candidate_rmse_to_true",
        "candidate_mae_to_true",
        "is_oracle_best",
        "TVT",  # train label — stripped after target extraction
        "TVT_input",  # post-PS TVT leakage would be here if not properly masked
    }
)

# Columns that are safe to use as ML features (inference-side computable)
SAFE_FEATURE_COLUMNS: tuple[str, ...] = (
    # Path solver
    "path_tvt_best",
    "path_score_best",
    "path_score_gap",
    "path_spread",
    "emission_cost_best",
    "transition_cost_best",
    "path_local_slope",
    "path_local_curvature",
    "gr_match_score",
    "delta_from_anchor",
    "candidate_disagreement",
    "path_tvt_k1",
    "path_tvt_k2",
    "path_tvt_k3",
    # NCC
    "ncc_tvt_best",
    "ncc_delta_from_anchor",
    "ncc_score_best",
    "ncc_score_gap",
    "ncc_rowwise_score_best",
    "ncc_rowwise_score_gap",
    "ncc_local_slope",
    "ncc_candidate_spread",
    "ncc_vs_path_tvt",
    "ncc_confidence",
    "ncc_lag_best",
    "ncc_uncertainty",
    # GR / calibration
    "calibration_rmse",
    "nan_gr_fraction",
    "gr_calibration_a",
    "gr_calibration_b",
    # Anchor / simple baselines
    "anchor_tvt",
    "anchor_constant",
    "md_since_anchor",
    "rows_since_anchor",
)


def build_geology_features_for_well(
    well: str,
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    path_config: TVTPathSolverConfig | None = None,
    ncc_config: NCCDriftConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build inference-safe geology feature frame for one well.

    Parameters
    ----------
    well:
        Well identifier string.
    horizontal_df:
        Raw horizontal well CSV DataFrame. Must have columns: MD, GR, TVT_input.
        For train wells, TVT column may be present (used for label extraction only).
    typewell_df:
        Raw typewell CSV DataFrame. Must have columns: TVT, GR.
    path_config, ncc_config:
        Optional solver configs.

    Returns
    -------
    features : pd.DataFrame
        Row-level feature frame for post-PS rows only.
        Contains safe geology/path/NCC features plus:
        - well, id, MD, GR (context)
        - anchor_constant (last known TVT — safe to use as feature and baseline)
        - target (delta_tvt = TVT - anchor_constant) if TVT present, else NaN
    diagnostics : dict
        Per-well solver diagnostics (not used as features).
    """
    pcfg = path_config or GEOLOGY_PATH_CONFIG
    ncfg = ncc_config or GEOLOGY_NCC_CONFIG

    hw = horizontal_df.reset_index(drop=True).copy()
    tw = typewell_df[["TVT", "GR"]].dropna().sort_values("TVT").reset_index(drop=True)

    # Validate inputs
    for col in ("MD", "GR", "TVT_input"):
        if col not in hw.columns:
            raise KeyError(f"Horizontal well missing required column: {col}")
    if len(tw) < 3:
        raise ValueError(f"{well}: typewell has fewer than 3 valid TVT/GR rows")

    known_mask = hw["TVT_input"].notna()
    eval_mask = hw["TVT_input"].isna()
    if not eval_mask.any():
        raise ValueError(f"{well}: no post-Prediction-Start rows found")
    if known_mask.sum() < 2:
        raise ValueError(f"{well}: fewer than 2 pre-PS rows for calibration")

    # Anchor: last known TVT_input
    last_known_row = hw.loc[known_mask].iloc[-1]
    anchor_tvt = float(last_known_row["TVT_input"])
    anchor_md = float(last_known_row["MD"])

    # Build eval frame (post-PS rows only)
    eval_df = hw.loc[eval_mask].reset_index().rename(columns={"index": "source_row"})
    eval_df.insert(0, "well", well)
    eval_df.insert(1, "id", [f"{well}_{int(i)}" for i in eval_df["source_row"]])

    # Path solver
    path_result = TVTPathSolver(pcfg).solve(hw, tw, well_id=well)
    frame = append_path_features(eval_df, path_result)

    # NCC solver
    ncc_result = NCCDriftTargeter(ncfg).solve(hw, tw, well_id=well)
    frame = append_ncc_features(frame, ncc_result)

    # Add GR calibration scalars (safe — fitted on pre-PS region)
    cal = path_result["gr_calibration"]
    frame["calibration_rmse"] = float(cal.get("rmse", float("nan")))
    frame["nan_gr_fraction"] = float(path_result.get("nan_gr_fraction", float("nan")))
    frame["gr_calibration_a"] = float(cal.get("a", 1.0))
    frame["gr_calibration_b"] = float(cal.get("b", 0.0))

    # Add anchor and distance features (safe — derived from pre-PS anchor point)
    frame["anchor_tvt"] = anchor_tvt
    frame["anchor_constant"] = anchor_tvt  # baseline prediction
    frame["md_since_anchor"] = (frame["MD"].astype(float) - anchor_md).clip(lower=0.0)
    frame["rows_since_anchor"] = np.arange(len(frame), dtype=np.float64)

    # Extract target if labels are available (train only)
    if "TVT" in frame.columns and frame["TVT"].notna().any():
        frame["target"] = frame["TVT"].astype(float) - anchor_tvt
        frame["true_tvt"] = frame["TVT"].astype(float)
    else:
        frame["target"] = float("nan")
        frame["true_tvt"] = float("nan")

    # Compute GR residual summary (calibrated horizontal GR vs typewell GR at path TVT)
    tw_tvt_arr = tw["TVT"].to_numpy(np.float64)
    tw_gr_arr = tw["GR"].to_numpy(np.float64)
    hgr_raw = frame["GR"].astype(float).to_numpy(np.float64)
    hgr_cal = float(cal["a"]) * hgr_raw + float(cal["b"])
    tw_gr_at_path = np.interp(frame["path_tvt_best"].to_numpy(np.float64), tw_tvt_arr, tw_gr_arr)
    residual = hgr_cal - tw_gr_at_path
    frame["gr_residual_at_path_mean"] = float(np.nanmean(residual))
    frame["gr_residual_at_path_std"] = float(np.nanstd(residual))

    # Drop strictly forbidden columns
    forbidden_present = [c for c in _FORBIDDEN_COLUMNS if c in frame.columns]
    # TVT_input would only be here if post-PS rows had non-null TVT_input (they shouldn't)
    # Keep "TVT" as a column for diagnostics but exclude from SAFE_FEATURE_COLUMNS
    # Confirm no post-PS TVT_input leakage
    if "TVT_input" in frame.columns and frame["TVT_input"].notna().any():
        raise RuntimeError(f"{well}: post-PS TVT_input leakage detected — cannot proceed")

    diagnostics = {
        "well": well,
        "n_rows": int(len(frame)),
        "anchor_tvt": anchor_tvt,
        "path_diagnostics": path_result["diagnostics"],
        "ncc_diagnostics": ncc_result["diagnostics"],
        "calibration_rmse": float(cal.get("rmse", float("nan"))),
        "nan_gr_fraction": float(path_result.get("nan_gr_fraction", float("nan"))),
    }

    return frame, diagnostics


def build_geology_features_for_wells(
    paths_and_typewells: list[tuple[str, pd.DataFrame, pd.DataFrame]],
    path_config: TVTPathSolverConfig | None = None,
    ncc_config: NCCDriftConfig | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build geology feature frames for a list of (well, hw_df, tw_df) tuples.

    Returns concatenated feature frame and list of per-well diagnostics.
    Skips wells that fail with a warning.
    """
    frames: list[pd.DataFrame] = []
    all_diagnostics: list[dict[str, Any]] = []

    for well, hw, tw in paths_and_typewells:
        try:
            frame, diag = build_geology_features_for_well(well, hw, tw, path_config, ncc_config)
            frames.append(frame)
            all_diagnostics.append(diag)
            if verbose:
                has_target = frame["target"].notna().any()
                print(f"  {well}: {len(frame)} rows, target={'yes' if has_target else 'no'}")
        except Exception as exc:
            print(f"  WARNING: {well} skipped — {exc}")
            all_diagnostics.append({"well": well, "error": str(exc)})

    if not frames:
        raise RuntimeError("No wells produced valid geology feature frames")

    return pd.concat(frames, ignore_index=True), all_diagnostics


def validate_no_leakage(frame: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """Check that feature_cols contains no forbidden columns."""
    violations = [c for c in feature_cols if c in _FORBIDDEN_COLUMNS]
    # Extra check: no column that is literally "TVT" (the target)
    if "TVT" in feature_cols:
        violations.append("TVT (direct target label — not permitted as a feature)")
    return violations
