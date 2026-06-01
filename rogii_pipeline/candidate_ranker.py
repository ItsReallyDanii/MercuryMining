"""Candidate-level ranking diagnostics for v2 TVT path selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .ncc_drift import NCCDriftConfig, NCCDriftTargeter
from .path_solver import TVTPathSolver, TVTPathSolverConfig
from .path_validation import rmse
from .simple_baselines import compute_simple_baselines


CANDIDATE_FEATURE_COLUMNS: tuple[str, ...] = (
    "candidate_source_is_ncc",
    "source_is_ncc",
    "source_is_path_solver",
    "candidate_index",
    "candidate_score_raw",
    "candidate_score_raw_rank_within_well",
    "candidate_score_raw_z_within_well",
    "candidate_score_gap",
    "mean_ncc_score",
    "median_ncc_score",
    "gr_residual_mean",
    "gr_residual_mean_rank_within_well",
    "gr_residual_std",
    "path_slope_mean",
    "path_slope_std",
    "path_curvature_mean",
    "path_curvature_max",
    "max_abs_dtvt_dmd",
    "max_abs_dtvt_dmd_rank_within_well",
    "anchor_delta_start",
    "anchor_delta_end",
    "anchor_delta_end_abs",
    "anchor_delta_end_rank_within_well",
    "total_tvt_change",
    "total_tvt_change_rank_within_well",
    "candidate_spread_mean",
    "candidate_spread_rank_within_well",
    "calibration_rmse",
    "nan_gr_fraction",
)


@dataclass(frozen=True)
class CandidateBuildConfig:
    path_config: TVTPathSolverConfig = TVTPathSolverConfig(grid_radius=75.0, grid_step=1.0, beam_k=5)
    ncc_config: NCCDriftConfig = NCCDriftConfig()


def build_candidate_dataset_for_well(
    well: str,
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    config: CandidateBuildConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Build candidate-path features and training labels for one train well."""

    cfg = config or CandidateBuildConfig()
    hw = horizontal_df.reset_index(drop=True)
    tw = typewell_df[["TVT", "GR"]].dropna().sort_values("TVT").reset_index(drop=True)
    eval_df = hw.loc[hw["TVT_input"].isna()].reset_index().rename(columns={"index": "source_row"})
    if eval_df.empty:
        raise ValueError(f"{well}: no post-Prediction-Start rows.")
    if "TVT" not in eval_df.columns:
        raise ValueError(f"{well}: candidate ranking labels require train TVT.")

    path_result = TVTPathSolver(cfg.path_config).solve(hw, tw, well_id=well)
    ncc_result = NCCDriftTargeter(cfg.ncc_config).solve(hw, tw, well_id=well)
    simple = compute_simple_baselines(hw)

    md = eval_df["MD"].astype(float).to_numpy(np.float64)
    truth = eval_df["TVT"].astype(float).to_numpy(np.float64)
    tw_tvt = tw["TVT"].to_numpy(np.float64)
    tw_gr = tw["GR"].to_numpy(np.float64)
    hgr = _calibrated_eval_gr(eval_df, ncc_result["gr_calibration"])

    rows: list[dict[str, Any]] = []
    path_map: dict[str, np.ndarray] = {}
    _add_path_solver_candidates(rows, path_map, well, path_result, md, truth, hgr, tw_tvt, tw_gr)
    _add_ncc_candidates(rows, path_map, well, ncc_result, md, truth, hgr, tw_tvt, tw_gr)

    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"{well}: no candidates were generated.")
    table = add_within_well_ranking_features(table)
    best_idx = table["candidate_rmse_to_true"].astype(float).idxmin()
    table["is_oracle_best"] = 0
    table.loc[best_idx, "is_oracle_best"] = 1

    row_frame = eval_df[["source_row", "MD", "TVT", "GR"]].copy()
    row_frame.insert(0, "well", well)
    row_frame.insert(1, "id", [f"{well}_{int(i)}" for i in row_frame["source_row"]])
    row_frame["anchor_constant"] = simple["anchor_constant"]
    row_frame["tail_linear"] = simple["tail_linear"]
    row_frame["clipped_tail_linear"] = simple["clipped_tail_linear"]

    diagnostics = {
        "well": well,
        "rows": int(len(row_frame)),
        "anchor_constant_rmse": rmse(truth, simple["anchor_constant"]),
        "tail_linear_rmse": rmse(truth, simple["tail_linear"]),
        "clipped_tail_linear_rmse": rmse(truth, simple["clipped_tail_linear"]),
        "oracle_candidate_rmse": float(table.loc[best_idx, "candidate_rmse_to_true"]),
        "path_solver_candidate_count": int((table["candidate_source"] == "path_solver").sum()),
        "ncc_candidate_count": int((table["candidate_source"] == "ncc").sum()),
        "path_solver_best_candidate_rmse": float(
            table.loc[table["candidate_source"] == "path_solver", "candidate_rmse_to_true"].min()
        ),
        "ncc_best_candidate_rmse": float(table.loc[table["candidate_source"] == "ncc", "candidate_rmse_to_true"].min()),
        "current_raw_selector_candidate_id": f"{well}::path_solver::0",
    }
    return table, row_frame, path_map, diagnostics


def _add_path_solver_candidates(
    rows: list[dict[str, Any]],
    path_map: dict[str, np.ndarray],
    well: str,
    path_result: dict[str, Any],
    md: np.ndarray,
    truth: np.ndarray,
    hgr: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
) -> None:
    paths = np.asarray(path_result["paths"], dtype=np.float64)
    raw_scores = -np.asarray(path_result["path_scores"], dtype=np.float64)
    best_raw = float(np.nanmax(raw_scores)) if len(raw_scores) else 0.0
    spread = np.nanstd(paths, axis=0) if paths.shape[0] > 1 else np.zeros(paths.shape[1], dtype=np.float64)
    calibration_rmse = float(path_result["gr_calibration"].get("rmse", np.nan))
    nan_gr_fraction = float(path_result.get("nan_gr_fraction", np.nan))
    for idx, candidate_path in enumerate(paths):
        candidate_id = f"{well}::path_solver::{idx}"
        path_map[candidate_id] = candidate_path.astype(np.float64)
        rows.append(
            _candidate_row(
                candidate_id=candidate_id,
                well=well,
                candidate_source="path_solver",
                candidate_index=idx,
                candidate_path=candidate_path,
                candidate_score_raw=float(raw_scores[idx]),
                candidate_score_gap=float(best_raw - raw_scores[idx]),
                anchor_tvt=float(path_result["anchor_tvt"]),
                md=md,
                truth=truth,
                hgr=hgr,
                tw_tvt=tw_tvt,
                tw_gr=tw_gr,
                candidate_spread_mean=float(np.nanmean(spread)),
                calibration_rmse=calibration_rmse,
                nan_gr_fraction=nan_gr_fraction,
            )
        )


def _add_ncc_candidates(
    rows: list[dict[str, Any]],
    path_map: dict[str, np.ndarray],
    well: str,
    ncc_result: dict[str, Any],
    md: np.ndarray,
    truth: np.ndarray,
    hgr: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
) -> None:
    paths = np.asarray(ncc_result["candidate_tvts"], dtype=np.float64)
    candidate_scores = np.asarray(ncc_result["candidate_scores"], dtype=np.float64)
    path_scores = np.asarray(ncc_result["candidate_path_scores"], dtype=np.float64)
    best_raw = float(np.nanmax(path_scores)) if len(path_scores) else 0.0
    spread = np.nanstd(paths, axis=0) if paths.shape[0] > 1 else np.zeros(paths.shape[1], dtype=np.float64)
    calibration_rmse = float(ncc_result["gr_calibration"].get("rmse", np.nan))
    nan_gr_fraction = float(ncc_result["diagnostics"].get("nan_gr_fraction", np.nan))
    for idx, candidate_path in enumerate(paths):
        candidate_id = f"{well}::ncc::{idx}"
        path_map[candidate_id] = candidate_path.astype(np.float64)
        base = _candidate_row(
            candidate_id=candidate_id,
            well=well,
            candidate_source="ncc",
            candidate_index=idx,
            candidate_path=candidate_path,
            candidate_score_raw=float(path_scores[idx]),
            candidate_score_gap=float(best_raw - path_scores[idx]),
            anchor_tvt=float(ncc_result["anchor_tvt"]),
            md=md,
            truth=truth,
            hgr=hgr,
            tw_tvt=tw_tvt,
            tw_gr=tw_gr,
            candidate_spread_mean=float(np.nanmean(spread)),
            calibration_rmse=calibration_rmse,
            nan_gr_fraction=nan_gr_fraction,
        )
        base["mean_ncc_score"] = float(np.nanmean(candidate_scores[idx]))
        base["median_ncc_score"] = float(np.nanmedian(candidate_scores[idx]))
        rows.append(base)


def _candidate_row(
    *,
    candidate_id: str,
    well: str,
    candidate_source: str,
    candidate_index: int,
    candidate_path: np.ndarray,
    candidate_score_raw: float,
    candidate_score_gap: float,
    anchor_tvt: float,
    md: np.ndarray,
    truth: np.ndarray,
    hgr: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    candidate_spread_mean: float,
    calibration_rmse: float,
    nan_gr_fraction: float,
) -> dict[str, Any]:
    ref_gr = np.interp(candidate_path, tw_tvt, tw_gr)
    residual = hgr - ref_gr
    ncc_scores = _rolling_ncc(hgr, ref_gr, window=31, min_periods=7)
    slopes = _safe_slope(candidate_path, md)
    curvature = np.diff(slopes) if len(slopes) > 1 else np.zeros(1, dtype=np.float64)
    return {
        "candidate_id": candidate_id,
        "well": well,
        "candidate_source": candidate_source,
        "candidate_source_is_ncc": 1 if candidate_source == "ncc" else 0,
        "source_is_ncc": 1 if candidate_source == "ncc" else 0,
        "source_is_path_solver": 1 if candidate_source == "path_solver" else 0,
        "candidate_index": int(candidate_index),
        "candidate_score_raw": candidate_score_raw,
        "candidate_score_gap": candidate_score_gap,
        "mean_ncc_score": float(np.nanmean(ncc_scores)),
        "median_ncc_score": float(np.nanmedian(ncc_scores)),
        "gr_residual_mean": float(np.nanmean(residual)),
        "gr_residual_std": float(np.nanstd(residual)),
        "path_slope_mean": float(np.nanmean(slopes)) if len(slopes) else 0.0,
        "path_slope_std": float(np.nanstd(slopes)) if len(slopes) else 0.0,
        "path_curvature_mean": float(np.nanmean(np.abs(curvature))) if len(curvature) else 0.0,
        "path_curvature_max": float(np.nanmax(np.abs(curvature))) if len(curvature) else 0.0,
        "max_abs_dtvt_dmd": float(np.nanmax(np.abs(slopes))) if len(slopes) else 0.0,
        "anchor_delta_start": float(candidate_path[0] - anchor_tvt),
        "anchor_delta_end": float(candidate_path[-1] - anchor_tvt),
        "total_tvt_change": float(candidate_path[-1] - candidate_path[0]),
        "candidate_spread_mean": candidate_spread_mean,
        "calibration_rmse": calibration_rmse,
        "nan_gr_fraction": nan_gr_fraction,
        "candidate_rmse_to_true": rmse(truth, candidate_path),
        "candidate_mae_to_true": float(np.nanmean(np.abs(truth - candidate_path))),
    }


def add_within_well_ranking_features(table: pd.DataFrame) -> pd.DataFrame:
    """Add candidate features normalized only against candidates from the same well."""

    out = table.copy()
    out["source_is_ncc"] = (out["candidate_source"].astype(str) == "ncc").astype(int)
    out["source_is_path_solver"] = (out["candidate_source"].astype(str) == "path_solver").astype(int)
    out["anchor_delta_end_abs"] = out["anchor_delta_end"].astype(float).abs()
    out["_gr_residual_mean_abs"] = out["gr_residual_mean"].astype(float).abs()
    out["_total_tvt_change_abs"] = out["total_tvt_change"].astype(float).abs()

    for _, idx in out.groupby("well", sort=False).groups.items():
        group = out.loc[idx]
        out.loc[idx, "candidate_score_raw_rank_within_well"] = _rank01(group["candidate_score_raw"], ascending=False)
        out.loc[idx, "candidate_score_raw_z_within_well"] = _zscore(group["candidate_score_raw"])
        out.loc[idx, "gr_residual_mean_rank_within_well"] = _rank01(group["_gr_residual_mean_abs"], ascending=True)
        out.loc[idx, "total_tvt_change_rank_within_well"] = _rank01(group["_total_tvt_change_abs"], ascending=True)
        out.loc[idx, "anchor_delta_end_rank_within_well"] = _rank01(group["anchor_delta_end_abs"], ascending=True)
        out.loc[idx, "max_abs_dtvt_dmd_rank_within_well"] = _rank01(group["max_abs_dtvt_dmd"], ascending=True)
        out.loc[idx, "candidate_spread_rank_within_well"] = _rank01(group["candidate_spread_mean"], ascending=True)
    return out.drop(columns=["_gr_residual_mean_abs", "_total_tvt_change_abs"], errors="ignore")


def _rank01(values: pd.Series, *, ascending: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if len(numeric) <= 1:
        return pd.Series(np.zeros(len(numeric), dtype=np.float64), index=values.index)
    filled = numeric.fillna(numeric.median() if numeric.notna().any() else 0.0)
    return (filled.rank(method="average", ascending=ascending) - 1.0) / max(1.0, float(len(filled) - 1))


def _zscore(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    mean = float(numeric.mean()) if numeric.notna().any() else 0.0
    std = float(numeric.std(ddof=0)) if numeric.notna().sum() > 1 else 1.0
    if not np.isfinite(std) or std < 1e-9:
        std = 1.0
    return (numeric.fillna(mean) - mean) / std


def _calibrated_eval_gr(eval_df: pd.DataFrame, calibration: dict[str, float | int]) -> np.ndarray:
    raw = eval_df["GR"].astype(float).to_numpy(np.float64)
    series = pd.Series(raw, dtype="float64").interpolate(limit_direction="both")
    fallback = float(np.nanmedian(raw)) if np.isfinite(raw).any() else 0.0
    raw_filled = series.fillna(fallback).rolling(5, center=True, min_periods=1).mean().to_numpy(np.float64)
    return float(calibration["a"]) * raw_filled + float(calibration["b"])


def _safe_slope(path: np.ndarray, md: np.ndarray) -> np.ndarray:
    if len(path) < 2:
        return np.zeros(0, dtype=np.float64)
    dmd = np.diff(md)
    dtvt = np.diff(path)
    mask = np.abs(dmd) > 1e-9
    if not mask.any():
        return np.zeros(0, dtype=np.float64)
    return dtvt[mask] / dmd[mask]


def _rolling_ncc(x: np.ndarray, y: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
    x0 = np.where(np.isfinite(x), x, 0.0)
    y0 = np.where(np.isfinite(y), y, 0.0)
    kernel = np.ones(int(window), dtype=np.float64)
    count = np.convolve(valid, kernel, mode="same")
    sx = np.convolve(x0 * valid, kernel, mode="same")
    sy = np.convolve(y0 * valid, kernel, mode="same")
    sxx = np.convolve(x0 * x0 * valid, kernel, mode="same")
    syy = np.convolve(y0 * y0 * valid, kernel, mode="same")
    sxy = np.convolve(x0 * y0 * valid, kernel, mode="same")
    safe_count = np.maximum(count, 1.0)
    cov = sxy - sx * sy / safe_count
    vx = sxx - sx * sx / safe_count
    vy = syy - sy * sy / safe_count
    denom = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
    out = np.zeros_like(x0, dtype=np.float64)
    ok = (count >= int(min_periods)) & (denom > 1e-12)
    out[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
    return out
