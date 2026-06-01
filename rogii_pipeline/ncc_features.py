"""Feature extraction from NCC drift-targeting outputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def extract_ncc_features(ncc_result: dict[str, Any], path_tvt_best: np.ndarray | None = None) -> pd.DataFrame:
    best = np.asarray(ncc_result["best_tvt"], dtype=np.float64)
    score_best = np.asarray(ncc_result["score_best"], dtype=np.float64)
    score_gap = np.asarray(ncc_result["score_gap"], dtype=np.float64)
    spread = np.asarray(ncc_result["candidate_spread"], dtype=np.float64)
    anchor = float(ncc_result["anchor_tvt"])
    n = len(best)
    slope = np.gradient(best) if n > 1 else np.zeros(n, dtype=np.float64)
    if path_tvt_best is None:
        ncc_vs_path = np.full(n, np.nan, dtype=np.float64)
    else:
        path_arr = np.asarray(path_tvt_best, dtype=np.float64)
        if len(path_arr) != n:
            raise ValueError(f"path_tvt_best length {len(path_arr)} does not match NCC feature length {n}.")
        ncc_vs_path = best - path_arr
    confidence = np.clip((score_best + 1.0) / 2.0, 0.0, 1.0) * np.clip(score_gap + 0.5, 0.0, 1.0)
    return pd.DataFrame(
        {
            "ncc_tvt_best": best,
            "ncc_rowwise_tvt_best": np.asarray(ncc_result["rowwise_best_tvt"], dtype=np.float64),
            "ncc_delta_from_anchor": best - anchor,
            "ncc_score_best": score_best,
            "ncc_score_gap": score_gap,
            "ncc_rowwise_score_best": np.asarray(ncc_result["rowwise_score_best"], dtype=np.float64),
            "ncc_rowwise_score_gap": np.asarray(ncc_result["rowwise_score_gap"], dtype=np.float64),
            "ncc_local_slope": slope,
            "ncc_candidate_spread": spread,
            "ncc_vs_path_tvt": ncc_vs_path,
            "ncc_confidence": confidence,
            "ncc_lag_best": np.asarray(ncc_result["lag_best"], dtype=np.float64),
            "ncc_rowwise_lag_best": np.asarray(ncc_result["rowwise_lag_best"], dtype=np.float64),
            "ncc_uncertainty": np.asarray(ncc_result["uncertainty"], dtype=np.float64),
        }
    )


def append_ncc_features(
    base_df: pd.DataFrame,
    ncc_result: dict[str, Any],
    *,
    path_col: str = "path_tvt_best",
) -> pd.DataFrame:
    path_tvt = base_df[path_col].to_numpy(np.float64) if path_col in base_df.columns else None
    features = extract_ncc_features(ncc_result, path_tvt_best=path_tvt)
    if len(base_df) != len(features):
        raise ValueError(f"Row mismatch: base_df has {len(base_df)} rows, NCC features have {len(features)} rows.")
    return pd.concat([base_df.reset_index(drop=True).copy(), features], axis=1)
