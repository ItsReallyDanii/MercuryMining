"""Feature extraction from v2 path-solver outputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def extract_path_features(path_result: dict[str, Any]) -> pd.DataFrame:
    """Convert a TVTPathSolver result into row-aligned model features."""

    best = np.asarray(path_result["best_path"], dtype=np.float64)
    paths = np.asarray(path_result["paths"], dtype=np.float64)
    scores = np.asarray(path_result["path_scores"], dtype=np.float64)
    anchor = float(path_result["anchor_tvt"])
    n = len(best)
    if paths.ndim != 2 or paths.shape[1] != n:
        raise ValueError("path_result['paths'] must be shaped (K, N).")

    spread = np.nanstd(paths, axis=0) if paths.shape[0] > 1 else np.zeros(n, dtype=np.float64)
    slope = np.gradient(best) if n > 1 else np.zeros(n, dtype=np.float64)
    curvature = np.gradient(slope) if n > 2 else np.zeros(n, dtype=np.float64)
    emission_best = np.asarray(path_result.get("emission_cost_best", np.zeros(n)), dtype=np.float64)
    transition_best = np.asarray(path_result.get("transition_cost_best", np.zeros(n)), dtype=np.float64)

    frame: dict[str, np.ndarray | float] = {
        "path_tvt_best": best,
        "path_score_best": np.full(n, float(scores[0]) if len(scores) else np.nan, dtype=np.float64),
        "path_score_gap": np.full(
            n,
            float(scores[1] - scores[0]) if len(scores) > 1 else np.nan,
            dtype=np.float64,
        ),
        "path_spread": spread,
        "emission_cost_best": emission_best,
        "transition_cost_best": transition_best,
        "path_local_slope": slope,
        "path_local_curvature": curvature,
        "gr_match_score": -emission_best,
        "delta_from_anchor": best - anchor,
        "candidate_disagreement": spread,
    }
    for k in range(5):
        if k < paths.shape[0]:
            frame[f"path_tvt_k{k + 1}"] = paths[k]
        else:
            frame[f"path_tvt_k{k + 1}"] = np.full(n, np.nan, dtype=np.float64)
    return pd.DataFrame(frame)


def append_path_features(base_df: pd.DataFrame, path_result: dict[str, Any]) -> pd.DataFrame:
    """Append path features to an eval-row DataFrame."""

    features = extract_path_features(path_result)
    if len(base_df) != len(features):
        raise ValueError(f"Row mismatch: base_df has {len(base_df)} rows, path features have {len(features)} rows.")
    out = base_df.reset_index(drop=True).copy()
    return pd.concat([out, features], axis=1)
