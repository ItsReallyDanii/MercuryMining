"""Anchored DTW/windowed-SAD typewell inversion diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnchoredDTWConfig:
    half_window: int = 25
    band_ft: float = 300.0
    score_method: str = "sad"


def solve_anchored_dtw_for_well(
    well: str,
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    config: AnchoredDTWConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict post-PS TVT by matching horizontal GR windows to typewell GR.

    This uses only test-computable inputs at inference time:
    `MD`, `Z`, `GR`, `TVT_input`, and typewell `TVT,GR`. True `TVT` is copied
    only when present so the caller can score train wells.
    """

    cfg = config or AnchoredDTWConfig()
    required_hw = {"MD", "Z", "GR", "TVT_input"}
    required_tw = {"TVT", "GR"}
    missing_hw = sorted(required_hw - set(horizontal_df.columns))
    missing_tw = sorted(required_tw - set(typewell_df.columns))
    if missing_hw:
        raise KeyError(f"{well}: horizontal well missing required columns: {missing_hw}")
    if missing_tw:
        raise KeyError(f"{well}: typewell missing required columns: {missing_tw}")

    hw = horizontal_df.reset_index(drop=True).copy()
    post_mask = hw["TVT_input"].isna().to_numpy()
    post_indices = np.flatnonzero(post_mask)
    if len(post_indices) == 0:
        raise ValueError(f"{well}: no post-Prediction-Start rows.")

    tvt_input = hw["TVT_input"].astype(float)
    anchor_series = tvt_input.ffill()
    if anchor_series.loc[post_indices].isna().any():
        raise ValueError(f"{well}: post-PS rows exist before any known TVT_input anchor.")
    anchor_all = anchor_series.to_numpy(np.float64)

    known_mask = hw["TVT_input"].notna().to_numpy()
    z_anchor_all = _last_observed_values(hw["Z"].astype(float).to_numpy(np.float64), known_mask)
    gr_all = _safe_gr_series(hw["GR"].astype(float).to_numpy(np.float64))

    tw = typewell_df[["TVT", "GR"]].copy()
    tw = tw.replace([np.inf, -np.inf], np.nan).dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)
    if len(tw) < 2 * int(cfg.half_window) + 3:
        raise ValueError(f"{well}: typewell has too few valid GR rows for half_window={cfg.half_window}.")
    tw_tvt = tw["TVT"].astype(float).to_numpy(np.float64)
    tw_gr = _safe_gr_series(tw["GR"].astype(float).to_numpy(np.float64))

    preds = np.empty(len(post_indices), dtype=np.float64)
    scores = np.empty(len(post_indices), dtype=np.float64)
    fallback = np.zeros(len(post_indices), dtype=bool)
    matched_center_idx = np.full(len(post_indices), -1, dtype=np.int64)
    h_windows = _row_windows(gr_all, int(cfg.half_window))
    tw_windows, tw_center_tvt, tw_center_idx = _typewell_windows(tw_tvt, tw_gr, int(cfg.half_window))

    for out_i, row_i in enumerate(post_indices):
        anchor = float(anchor_all[row_i])
        in_band = (tw_center_tvt >= anchor - float(cfg.band_ft)) & (tw_center_tvt <= anchor + float(cfg.band_ft))
        if not in_band.any():
            preds[out_i] = anchor
            scores[out_i] = np.nan
            fallback[out_i] = True
            continue
        candidate_windows = tw_windows[in_band]
        score_arr = _window_scores(h_windows[row_i], candidate_windows, method=cfg.score_method)
        if len(score_arr) == 0 or not np.isfinite(score_arr).any():
            preds[out_i] = anchor
            scores[out_i] = np.nan
            fallback[out_i] = True
            continue
        local_best = int(np.nanargmin(score_arr))
        candidate_center_tvt = tw_center_tvt[in_band]
        candidate_center_idx = tw_center_idx[in_band]
        preds[out_i] = float(candidate_center_tvt[local_best])
        scores[out_i] = float(score_arr[local_best])
        matched_center_idx[out_i] = int(candidate_center_idx[local_best])

    post = hw.iloc[post_indices].copy().reset_index().rename(columns={"index": "source_row"})
    out = pd.DataFrame(
        {
            "well": well,
            "id": [f"{well}_{int(i)}" for i in post["source_row"]],
            "source_row": post["source_row"].astype(int).to_numpy(),
            "MD": post["MD"].astype(float).to_numpy(np.float64),
            "GR": post["GR"].astype(float).to_numpy(np.float64),
            "Z": post["Z"].astype(float).to_numpy(np.float64),
            "anchor_constant": anchor_all[post_indices],
            "z_physics": anchor_all[post_indices] + (z_anchor_all[post_indices] - post["Z"].astype(float).to_numpy(np.float64)),
            "anchored_dtw_sad": preds,
            "anchored_dtw_score": scores,
            "anchored_dtw_used_fallback": fallback,
            "anchored_dtw_typewell_center_idx": matched_center_idx,
        }
    )
    if "TVT" in hw.columns:
        out["TVT"] = post["TVT"].astype(float).to_numpy(np.float64)

    diagnostics = {
        "well": well,
        "rows": int(len(out)),
        "anchor_tvt": float(anchor_all[post_indices[0]]),
        "half_window": int(cfg.half_window),
        "band_ft": float(cfg.band_ft),
        "fallback_fraction": float(np.mean(fallback)) if len(fallback) else 0.0,
        "mean_score": float(np.nanmean(scores)) if np.isfinite(scores).any() else float("nan"),
        "typewell_rows": int(len(tw)),
    }
    return out, diagnostics


def _safe_gr_series(values: np.ndarray) -> np.ndarray:
    series = pd.Series(values, dtype="float64").replace([np.inf, -np.inf], np.nan)
    filled = series.interpolate(limit_direction="both")
    fallback = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
    return filled.fillna(fallback).to_numpy(np.float64)


def _last_observed_values(values: np.ndarray, observed_mask: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    last = np.nan
    for i, val in enumerate(values):
        if bool(observed_mask[i]) and np.isfinite(val):
            last = float(val)
        out[i] = last if np.isfinite(last) else float(val) if np.isfinite(val) else 0.0
    return out


def _row_windows(values: np.ndarray, half_window: int) -> np.ndarray:
    padded = np.pad(values.astype(np.float64), int(half_window), mode="edge")
    width = 2 * int(half_window) + 1
    return np.lib.stride_tricks.sliding_window_view(padded, width)


def _typewell_windows(tvt: np.ndarray, gr: np.ndarray, half_window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = 2 * int(half_window) + 1
    windows = np.lib.stride_tricks.sliding_window_view(gr.astype(np.float64), width)
    centers = np.arange(int(half_window), len(gr) - int(half_window), dtype=np.int64)
    return windows, tvt[centers], centers


def _window_scores(horizontal_window: np.ndarray, typewell_windows: np.ndarray, *, method: str) -> np.ndarray:
    if method == "sad":
        return np.abs(typewell_windows - horizontal_window[None, :]).sum(axis=1)
    if method == "normalized_sad":
        hw = _robust_normalize(horizontal_window)
        tw = np.apply_along_axis(_robust_normalize, 1, typewell_windows)
        return np.abs(tw - hw[None, :]).sum(axis=1)
    raise ValueError(f"Unsupported anchored DTW score method: {method}")


def _robust_normalize(values: np.ndarray) -> np.ndarray:
    vals = values.astype(np.float64)
    med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
    mad = float(np.nanmedian(np.abs(vals - med))) if np.isfinite(vals).any() else 1.0
    if not np.isfinite(mad) or mad < 1e-6:
        mad = 1.0
    return (vals - med) / mad
