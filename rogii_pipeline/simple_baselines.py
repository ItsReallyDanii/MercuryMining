"""Simple TVT sanity baselines for v2 diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimpleBaselineConfig:
    tail_rows: int = 250
    min_slope: float = -0.25
    max_slope: float = 0.25


def estimate_tail_slope(horizontal_df: pd.DataFrame, config: SimpleBaselineConfig | None = None) -> float:
    cfg = config or SimpleBaselineConfig()
    if not {"MD", "TVT_input"}.issubset(horizontal_df.columns):
        raise KeyError("estimate_tail_slope requires MD and TVT_input columns.")
    known = horizontal_df.loc[horizontal_df["TVT_input"].notna(), ["MD", "TVT_input"]].tail(int(cfg.tail_rows))
    md = known["MD"].astype(float).to_numpy(np.float64)
    tvt = known["TVT_input"].astype(float).to_numpy(np.float64)
    mask = np.isfinite(md) & np.isfinite(tvt)
    if mask.sum() < 3 or float(np.ptp(md[mask])) < 1e-9:
        return 0.0
    return float(np.polyfit(md[mask], tvt[mask], 1)[0])


def compute_simple_baselines(
    horizontal_df: pd.DataFrame,
    config: SimpleBaselineConfig | None = None,
) -> dict[str, Any]:
    """Compute post-PS anchor and tail-linear TVT predictions.

    These baselines use only pre-PS `TVT_input` plus `MD`, and never read true
    post-PS `TVT`.
    """

    cfg = config or SimpleBaselineConfig()
    missing = sorted({"MD", "TVT_input"} - set(horizontal_df.columns))
    if missing:
        raise KeyError(f"Horizontal well missing required columns: {missing}")

    hw = horizontal_df.reset_index(drop=True)
    known = hw[hw["TVT_input"].notna()]
    eval_df = hw[hw["TVT_input"].isna()]
    if known.empty:
        raise ValueError("No pre-Prediction-Start rows are available.")
    if eval_df.empty:
        raise ValueError("No post-Prediction-Start rows are available.")

    anchor_tvt = float(known["TVT_input"].iloc[-1])
    anchor_md = float(known["MD"].iloc[-1])
    md_since = eval_df["MD"].astype(float).to_numpy(np.float64) - anchor_md
    slope = estimate_tail_slope(hw, cfg)
    clipped_slope = float(np.clip(slope, cfg.min_slope, cfg.max_slope))

    anchor = np.full(len(eval_df), anchor_tvt, dtype=np.float64)
    tail_linear = anchor_tvt + slope * md_since
    clipped_tail_linear = anchor_tvt + clipped_slope * md_since
    return {
        "anchor_constant": anchor,
        "tail_linear": tail_linear.astype(np.float64),
        "clipped_tail_linear": clipped_tail_linear.astype(np.float64),
        "anchor_tvt": anchor_tvt,
        "anchor_md": anchor_md,
        "tail_slope": float(slope),
        "clipped_tail_slope": clipped_slope,
        "eval_indices": eval_df.index.to_numpy(np.int64),
    }
