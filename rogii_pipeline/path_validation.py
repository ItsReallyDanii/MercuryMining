"""Validation helpers for v2 path and ablation experiments."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def check_physical_plausibility(
    path_tvt: Iterable[float],
    md: Iterable[float] | None = None,
    *,
    max_abs_dtvt_step: float = 10.0,
    max_abs_dtvt_dmd: float = 0.5,
) -> dict[str, Any]:
    tvt = np.asarray(list(path_tvt), dtype=np.float64)
    finite = np.isfinite(tvt)
    if not finite.all():
        return {"ok": False, "reason": "non_finite_tvt", "finite_fraction": float(finite.mean())}
    if len(tvt) < 2:
        return {"ok": True, "max_abs_step": 0.0, "max_abs_slope": 0.0}
    steps = np.diff(tvt)
    max_step = float(np.max(np.abs(steps)))
    max_slope = 0.0
    if md is not None:
        md_arr = np.asarray(list(md), dtype=np.float64)
        if len(md_arr) == len(tvt) and len(md_arr) > 1:
            dmd = np.diff(md_arr)
            valid = np.abs(dmd) > 1e-9
            if valid.any():
                max_slope = float(np.max(np.abs(steps[valid] / dmd[valid])))
    ok = max_step <= max_abs_dtvt_step and (max_slope == 0.0 or max_slope <= max_abs_dtvt_dmd)
    return {"ok": bool(ok), "max_abs_step": max_step, "max_abs_slope": max_slope}


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    yt = np.asarray(list(y_true), dtype=np.float64)
    yp = np.asarray(list(y_pred), dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def compute_per_well_rmse(df: pd.DataFrame, truth_col: str, pred_col: str, well_col: str = "well") -> pd.DataFrame:
    rows = []
    for well, group in df.groupby(well_col, sort=False):
        rows.append(
            {
                well_col: well,
                "rows": int(len(group)),
                "rmse": rmse(group[truth_col], group[pred_col]),
                "mae": float(np.nanmean(np.abs(group[truth_col].to_numpy(float) - group[pred_col].to_numpy(float)))),
            }
        )
    return pd.DataFrame(rows).sort_values("rmse", ascending=False).reset_index(drop=True)


def make_groupkfold_by_well(
    df: pd.DataFrame,
    n_splits: int = 5,
    well_col: str = "well",
) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        from sklearn.model_selection import GroupKFold
    except Exception as exc:  # pragma: no cover - dependency error path
        raise ImportError("scikit-learn is required for GroupKFold validation.") from exc

    groups = df[well_col].astype(str).to_numpy()
    n_groups = int(pd.Series(groups).nunique())
    if n_groups < 2:
        raise ValueError("At least two wells are required for GroupKFold.")
    n_splits = min(int(n_splits), n_groups)
    splitter = GroupKFold(n_splits=n_splits)
    return [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in splitter.split(df, groups=groups)]


def worst_well_diagnostics(
    per_well: pd.DataFrame,
    *,
    n: int = 20,
    well_col: str = "well",
) -> pd.DataFrame:
    cols = [c for c in [well_col, "rows", "rmse", "mae"] if c in per_well.columns]
    return per_well.sort_values("rmse", ascending=False).head(n)[cols].reset_index(drop=True)


def plot_well_path(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    md_col: str = "MD",
    truth_col: str = "TVT",
    pred_col: str = "path_tvt_best",
) -> None:
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ax = df.plot(x=md_col, y=[truth_col, pred_col])
    ax.set_ylabel("TVT")
    ax.figure.tight_layout()
    ax.figure.savefig(output_path)
    plt.close(ax.figure)
