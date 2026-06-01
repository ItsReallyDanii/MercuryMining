"""NCC drift-targeting baseline for v2 ROGII experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NCCDriftConfig:
    window_sizes: tuple[int, ...] = (17, 31, 51)
    lag_offsets: tuple[float, ...] = tuple(float(x) for x in range(-50, 51, 5))
    slope_adjustments: tuple[float, ...] = (-0.05, -0.03, -0.015, 0.0, 0.015, 0.03, 0.05)
    top_k: int = 5
    known_tail_rows: int = 250
    min_periods: int = 7
    smooth_gr_window: int = 5
    path_score_stat: str = "median"
    transition_penalty: float = 0.01


class NCCDriftTargeter:
    """Per-well normalized cross-correlation drift targeter.

    The targeter estimates GR calibration and initial TVT offset from the
    pre-Prediction-Start section only, then scores post-PS candidate TVT paths
    by local normalized correlation between horizontal GR and typewell GR.
    """

    def __init__(self, config: NCCDriftConfig | None = None) -> None:
        self.config = config or NCCDriftConfig()

    def solve(self, horizontal_df: pd.DataFrame, typewell_df: pd.DataFrame, well_id: str | None = None) -> dict[str, Any]:
        self._validate_inputs(horizontal_df, typewell_df)
        hw = horizontal_df.reset_index(drop=True).copy()
        tw = typewell_df[["TVT", "GR"]].dropna().sort_values("TVT").reset_index(drop=True)
        if len(tw) < 3:
            raise ValueError("Typewell must contain at least three finite TVT/GR rows.")

        known_mask = hw["TVT_input"].notna()
        eval_mask = hw["TVT_input"].isna()
        if not eval_mask.any():
            raise ValueError("No post-Prediction-Start rows found.")
        if known_mask.sum() < 2:
            raise ValueError("At least two known TVT_input rows are required.")

        known = hw.loc[known_mask].copy()
        eval_df = hw.loc[eval_mask].copy()
        last_known = known.iloc[-1]
        anchor_tvt = float(last_known["TVT_input"])
        anchor_md = float(last_known["MD"])

        tw_tvt = tw["TVT"].to_numpy(np.float64)
        tw_gr = tw["GR"].to_numpy(np.float64)
        calibration = self._fit_gr_calibration(known, tw_tvt, tw_gr)
        initial_offset, initial_score = self._estimate_known_offset(known, tw_tvt, tw_gr, calibration)
        base_slope = self._estimate_tail_slope(known)

        md_since = eval_df["MD"].astype(float).to_numpy(np.float64) - anchor_md
        hgr = self._smooth_gr(eval_df["GR"].astype(float).to_numpy(np.float64))
        hgr = float(calibration["a"]) * hgr + float(calibration["b"])

        candidate_tvts, candidate_offsets, candidate_slopes = self._candidate_paths(
            anchor_tvt=anchor_tvt,
            md_since=md_since,
            initial_offset=initial_offset,
            base_slope=base_slope,
            tw_tvt=tw_tvt,
        )
        candidate_ref_gr = np.vstack([np.interp(path, tw_tvt, tw_gr) for path in candidate_tvts])

        score_matrix = np.full(candidate_ref_gr.shape, -1.0, dtype=np.float64)
        best_window = np.zeros(candidate_ref_gr.shape, dtype=np.int16)
        for window in self.config.window_sizes:
            win = int(window)
            if win % 2 == 0:
                win += 1
            for i in range(candidate_ref_gr.shape[0]):
                scores = self._rolling_ncc(hgr, candidate_ref_gr[i], win, self.config.min_periods)
                better = scores > score_matrix[i]
                score_matrix[i, better] = scores[better]
                best_window[i, better] = win

        best_idx = np.argmax(score_matrix, axis=0)
        row_idx = np.arange(score_matrix.shape[1])
        rowwise_best_tvt = candidate_tvts[best_idx, row_idx]
        rowwise_best_score = score_matrix[best_idx, row_idx]

        order = np.argsort(score_matrix, axis=0)[::-1]
        top_count = min(max(1, int(self.config.top_k)), order.shape[0])
        top_idx = order[:top_count]
        top_scores = np.take_along_axis(score_matrix, top_idx, axis=0)
        top_tvts = np.take_along_axis(candidate_tvts, top_idx, axis=0)
        second = top_scores[1] if top_count > 1 else np.full_like(rowwise_best_score, np.nan)
        rowwise_score_gap = rowwise_best_score - second
        candidate_spread = np.nanstd(top_tvts, axis=0) if top_count > 1 else np.zeros_like(rowwise_best_score)

        path_scores = self._score_candidate_paths(score_matrix, candidate_tvts)
        path_order = np.argsort(path_scores)[::-1]
        path_best_idx = int(path_order[0])
        path_second_idx = int(path_order[1]) if len(path_order) > 1 else path_best_idx
        best_tvt = candidate_tvts[path_best_idx]
        best_score = score_matrix[path_best_idx]
        score_gap = best_score - score_matrix[path_second_idx]
        path_score_gap = float(path_scores[path_best_idx] - path_scores[path_second_idx]) if len(path_order) > 1 else float("nan")

        return {
            "well": well_id,
            "best_tvt": best_tvt.astype(np.float64),
            "rowwise_best_tvt": rowwise_best_tvt.astype(np.float64),
            "candidate_tvts": candidate_tvts.astype(np.float64),
            "candidate_scores": score_matrix.astype(np.float64),
            "candidate_path_scores": path_scores.astype(np.float64),
            "top_tvts": top_tvts.astype(np.float64),
            "top_scores": top_scores.astype(np.float64),
            "score_best": best_score.astype(np.float64),
            "score_gap": score_gap.astype(np.float64),
            "rowwise_score_best": rowwise_best_score.astype(np.float64),
            "rowwise_score_gap": rowwise_score_gap.astype(np.float64),
            "lag_best": np.full(len(best_tvt), candidate_offsets[path_best_idx], dtype=np.float64),
            "slope_best": np.full(len(best_tvt), candidate_slopes[path_best_idx], dtype=np.float64),
            "rowwise_lag_best": candidate_offsets[best_idx].astype(np.float64),
            "rowwise_slope_best": candidate_slopes[best_idx].astype(np.float64),
            "uncertainty": np.clip(1.0 - best_score, 0.0, 2.0).astype(np.float64),
            "candidate_spread": candidate_spread.astype(np.float64),
            "best_window": best_window[path_best_idx].astype(np.int16),
            "rowwise_best_window": best_window[best_idx, row_idx].astype(np.int16),
            "anchor_tvt": anchor_tvt,
            "anchor_md": anchor_md,
            "eval_indices": eval_df.index.to_numpy(np.int64),
            "gr_calibration": calibration,
            "diagnostics": {
                "well": well_id,
                "n_eval_rows": int(len(eval_df)),
                "n_candidates": int(candidate_tvts.shape[0]),
                "anchor_tvt": anchor_tvt,
                "base_slope": float(base_slope),
                "initial_offset": float(initial_offset),
                "initial_offset_score": float(initial_score),
                "path_best_candidate_index": int(path_best_idx),
                "path_score_best": float(path_scores[path_best_idx]),
                "path_score_gap": path_score_gap,
                "mean_best_score": float(np.nanmean(best_score)),
                "mean_rowwise_best_score": float(np.nanmean(rowwise_best_score)),
                "mean_score_gap": float(np.nanmean(score_gap)),
                "mean_candidate_spread": float(np.nanmean(candidate_spread)),
                "nan_gr_fraction": float(eval_df["GR"].isna().mean()),
                "calibration_points": int(calibration["n_points"]),
            },
        }

    def _score_candidate_paths(self, score_matrix: np.ndarray, candidate_tvts: np.ndarray) -> np.ndarray:
        if self.config.path_score_stat == "mean":
            score = np.nanmean(score_matrix, axis=1)
        else:
            score = np.nanmedian(score_matrix, axis=1)
        if candidate_tvts.shape[1] >= 3 and self.config.transition_penalty > 0:
            curvature = np.nanmean(np.abs(np.diff(candidate_tvts, n=2, axis=1)), axis=1)
            score = score - float(self.config.transition_penalty) * curvature
        return score.astype(np.float64)

    @staticmethod
    def _validate_inputs(horizontal_df: pd.DataFrame, typewell_df: pd.DataFrame) -> None:
        missing_hw = sorted({"MD", "GR", "TVT_input"} - set(horizontal_df.columns))
        missing_tw = sorted({"TVT", "GR"} - set(typewell_df.columns))
        if missing_hw:
            raise KeyError(f"Horizontal well is missing required columns: {missing_hw}")
        if missing_tw:
            raise KeyError(f"Typewell is missing required columns: {missing_tw}")

    @staticmethod
    def _fit_gr_calibration(known: pd.DataFrame, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> dict[str, float | int]:
        known_gr = known["GR"].astype(float).to_numpy(np.float64)
        known_tvt = known["TVT_input"].astype(float).to_numpy(np.float64)
        tw_at_known = np.interp(known_tvt, tw_tvt, tw_gr)
        mask = np.isfinite(known_gr) & np.isfinite(tw_at_known)
        if mask.sum() < 3 or float(np.nanstd(known_gr[mask])) < 1e-9:
            return {"a": 1.0, "b": 0.0, "n_points": int(mask.sum()), "rmse": float("nan")}
        x = known_gr[mask]
        y = tw_at_known[mask]
        A = np.column_stack([x, np.ones_like(x)])
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]
        pred = a * x + b
        return {
            "a": float(a),
            "b": float(b),
            "n_points": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        }

    def _estimate_known_offset(
        self,
        known: pd.DataFrame,
        tw_tvt: np.ndarray,
        tw_gr: np.ndarray,
        calibration: dict[str, float | int],
    ) -> tuple[float, float]:
        tail = known.tail(max(10, int(self.config.known_tail_rows))).copy()
        hgr = self._smooth_gr(tail["GR"].astype(float).to_numpy(np.float64))
        hgr = float(calibration["a"]) * hgr + float(calibration["b"])
        ktvt = tail["TVT_input"].astype(float).to_numpy(np.float64)
        best_offset = 0.0
        best_score = -1.0
        for offset in self.config.lag_offsets:
            ref = np.interp(ktvt + float(offset), tw_tvt, tw_gr)
            score = self._global_ncc(hgr, ref)
            if score > best_score:
                best_score = score
                best_offset = float(offset)
        return best_offset, best_score

    @staticmethod
    def _estimate_tail_slope(known: pd.DataFrame) -> float:
        tail = known.tail(min(len(known), 250))
        md = tail["MD"].astype(float).to_numpy(np.float64)
        tvt = tail["TVT_input"].astype(float).to_numpy(np.float64)
        mask = np.isfinite(md) & np.isfinite(tvt)
        if mask.sum() < 3 or float(np.ptp(md[mask])) < 1e-9:
            return 0.0
        slope = np.polyfit(md[mask], tvt[mask], 1)[0]
        return float(np.clip(slope, -0.5, 0.5))

    def _candidate_paths(
        self,
        *,
        anchor_tvt: float,
        md_since: np.ndarray,
        initial_offset: float,
        base_slope: float,
        tw_tvt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        paths: list[np.ndarray] = []
        offsets: list[float] = []
        slopes: list[float] = []
        for lag in self.config.lag_offsets:
            offset = initial_offset + float(lag)
            for slope_adj in self.config.slope_adjustments:
                slope = base_slope + float(slope_adj)
                path = anchor_tvt + offset + slope * md_since
                path = np.clip(path, float(tw_tvt.min()), float(tw_tvt.max()))
                paths.append(path)
                offsets.append(offset)
                slopes.append(slope)
        return np.vstack(paths), np.asarray(offsets, dtype=np.float64), np.asarray(slopes, dtype=np.float64)

    def _smooth_gr(self, values: np.ndarray) -> np.ndarray:
        series = pd.Series(values, dtype="float64").interpolate(limit_direction="both")
        fallback = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        series = series.fillna(fallback)
        win = max(1, int(self.config.smooth_gr_window))
        if win > 1:
            series = series.rolling(win, center=True, min_periods=1).mean()
        return series.to_numpy(np.float64)

    @staticmethod
    def _global_ncc(x: np.ndarray, y: np.ndarray) -> float:
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            return 0.0
        x0 = x[mask] - float(np.mean(x[mask]))
        y0 = y[mask] - float(np.mean(y[mask]))
        denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)))
        if denom < 1e-12:
            return 0.0
        return float(np.clip(np.sum(x0 * y0) / denom, -1.0, 1.0))

    @staticmethod
    def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
        kernel = np.ones(int(window), dtype=np.float64)
        return np.convolve(values, kernel, mode="same")

    @classmethod
    def _rolling_ncc(cls, x: np.ndarray, y: np.ndarray, window: int, min_periods: int) -> np.ndarray:
        valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
        x0 = np.where(np.isfinite(x), x, 0.0)
        y0 = np.where(np.isfinite(y), y, 0.0)
        count = cls._rolling_sum(valid, window)
        sx = cls._rolling_sum(x0 * valid, window)
        sy = cls._rolling_sum(y0 * valid, window)
        sxx = cls._rolling_sum(x0 * x0 * valid, window)
        syy = cls._rolling_sum(y0 * y0 * valid, window)
        sxy = cls._rolling_sum(x0 * y0 * valid, window)
        safe_count = np.maximum(count, 1.0)
        cov = sxy - sx * sy / safe_count
        vx = sxx - sx * sx / safe_count
        vy = syy - sy * sy / safe_count
        denom = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
        out = np.zeros_like(x0, dtype=np.float64)
        ok = (count >= int(min_periods)) & (denom > 1e-12)
        out[ok] = np.clip(cov[ok] / denom[ok], -1.0, 1.0)
        return out
