"""Lightweight GR-to-typewell TVT path solver for v2 experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TVTPathSolverConfig:
    grid_radius: float = 25.0
    grid_step: float = 0.5
    beam_k: int = 5
    max_abs_dtvt_dmd: float = 0.25
    transition_weight: float = 1.0
    slope_penalty: float = 0.05
    bound_penalty: float = 1_000.0
    derivative_weight: float = 0.05
    emission_scale: float = 50.0


class TVTPathSolver:
    """First-pass Viterbi path solver anchored at the last known TVT_input."""

    def __init__(self, config: TVTPathSolverConfig | None = None) -> None:
        self.config = config or TVTPathSolverConfig()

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
            raise ValueError("At least two pre-Prediction-Start TVT_input rows are required.")

        eval_start = int(np.flatnonzero(eval_mask.to_numpy())[0])
        known = hw.loc[known_mask].copy()
        eval_df = hw.loc[eval_mask].copy()
        last_known = known.iloc[-1]
        anchor_tvt = float(last_known["TVT_input"])
        anchor_md = float(last_known["MD"])

        states = self._candidate_grid(anchor_tvt)
        tw_tvt = tw["TVT"].to_numpy(np.float64)
        tw_gr = tw["GR"].to_numpy(np.float64)
        gr_calibration = self._fit_gr_calibration(known, tw_tvt, tw_gr)
        emission, emission_diag = self._emission_cost(eval_df, states, tw_tvt, tw_gr, gr_calibration)
        transition = self._transition_matrix(states, eval_df["MD"].to_numpy(np.float64), anchor_md)

        dp, backptr = self._run_viterbi(emission, transition, states, anchor_tvt)
        final_order = np.argsort(dp[-1])[: max(1, int(self.config.beam_k))]
        paths = np.stack([self._traceback(states, backptr, int(state_idx)) for state_idx in final_order], axis=0)
        path_scores = dp[-1, final_order].astype(np.float64)
        best_path = paths[0].astype(np.float64)
        best_states = np.array([int(np.argmin(np.abs(states - tvt))) for tvt in best_path], dtype=np.int32)
        emission_best = emission[np.arange(len(best_states)), best_states]
        transition_best = self._best_transition_costs(best_states, transition, states, anchor_tvt)

        return {
            "well": well_id,
            "best_path": best_path,
            "paths": paths,
            "path_scores": path_scores,
            "anchor_tvt": anchor_tvt,
            "anchor_md": anchor_md,
            "states": states,
            "eval_start_index": eval_start,
            "eval_indices": eval_df.index.to_numpy(np.int64),
            "gr_calibration": gr_calibration,
            "nan_gr_fraction": float(eval_df["GR"].isna().mean()),
            "emission_cost_best": emission_best.astype(np.float64),
            "transition_cost_best": transition_best.astype(np.float64),
            "emission_diagnostics": emission_diag,
            "diagnostics": {
                "n_eval_rows": int(len(eval_df)),
                "n_states": int(len(states)),
                "grid_min": float(states.min()),
                "grid_max": float(states.max()),
                "grid_step": float(self.config.grid_step),
                "path_score_best": float(path_scores[0]),
                "path_score_gap": float(path_scores[1] - path_scores[0]) if len(path_scores) > 1 else float("nan"),
                "nan_gr_fraction": float(eval_df["GR"].isna().mean()),
                "calibration_points": int(gr_calibration["n_points"]),
            },
        }

    @staticmethod
    def _validate_inputs(horizontal_df: pd.DataFrame, typewell_df: pd.DataFrame) -> None:
        missing_hw = sorted({"MD", "GR", "TVT_input"} - set(horizontal_df.columns))
        missing_tw = sorted({"TVT", "GR"} - set(typewell_df.columns))
        if missing_hw:
            raise KeyError(f"Horizontal well is missing required columns: {missing_hw}")
        if missing_tw:
            raise KeyError(f"Typewell is missing required columns: {missing_tw}")

    def _candidate_grid(self, anchor_tvt: float) -> np.ndarray:
        cfg = self.config
        n = int(round((2.0 * cfg.grid_radius) / cfg.grid_step)) + 1
        return np.linspace(anchor_tvt - cfg.grid_radius, anchor_tvt + cfg.grid_radius, n, dtype=np.float64)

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
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return {"a": float(a), "b": float(b), "n_points": int(mask.sum()), "rmse": rmse}

    def _emission_cost(
        self,
        eval_df: pd.DataFrame,
        states: np.ndarray,
        tw_tvt: np.ndarray,
        tw_gr: np.ndarray,
        calibration: dict[str, float | int],
    ) -> tuple[np.ndarray, dict[str, float]]:
        cfg = self.config
        hgr_raw = eval_df["GR"].astype(float).to_numpy(np.float64)
        hgr = float(calibration["a"]) * hgr_raw + float(calibration["b"])
        tw_at_states = np.interp(states, tw_tvt, tw_gr)
        cost = np.zeros((len(eval_df), len(states)), dtype=np.float64)
        finite = np.isfinite(hgr)
        if finite.any():
            diff = hgr[finite, None] - tw_at_states[None, :]
            cost[finite] = (diff * diff) / max(cfg.emission_scale, 1e-6)

        if cfg.derivative_weight > 0 and len(eval_df) > 2:
            hgrad = np.gradient(np.where(finite, hgr, np.nanmedian(hgr[finite]) if finite.any() else 0.0))
            tw_grad = np.gradient(tw_gr, tw_tvt)
            tw_grad_at_states = np.interp(states, tw_tvt, tw_grad)
            finite_grad = np.isfinite(hgrad) & finite
            if finite_grad.any():
                dd = hgrad[finite_grad, None] - tw_grad_at_states[None, :]
                cost[finite_grad] += cfg.derivative_weight * dd * dd

        return cost, {
            "finite_gr_fraction": float(finite.mean()) if len(finite) else 0.0,
            "neutral_emission_rows": int((~finite).sum()),
        }

    def _transition_matrix(self, states: np.ndarray, eval_md: np.ndarray, anchor_md: float) -> np.ndarray:
        cfg = self.config
        if len(eval_md) > 1:
            md_step = float(np.nanmedian(np.abs(np.diff(eval_md))))
        else:
            md_step = float(abs(eval_md[0] - anchor_md)) if len(eval_md) else 1.0
        md_step = max(md_step, 1e-6)
        delta = states[None, :] - states[:, None]
        abs_slope = np.abs(delta) / md_step
        transition = cfg.transition_weight * cfg.slope_penalty * abs_slope * abs_slope
        transition = np.where(
            abs_slope > cfg.max_abs_dtvt_dmd,
            transition + cfg.bound_penalty * (abs_slope - cfg.max_abs_dtvt_dmd + 1.0),
            transition,
        )
        return transition.astype(np.float64)

    @staticmethod
    def _run_viterbi(
        emission: np.ndarray,
        transition: np.ndarray,
        states: np.ndarray,
        anchor_tvt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_depth, n_states = emission.shape
        dp = np.empty((n_depth, n_states), dtype=np.float64)
        backptr = np.zeros((n_depth, n_states), dtype=np.int32)
        dp[0] = emission[0] + np.abs(states - anchor_tvt) * 10.0
        for i in range(1, n_depth):
            prev = dp[i - 1][:, None] + transition
            backptr[i] = np.argmin(prev, axis=0).astype(np.int32)
            dp[i] = emission[i] + prev[backptr[i], np.arange(n_states)]
        return dp, backptr

    @staticmethod
    def _traceback(states: np.ndarray, backptr: np.ndarray, final_state: int) -> np.ndarray:
        idx = np.empty(backptr.shape[0], dtype=np.int32)
        idx[-1] = int(final_state)
        for i in range(backptr.shape[0] - 1, 0, -1):
            idx[i - 1] = backptr[i, idx[i]]
        return states[idx]

    @staticmethod
    def _best_transition_costs(
        best_states: np.ndarray,
        transition: np.ndarray,
        states: np.ndarray,
        anchor_tvt: float,
    ) -> np.ndarray:
        costs = np.zeros(len(best_states), dtype=np.float64)
        costs[0] = abs(states[best_states[0]] - anchor_tvt) * 10.0
        for i in range(1, len(best_states)):
            costs[i] = transition[best_states[i - 1], best_states[i]]
        return costs
