"""LightGBM training, CV metrics, postprocess tuning, and feature selection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold

from .validation import validate_feature_list, validate_group_splits


@dataclass(frozen=True)
class LGBMFamilyConfig:
    name: str
    learning_rate: float
    seed: int
    params: dict[str, Any]


@dataclass(frozen=True)
class PostprocessGrid:
    alpha: tuple[float, ...] = (0.95, 0.99, 1.0, 1.01)
    tau: tuple[float, ...] = (0.0, 100.0, 200.0, 300.0)
    w_pf: tuple[float, ...] = (0.0, 0.25, 0.5)
    smoothing_windows: tuple[int, ...] = (0, 11, 17, 21)
    smoothing_polyorders: tuple[int, ...] = (2, 3)


def read_feature_list(path: Path | None) -> list[str] | None:
    if path is None or not path.exists():
        return None
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def drop_feature_families(
    feature_names: Sequence[str],
    include_pf_features: bool,
    include_dtw_features: bool,
    include_dense_features: bool,
) -> list[str]:
    remove: set[str] = set()
    if not include_pf_features:
        for c in feature_names:
            if c.startswith("pf_") or c.startswith("tdpf"):
                remove.add(c)
    if not include_dtw_features:
        for c in feature_names:
            if c.startswith("dtw_") or c.startswith("tddtw"):
                remove.add(c)
    if not include_dense_features:
        for c in feature_names:
            if c.startswith("dense_") or c.startswith("tvt_dense") or c in {"pf_vs_dense", "spatial_vs_dense"}:
                remove.add(c)
    return [c for c in feature_names if c not in remove]


def select_feature_columns(
    train_df: pd.DataFrame,
    feature_list_source: Path | None,
    include_pf_features: bool,
    include_dtw_features: bool,
    include_dense_features: bool,
) -> tuple[list[str], dict[str, Any]]:
    excluded = {"id", "well", "target"}
    numeric_cols = [
        c for c in train_df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    requested = read_feature_list(feature_list_source)
    if requested is None:
        selected = sorted(numeric_cols)
        source = "numeric_columns"
        missing: list[str] = []
    else:
        selected = [f for f in requested if f in numeric_cols]
        missing = [f for f in requested if f not in numeric_cols]
        source = str(feature_list_source)

    selected = drop_feature_families(
        selected,
        include_pf_features=include_pf_features,
        include_dtw_features=include_dtw_features,
        include_dense_features=include_dense_features,
    )
    validate_feature_list(selected)
    return selected, {
        "source": source,
        "requested_count": 0 if requested is None else len(requested),
        "selected_count": len(selected),
        "missing_count": len(missing),
        "missing_first_25": missing[:25],
        "include_pf_features": bool(include_pf_features),
        "include_dtw_features": bool(include_dtw_features),
        "include_dense_features": bool(include_dense_features),
    }


def make_groupkfold_splits(train_df: pd.DataFrame, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = train_df["well"].astype(str).to_numpy()
    unique_wells = np.unique(groups)
    if len(unique_wells) < n_splits:
        raise ValueError(f"n_splits={n_splits} exceeds unique wells={len(unique_wells)}")
    splitter = GroupKFold(n_splits=n_splits)
    splits = [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in splitter.split(train_df, groups=groups)]
    validate_group_splits(groups, splits)
    return splits


def make_lgbm_params(
    learning_rate: float,
    seed: int,
    n_estimators: int,
    device_type: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "boosting_type": "gbdt",
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(learning_rate),
        "num_leaves": 255,
        "min_child_samples": 15,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 3.0,
        "reg_alpha": 0.05,
        "seed": int(seed),
        "verbosity": -1,
        "num_threads": max(1, (os.cpu_count() or 1) - 1),
        "device_type": device_type,
    }
    if device_type == "gpu":
        params.setdefault("gpu_use_dp", False)
        params.setdefault("max_bin", 255)
    if overrides:
        params.update(overrides)
    params["n_estimators"] = int(n_estimators)
    return params


def build_lgbm_families(
    learning_rates: Sequence[float],
    seeds: Sequence[int],
    n_estimators: int,
    device_type: str,
    params_override: dict[str, Any] | None = None,
) -> list[LGBMFamilyConfig]:
    if len(learning_rates) != len(seeds):
        raise ValueError("LightGBM learning-rate and seed lists must have equal length.")
    families: list[LGBMFamilyConfig] = []
    for i, (lr, seed) in enumerate(zip(learning_rates, seeds), start=1):
        name = f"lightgbm-{i}"
        params = make_lgbm_params(lr, seed, n_estimators, device_type, params_override)
        families.append(LGBMFamilyConfig(name=name, learning_rate=float(lr), seed=int(seed), params=params))
    return families


def train_family_cv(
    train_df: pd.DataFrame,
    features: list[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    family: LGBMFamilyConfig,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, list[Any], pd.DataFrame]:
    X = train_df[features]
    y = train_df["target"].to_numpy(np.float64)
    oof = np.zeros(len(train_df), dtype=np.float64)
    models: list[Any] = []
    rows: list[dict[str, Any]] = []

    train_params = dict(family.params)
    n_estimators = int(train_params.pop("n_estimators"))

    for fold, (train_idx, valid_idx) in enumerate(splits):
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        X_valid = X.iloc[valid_idx]
        y_valid = y[valid_idx]

        fold_params = dict(train_params)
        fold_params["seed"] = int(family.seed + fold)
        dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=True)
        dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain, free_raw_data=True)
        callbacks = []
        if early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), verbose=False))

        model = lgb.train(
            params=fold_params,
            train_set=dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=callbacks,
        )
        best_iteration = getattr(model, "best_iteration", None) or n_estimators
        pred = model.predict(X_valid, num_iteration=best_iteration)
        oof[valid_idx] = pred
        rmse = float(np.sqrt(np.mean((pred - y_valid) ** 2)))
        rows.append(
            {
                "family": family.name,
                "fold": int(fold),
                "rows": int(len(valid_idx)),
                "n_train_wells": int(train_df.iloc[train_idx]["well"].nunique()),
                "n_valid_wells": int(train_df.iloc[valid_idx]["well"].nunique()),
                "rmse_delta": rmse,
                "best_iteration": int(best_iteration),
            }
        )
        models.append(model)

    return oof, models, pd.DataFrame(rows)


def blend_weights_from_rmse(rmse_by_family: dict[str, float]) -> dict[str, float]:
    inv = {k: 1.0 / max(float(v), 1e-9) for k, v in rmse_by_family.items()}
    total = float(sum(inv.values()))
    return {k: float(v / total) for k, v in inv.items()}


def apply_postprocess_delta(
    df: pd.DataFrame,
    model_delta: np.ndarray,
    alpha: float,
    tau: float,
    w_pf: float,
) -> np.ndarray:
    pf_delta = df["pf_ancc"].to_numpy(np.float64) - df["last_known_tvt"].to_numpy(np.float64)
    mixed = model_delta * (1.0 - float(w_pf)) + pf_delta * float(w_pf)
    if tau > 0:
        md_since = np.maximum(df["md_since"].to_numpy(np.float64), 0.0)
        mixed = mixed * (1.0 - np.exp(-md_since / float(tau)))
    mixed = mixed * float(alpha)
    return df["last_known_tvt"].to_numpy(np.float64) + mixed


def smooth_predictions_by_well(df: pd.DataFrame, pred_abs: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    if window <= 0:
        return pred_abs.astype(np.float64)
    out = pred_abs.copy().astype(np.float64)
    for _, idx in df.groupby("well", sort=False).groups.items():
        idc = np.asarray(list(idx), dtype=np.int64)
        values = out[idc]
        local_window = min(int(window), len(values))
        if local_window % 2 == 0:
            local_window -= 1
        if local_window < int(polyorder) + 2:
            continue
        out[idc] = savgol_filter(values, window_length=local_window, polyorder=int(polyorder))
    return out


def true_abs_tvt(df: pd.DataFrame) -> np.ndarray:
    return df["last_known_tvt"].to_numpy(np.float64) + df["target"].to_numpy(np.float64)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def evaluate_abs_rmse(df: pd.DataFrame, pred_abs: np.ndarray) -> float:
    return rmse(true_abs_tvt(df), pred_abs)


def run_postprocess_sweep(
    df: pd.DataFrame,
    blend_delta: np.ndarray,
    grid: PostprocessGrid,
    fixed_postprocess: dict[str, float] | None = None,
    fixed_smoothing: dict[str, int] | None = None,
) -> tuple[dict[str, float], dict[str, int], float]:
    if fixed_postprocess is not None:
        alpha_grid = (float(fixed_postprocess["alpha"]),)
        tau_grid = (float(fixed_postprocess["tau"]),)
        w_pf_grid = (float(fixed_postprocess["w_pf"]),)
    else:
        alpha_grid = grid.alpha
        tau_grid = grid.tau
        w_pf_grid = grid.w_pf

    if fixed_smoothing is not None:
        smoothing_windows = (int(fixed_smoothing["window"]),)
        smoothing_polyorders = (int(fixed_smoothing["polyorder"]),)
    else:
        smoothing_windows = grid.smoothing_windows
        smoothing_polyorders = grid.smoothing_polyorders

    best_rmse = float("inf")
    best_post = {"alpha": 1.0, "tau": 0.0, "w_pf": 0.0}
    best_smoothing = {"window": 0, "polyorder": 2}

    for alpha in alpha_grid:
        for tau in tau_grid:
            for w_pf in w_pf_grid:
                pred_abs = apply_postprocess_delta(df, blend_delta, alpha=alpha, tau=tau, w_pf=w_pf)
                for window in smoothing_windows:
                    for poly in smoothing_polyorders:
                        if window == 0 and poly != smoothing_polyorders[0]:
                            continue
                        smoothed = smooth_predictions_by_well(df, pred_abs, window=window, polyorder=poly)
                        score = evaluate_abs_rmse(df, smoothed)
                        if score < best_rmse:
                            best_rmse = score
                            best_post = {"alpha": float(alpha), "tau": float(tau), "w_pf": float(w_pf)}
                            best_smoothing = {"window": int(window), "polyorder": int(poly)}

    return best_post, best_smoothing, best_rmse


def make_per_well_rmse(df: pd.DataFrame, pred_abs: np.ndarray) -> pd.DataFrame:
    eval_df = pd.DataFrame(
        {
            "well": df["well"].astype(str).to_numpy(),
            "true_tvt": true_abs_tvt(df),
            "pred_tvt": pred_abs,
        }
    )
    eval_df["error"] = eval_df["pred_tvt"] - eval_df["true_tvt"]
    eval_df["sq_error"] = eval_df["error"] ** 2
    return (
        eval_df.groupby("well", as_index=False)
        .agg(
            rows=("well", "count"),
            rmse=("sq_error", lambda x: float(np.sqrt(np.mean(x)))),
            mae=("error", lambda x: float(np.mean(np.abs(x)))),
            bias=("error", "mean"),
        )
        .sort_values("rmse", ascending=False)
        .reset_index(drop=True)
    )


def parse_json_overrides(raw: str | None) -> dict[str, Any]:
    if raw is None or raw.strip() == "":
        return {}
    node = json.loads(raw)
    if not isinstance(node, dict):
        raise ValueError("Expected JSON object for LightGBM parameter overrides.")
    return node
