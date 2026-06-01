"""Model-stack utilities for v1.5 local smoke experiments.

This module is intentionally separate from the v1 LightGBM training path. It
trains model families on the existing v1 feature table and reports OOF blend
diagnostics; it does not define the Kaggle inference contract.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .training import blend_weights_from_rmse, rmse


@dataclass(frozen=True)
class StackFamilyConfig:
    name: str
    family: str
    seed: int
    params: dict[str, Any]


@dataclass(frozen=True)
class BlendResult:
    method: str
    pred_delta: np.ndarray
    weights: dict[str, float]
    diagnostics: dict[str, Any]


def dependency_status() -> dict[str, bool]:
    return {
        name: importlib.util.find_spec(name) is not None
        for name in ("lightgbm", "catboost", "xgboost", "sklearn", "scipy")
    }


def ensure_dependencies(families: Sequence[str]) -> dict[str, bool]:
    status = dependency_status()
    required = {"lightgbm": "lightgbm", "catboost": "catboost", "xgboost": "xgboost", "hgb": "sklearn"}
    missing = sorted({required[f] for f in families if f in required and not status.get(required[f], False)})
    if missing:
        raise ImportError(
            "Missing dependencies for requested v1.5 model families: "
            + ", ".join(missing)
            + ". Install them or remove the corresponding family from --model-families."
        )
    return status


def parse_family_names(raw: str) -> tuple[str, ...]:
    families = tuple(x.strip().lower() for x in raw.split(",") if x.strip())
    if not families:
        raise ValueError("At least one model family must be requested.")
    allowed = {"lightgbm", "catboost", "xgboost", "hgb"}
    unknown = sorted(set(families) - allowed)
    if unknown:
        raise ValueError(f"Unknown model families: {unknown}. Allowed: {sorted(allowed)}")
    return families


def build_stack_families(
    requested: Sequence[str],
    n_estimators: int,
    seed: int,
    device_type: str = "cpu",
    catboost_variants: Sequence[dict[str, Any]] | None = None,
) -> list[StackFamilyConfig]:
    families: list[StackFamilyConfig] = []
    base_seeds = (42, 7, 123)
    base_lrs = (0.025, 0.020, 0.030)

    if "lightgbm" in requested:
        for i, (lr, s) in enumerate(zip(base_lrs, base_seeds), start=1):
            families.append(
                StackFamilyConfig(
                    name=f"lightgbm-{i}",
                    family="lightgbm",
                    seed=int(seed + s),
                    params={
                        "boosting_type": "gbdt",
                        "objective": "regression",
                        "metric": "rmse",
                        "learning_rate": float(lr),
                        "num_leaves": 255,
                        "min_child_samples": 15,
                        "subsample": 0.8,
                        "subsample_freq": 1,
                        "colsample_bytree": 0.8,
                        "reg_lambda": 3.0,
                        "reg_alpha": 0.05,
                        "verbosity": -1,
                        "device_type": device_type,
                        "n_estimators": int(n_estimators),
                    },
                )
            )

    if "catboost" in requested:
        if catboost_variants is None:
            catboost_variants = [
                {"learning_rate": base_lrs[0], "depth": 7, "l2_leaf_reg": 2.0, "seed_offset": base_seeds[0]},
                {"learning_rate": base_lrs[1], "depth": 7, "l2_leaf_reg": 2.0, "seed_offset": base_seeds[1]},
            ]
        for i, variant in enumerate(catboost_variants, start=1):
            seed_offset = int(variant.get("seed_offset", base_seeds[(i - 1) % len(base_seeds)]))
            l2_leaf_reg = float(variant.get("l2_leaf_reg", 2.0))
            min_data_in_leaf = int(variant.get("min_data_in_leaf", 15))
            border_count = int(variant.get("border_count", 254))
            families.append(
                StackFamilyConfig(
                    name=f"catboost-{i}",
                    family="catboost",
                    seed=int(seed + seed_offset),
                    params={
                        "iterations": int(n_estimators),
                        "learning_rate": float(variant.get("learning_rate", base_lrs[0])),
                        "depth": int(variant.get("depth", 7)),
                        "l2_leaf_reg": l2_leaf_reg,
                        "min_data_in_leaf": min_data_in_leaf,
                        "border_count": border_count,
                        "loss_function": "RMSE",
                        "od_type": "Iter",
                        "verbose": False,
                        "allow_writing_files": False,
                    },
                )
            )

    if "xgboost" in requested:
        families.append(
            StackFamilyConfig(
                name="xgboost-1",
                family="xgboost",
                seed=int(seed + 42),
                params={
                    "n_estimators": int(n_estimators),
                    "learning_rate": 0.025,
                    "max_depth": 7,
                    "subsample": 0.8,
                    "colsample_bytree": 0.85,
                    "reg_lambda": 3.0,
                    "reg_alpha": 0.05,
                    "objective": "reg:squarederror",
                    "tree_method": "hist",
                    "n_jobs": -1,
                    "verbosity": 0,
                },
            )
        )

    if "hgb" in requested:
        families.append(
            StackFamilyConfig(
                name="hgb-1",
                family="hgb",
                seed=int(seed + 42),
                params={
                    "max_iter": int(n_estimators),
                    "learning_rate": 0.05,
                    "max_leaf_nodes": 63,
                    "l2_regularization": 0.1,
                    "early_stopping": False,
                },
            )
        )

    return families


def _train_lightgbm_fold(
    family: StackFamilyConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    early_stopping_rounds: int,
    fold_seed: int,
) -> tuple[Any, np.ndarray, int | None]:
    import lightgbm as lgb

    params = dict(family.params)
    n_estimators = int(params.pop("n_estimators"))
    params["seed"] = int(fold_seed)
    dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=True)
    dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain, free_raw_data=True)
    callbacks = []
    if early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), verbose=False))
    model = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=n_estimators,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=callbacks,
    )
    best_iteration = getattr(model, "best_iteration", None) or n_estimators
    pred = np.asarray(model.predict(X_valid, num_iteration=best_iteration), dtype=np.float64)
    return model, pred, int(best_iteration)


def _train_catboost_fold(
    family: StackFamilyConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    early_stopping_rounds: int,
    fold_seed: int,
) -> tuple[Any, np.ndarray, int | None]:
    from catboost import CatBoostRegressor, Pool

    params = dict(family.params)
    params["random_seed"] = int(fold_seed)
    params["od_wait"] = int(max(1, early_stopping_rounds))
    model = CatBoostRegressor(**params)
    model.fit(
        Pool(X_train, label=y_train),
        eval_set=Pool(X_valid, label=y_valid),
        use_best_model=True,
        verbose=False,
    )
    pred = np.asarray(model.predict(X_valid), dtype=np.float64)
    best_iteration = getattr(model, "best_iteration_", None)
    return model, pred, None if best_iteration is None else int(best_iteration)


def _train_xgboost_fold(
    family: StackFamilyConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    early_stopping_rounds: int,
    fold_seed: int,
) -> tuple[Any, np.ndarray, int | None]:
    import xgboost as xgb

    params = dict(family.params)
    params["random_state"] = int(fold_seed)
    if early_stopping_rounds > 0:
        params["early_stopping_rounds"] = int(early_stopping_rounds)
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    pred = np.asarray(model.predict(X_valid), dtype=np.float64)
    best_iteration = getattr(model, "best_iteration", None)
    return model, pred, None if best_iteration is None else int(best_iteration)


def _train_hgb_fold(
    family: StackFamilyConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    fold_seed: int,
) -> tuple[Any, np.ndarray, int | None]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    params = dict(family.params)
    params["random_state"] = int(fold_seed)
    model = HistGradientBoostingRegressor(**params)
    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_valid), dtype=np.float64)
    n_iter = getattr(model, "n_iter_", None)
    return model, pred, None if n_iter is None else int(n_iter)


def train_stack_family_cv(
    train_df: pd.DataFrame,
    features: list[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    family: StackFamilyConfig,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, list[Any], pd.DataFrame]:
    X = train_df[features]
    y = train_df["target"].to_numpy(np.float64)
    oof = np.zeros(len(train_df), dtype=np.float64)
    models: list[Any] = []
    rows: list[dict[str, Any]] = []

    for fold, (train_idx, valid_idx) in enumerate(splits):
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        X_valid = X.iloc[valid_idx]
        y_valid = y[valid_idx]
        fold_seed = int(family.seed + fold)

        if family.family == "lightgbm":
            model, pred, best_iteration = _train_lightgbm_fold(
                family, X_train, y_train, X_valid, y_valid, early_stopping_rounds, fold_seed
            )
        elif family.family == "catboost":
            model, pred, best_iteration = _train_catboost_fold(
                family, X_train, y_train, X_valid, y_valid, early_stopping_rounds, fold_seed
            )
        elif family.family == "xgboost":
            model, pred, best_iteration = _train_xgboost_fold(
                family, X_train, y_train, X_valid, y_valid, early_stopping_rounds, fold_seed
            )
        elif family.family == "hgb":
            model, pred, best_iteration = _train_hgb_fold(family, X_train, y_train, X_valid, fold_seed)
        else:
            raise ValueError(f"Unsupported stack family: {family.family}")

        oof[valid_idx] = pred
        fold_rmse = float(np.sqrt(np.mean((pred - y_valid) ** 2)))
        rows.append(
            {
                "family": family.name,
                "family_type": family.family,
                "fold": int(fold),
                "rows": int(len(valid_idx)),
                "n_train_wells": int(train_df.iloc[train_idx]["well"].nunique()),
                "n_valid_wells": int(train_df.iloc[valid_idx]["well"].nunique()),
                "rmse_delta": fold_rmse,
                "best_iteration": None if best_iteration is None else int(best_iteration),
            }
        )
        models.append(model)

    return oof, models, pd.DataFrame(rows)


def _prediction_matrix(oof_by_family: dict[str, np.ndarray], family_order: Sequence[str]) -> np.ndarray:
    return np.column_stack([np.asarray(oof_by_family[name], dtype=np.float64) for name in family_order])


def _normalize_nonnegative_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    weights = np.clip(weights, 0.0, None)
    total = float(weights.sum())
    if total <= 0:
        return np.full(len(weights), 1.0 / max(len(weights), 1), dtype=np.float64)
    return weights / total


def blend_inverse_rmse(
    oof_by_family: dict[str, np.ndarray],
    rmse_by_family: dict[str, float],
    family_order: Sequence[str],
) -> BlendResult:
    weights = blend_weights_from_rmse({name: rmse_by_family[name] for name in family_order})
    pred = np.zeros(len(next(iter(oof_by_family.values()))), dtype=np.float64)
    for name in family_order:
        pred += np.asarray(oof_by_family[name], dtype=np.float64) * float(weights[name])
    return BlendResult("inverse_rmse", pred, weights, {})


def blend_average(oof_by_family: dict[str, np.ndarray], family_order: Sequence[str]) -> BlendResult:
    mat = _prediction_matrix(oof_by_family, family_order)
    weights = {name: float(1.0 / len(family_order)) for name in family_order}
    return BlendResult("average", mat.mean(axis=1), weights, {})


def blend_median(oof_by_family: dict[str, np.ndarray], family_order: Sequence[str]) -> BlendResult:
    mat = _prediction_matrix(oof_by_family, family_order)
    return BlendResult("median", np.median(mat, axis=1), {}, {})


def blend_nnls(oof_by_family: dict[str, np.ndarray], y: np.ndarray, family_order: Sequence[str]) -> BlendResult:
    from scipy.optimize import nnls

    mat = _prediction_matrix(oof_by_family, family_order)
    raw, residual = nnls(mat, np.asarray(y, dtype=np.float64))
    norm = _normalize_nonnegative_weights(raw)
    weights = {name: float(w) for name, w in zip(family_order, norm)}
    return BlendResult("nnls", mat @ norm, weights, {"raw_weights": raw.tolist(), "nnls_residual": float(residual)})


def blend_ridge(
    oof_by_family: dict[str, np.ndarray],
    y: np.ndarray,
    family_order: Sequence[str],
    alpha: float,
) -> BlendResult:
    from sklearn.linear_model import Ridge

    mat = _prediction_matrix(oof_by_family, family_order)
    model = Ridge(alpha=float(alpha), fit_intercept=False)
    model.fit(mat, np.asarray(y, dtype=np.float64))
    weights_arr = np.asarray(model.coef_, dtype=np.float64)
    pred = np.asarray(model.predict(mat), dtype=np.float64)
    weights = {name: float(w) for name, w in zip(family_order, weights_arr)}
    return BlendResult("ridge", pred, weights, {"alpha": float(alpha)})


def blend_hill_climb(
    oof_by_family: dict[str, np.ndarray],
    y: np.ndarray,
    family_order: Sequence[str],
    start_weights: dict[str, float] | None,
    seed: int,
    iterations: int,
    step_scale: float,
) -> BlendResult:
    mat = _prediction_matrix(oof_by_family, family_order)
    y_arr = np.asarray(y, dtype=np.float64)
    if start_weights is None:
        weights = np.full(len(family_order), 1.0 / len(family_order), dtype=np.float64)
    else:
        weights = np.array([float(start_weights.get(name, 0.0)) for name in family_order], dtype=np.float64)
        weights = _normalize_nonnegative_weights(weights)
    rng = np.random.default_rng(int(seed))
    best = weights.copy()
    best_score = rmse(y_arr, mat @ best)
    no_improve = 0
    for _ in range(int(iterations)):
        scale = float(step_scale) * (0.25 if no_improve > 500 else 1.0)
        cand = best + rng.normal(0.0, scale, size=len(best))
        cand = _normalize_nonnegative_weights(cand)
        score = rmse(y_arr, mat @ cand)
        if score < best_score:
            best = cand
            best_score = score
            no_improve = 0
        else:
            no_improve += 1
    weights_out = {name: float(w) for name, w in zip(family_order, best)}
    return BlendResult(
        "hill_climb",
        mat @ best,
        weights_out,
        {"iterations": int(iterations), "step_scale": float(step_scale), "delta_rmse": float(best_score)},
    )


def build_blends(
    oof_by_family: dict[str, np.ndarray],
    rmse_by_family: dict[str, float],
    y: np.ndarray,
    family_order: Sequence[str],
    seed: int,
    ridge_alpha: float,
    hill_iterations: int,
    hill_step_scale: float,
) -> list[BlendResult]:
    inverse = blend_inverse_rmse(oof_by_family, rmse_by_family, family_order)
    blends = [
        inverse,
        blend_average(oof_by_family, family_order),
        blend_median(oof_by_family, family_order),
        blend_nnls(oof_by_family, y, family_order),
        blend_ridge(oof_by_family, y, family_order, ridge_alpha),
        blend_hill_climb(
            oof_by_family,
            y,
            family_order,
            start_weights=inverse.weights,
            seed=seed,
            iterations=hill_iterations,
            step_scale=hill_step_scale,
        ),
    ]
    return blends
