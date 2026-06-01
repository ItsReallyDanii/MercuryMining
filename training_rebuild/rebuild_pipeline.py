#!/usr/bin/env python
"""
Rebuild skeleton for ROGII artifact regeneration from official competition data.

Key properties:
- Uses the recovered inference feature builder to keep feature compatibility.
- Uses masked-tail style CV grouped by well.
- Exports artifacts in the format required by inference notebook:
  - feature_list.txt
  - blend_weights.json
  - model_params.json
  - optuna_params.json
  - models/lightgbm-*/models.pkl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass
class RebuildConfig:
    dataset_root: Path
    inference_module: Path
    output_root: Path
    artifact_output_root: Path
    feature_list_source: Path | None
    n_splits: int
    seed: int
    n_estimators: int
    early_stopping_rounds: int
    max_worst_wells: int
    max_train_wells: int
    max_train_rows: int
    sweep_mode: str
    export_worst_well_plots: bool
    export_rogii_viewer_csv: bool


MODEL_FAMILIES: dict[str, dict[str, Any]] = {
    "lightgbm-1": {"learning_rate": 0.025},
    "lightgbm-2": {"learning_rate": 0.020},
    "lightgbm-3": {"learning_rate": 0.030},
}


def parse_args() -> RebuildConfig:
    parser = argparse.ArgumentParser(description="Rebuild ROGII artifacts with masked-tail CV by well.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("input/rogii-wellbore-geology-prediction"),
        help="Competition dataset root containing train/test/sample_submission.csv.",
    )
    parser.add_argument(
        "--inference-module",
        type=Path,
        default=Path("inference/rogii-rolling_inference_only.py"),
        help="Recovered inference Python module used for feature construction.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("training_rebuild/output"),
        help="Diagnostics and intermediate output directory.",
    )
    parser.add_argument(
        "--artifact-output-root",
        type=Path,
        default=Path("training_rebuild/output/artifacts"),
        help="Exported artifact root matching inference loader format.",
    )
    parser.add_argument(
        "--feature-list-source",
        type=Path,
        default=Path("output/kaggle_artifacts_upload/feature_list.txt"),
        help="Optional feature_list.txt to enforce compatibility; if missing, numeric columns are used.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--max-worst-wells", type=int, default=12)
    parser.add_argument(
        "--max-train-wells",
        type=int,
        default=0,
        help="If >0, only the first N train wells are used (smoke/debug mode).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=0,
        help="If >0, cap training feature rows after feature build (smoke/debug mode).",
    )
    parser.add_argument(
        "--sweep-mode",
        type=str,
        default="full",
        choices=["full", "fast"],
        help="Postprocess/smoothing sweep size. Use fast for smoke runs.",
    )
    parser.add_argument("--export-worst-well-plots", action="store_true")
    parser.add_argument("--export-rogii-viewer-csv", action="store_true")
    args = parser.parse_args()

    return RebuildConfig(
        dataset_root=args.dataset_root,
        inference_module=args.inference_module,
        output_root=args.output_root,
        artifact_output_root=args.artifact_output_root,
        feature_list_source=args.feature_list_source,
        n_splits=args.n_splits,
        seed=args.seed,
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        max_worst_wells=args.max_worst_wells,
        max_train_wells=args.max_train_wells,
        max_train_rows=args.max_train_rows,
        sweep_mode=args.sweep_mode,
        export_worst_well_plots=args.export_worst_well_plots,
        export_rogii_viewer_csv=args.export_rogii_viewer_csv,
    )


def set_seeds(seed: int) -> None:
    np.random.seed(seed)


def load_inference_module(module_path: Path, cache_dir: Path):
    if not module_path.exists():
        raise FileNotFoundError(f"Inference module not found: {module_path}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir.resolve())

    # Keep a stable module name so numba cache env restoration can resolve imports.
    module_name = "rogii_inference_rebuild_module"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_train_features(
    mod,
    dataset_root: Path,
    max_train_wells: int = 0,
    max_train_rows: int = 0,
) -> pd.DataFrame:
    train_dir = dataset_root / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")

    train_paths = sorted(train_dir.glob("*__horizontal_well.csv"))
    if not train_paths:
        raise FileNotFoundError(f"No horizontal well files found under {train_dir}")
    if max_train_wells > 0:
        train_paths = train_paths[:max_train_wells]
        print(f"restricted train wells: {len(train_paths)} (max_train_wells={max_train_wells})")

    mod._FI, mod._DI = mod.init_imputers(train_paths, dataset_root)
    train_df = mod.build_dataset(train_paths, is_train=True, label="train")
    if train_df.empty:
        raise ValueError("Recovered feature builder returned empty training features.")

    required = {"id", "well", "target", "last_known_tvt", "pf_ancc", "md_since"}
    missing = sorted(required - set(train_df.columns))
    if missing:
        raise KeyError(f"Training feature set is missing required columns: {missing}")
    if max_train_rows > 0 and len(train_df) > max_train_rows:
        train_df = train_df.iloc[:max_train_rows].copy()
        print(f"restricted train rows: {len(train_df)} (max_train_rows={max_train_rows})")

    return train_df.reset_index(drop=True)


def select_feature_columns(train_df: pd.DataFrame, feature_list_source: Path | None) -> list[str]:
    excluded = {"id", "well", "target"}
    numeric_cols = [
        c for c in train_df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    if feature_list_source is None or not feature_list_source.exists():
        features = sorted(numeric_cols)
        if not features:
            raise ValueError("No numeric features were found for training.")
        return features

    requested = [
        line.strip()
        for line in feature_list_source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    features = [f for f in requested if f in numeric_cols]
    missing = [f for f in requested if f not in numeric_cols]
    if missing:
        print(f"warning: {len(missing)} requested features were not found and will be dropped.")
    if not features:
        raise ValueError("Feature list source produced zero usable columns.")
    return features


def assign_group_folds(train_df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    groups = train_df["well"].astype(str).to_numpy()
    unique_wells = np.unique(groups)
    if len(unique_wells) < n_splits:
        raise ValueError(f"n_splits={n_splits} exceeds unique wells={len(unique_wells)}")

    rng = np.random.RandomState(seed)
    shuffled = unique_wells.copy()
    rng.shuffle(shuffled)

    well_to_fold: dict[str, int] = {}
    for i, w in enumerate(shuffled):
        well_to_fold[str(w)] = int(i % n_splits)

    fold_idx = np.array([well_to_fold[str(w)] for w in groups], dtype=np.int32)
    return fold_idx


def make_lgbm_params(learning_rate: float, seed: int, n_estimators: int) -> dict[str, Any]:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(learning_rate),
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.85,            # alias bagging_fraction
        "subsample_freq": 1,          # alias bagging_freq
        "colsample_bytree": 0.85,     # alias feature_fraction
        "reg_alpha": 0.1,             # alias lambda_l1
        "reg_lambda": 0.5,            # alias lambda_l2
        "seed": int(seed),
        "num_threads": max(1, (os.cpu_count() or 1) - 1),
        "verbosity": -1,
    }


def train_family_cv(
    train_df: pd.DataFrame,
    features: list[str],
    fold_idx: np.ndarray,
    learning_rate: float,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, list[Any], pd.DataFrame]:
    X = train_df[features]
    y = train_df["target"].to_numpy(np.float64)
    oof = np.zeros(len(train_df), dtype=np.float64)
    models: list[Any] = []
    fold_rows: list[dict[str, Any]] = []

    for fold in sorted(np.unique(fold_idx)):
        tr_mask = fold_idx != fold
        va_mask = fold_idx == fold
        X_tr = X.loc[tr_mask]
        y_tr = y[tr_mask]
        X_va = X.loc[va_mask]
        y_va = y[va_mask]

        params = make_lgbm_params(
            learning_rate=learning_rate,
            seed=seed + int(fold),
            n_estimators=n_estimators,
        )
        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=True)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain, free_raw_data=True)
        model = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=int(n_estimators),
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
        best_iter = getattr(model, "best_iteration", None)
        pred_va = model.predict(X_va, num_iteration=best_iter)
        oof[va_mask] = pred_va

        rmse = float(np.sqrt(np.mean((pred_va - y_va) ** 2)))
        fold_rows.append(
            {
                "fold": int(fold),
                "rows": int(np.sum(va_mask)),
                "rmse": rmse,
                "best_iteration": int(best_iter if best_iter is not None else n_estimators),
            }
        )
        models.append(model)

    fold_df = pd.DataFrame(fold_rows).sort_values("fold").reset_index(drop=True)
    return oof, models, fold_df


def blend_weights_from_rmse(rmse_by_family: dict[str, float]) -> dict[str, float]:
    inv = {k: 1.0 / max(v, 1e-9) for k, v in rmse_by_family.items()}
    s = float(sum(inv.values()))
    return {k: float(v / s) for k, v in inv.items()}


def apply_postprocess_delta(
    df: pd.DataFrame,
    model_delta: np.ndarray,
    alpha: float,
    tau: float,
    w_pf: float,
) -> np.ndarray:
    pf_delta = df["pf_ancc"].to_numpy(np.float64) - df["last_known_tvt"].to_numpy(np.float64)
    mixed = model_delta * (1.0 - w_pf) + pf_delta * w_pf
    if tau > 0:
        md_since = np.maximum(df["md_since"].to_numpy(np.float64), 0.0)
        mixed = mixed * (1.0 - np.exp(-md_since / tau))
    mixed = mixed * alpha
    return df["last_known_tvt"].to_numpy(np.float64) + mixed


def smooth_predictions_by_well(df: pd.DataFrame, pred_abs: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    if window <= 0:
        return pred_abs
    out = pred_abs.copy().astype(np.float64)
    for _, idx in df.groupby("well", sort=False).groups.items():
        idc = np.asarray(list(idx))
        v = out[idc]
        wl = min(window, len(v))
        if wl % 2 == 0:
            wl -= 1
        if wl < polyorder + 2:
            continue
        out[idc] = savgol_filter(v, window_length=wl, polyorder=polyorder)
    return out


def evaluate_abs_rmse(df: pd.DataFrame, pred_abs: np.ndarray) -> float:
    true_abs = df["last_known_tvt"].to_numpy(np.float64) + df["target"].to_numpy(np.float64)
    return float(np.sqrt(np.mean((pred_abs - true_abs) ** 2)))


def run_postprocess_sweep(
    df: pd.DataFrame,
    blend_delta: np.ndarray,
    mode: str = "full",
) -> tuple[dict[str, float], dict[str, int], float]:
    if mode == "fast":
        alpha_grid = [0.99, 1.00]
        tau_grid = [0.0, 200.0]
        w_pf_grid = [0.0, 0.50]
        smooth_windows = [0, 17]
        smooth_polyorders = [2]
    else:
        alpha_grid = [0.95, 0.99, 1.00, 1.01]
        tau_grid = [0.0, 100.0, 200.0, 300.0]
        w_pf_grid = [0.0, 0.25, 0.50]
        smooth_windows = [0, 11, 17, 21]
        smooth_polyorders = [2, 3]

    best_rmse = float("inf")
    best_post = {"alpha": 1.0, "tau": 0.0, "w_pf": 0.0}
    best_smooth = {"window": 0, "polyorder": 2}

    for alpha in alpha_grid:
        for tau in tau_grid:
            for w_pf in w_pf_grid:
                pred_abs = apply_postprocess_delta(df, blend_delta, alpha=alpha, tau=tau, w_pf=w_pf)
                for window in smooth_windows:
                    for poly in smooth_polyorders:
                        if window == 0 and poly != smooth_polyorders[0]:
                            continue
                        smooth_abs = smooth_predictions_by_well(df, pred_abs, window=window, polyorder=poly)
                        rmse = evaluate_abs_rmse(df, smooth_abs)
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_post = {"alpha": float(alpha), "tau": float(tau), "w_pf": float(w_pf)}
                            best_smooth = {"window": int(window), "polyorder": int(poly)}

    return best_post, best_smooth, best_rmse


def make_per_well_rmse(df: pd.DataFrame, pred_abs: np.ndarray) -> pd.DataFrame:
    true_abs = df["last_known_tvt"].to_numpy(np.float64) + df["target"].to_numpy(np.float64)
    eval_df = pd.DataFrame(
        {
            "well": df["well"].astype(str).to_numpy(),
            "true_tvt": true_abs,
            "pred_tvt": pred_abs,
        }
    )
    eval_df["err"] = eval_df["pred_tvt"] - eval_df["true_tvt"]
    eval_df["sq_err"] = eval_df["err"] ** 2

    per_well = (
        eval_df.groupby("well", as_index=False)
        .agg(
            rows=("well", "count"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            mae=("err", lambda x: float(np.mean(np.abs(x)))),
            bias=("err", "mean"),
        )
        .sort_values("rmse", ascending=False)
        .reset_index(drop=True)
    )
    return per_well


def save_worst_well_plots(df: pd.DataFrame, pred_abs: np.ndarray, per_well: pd.DataFrame, output_dir: Path, top_n: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    true_abs = df["last_known_tvt"].to_numpy(np.float64) + df["target"].to_numpy(np.float64)
    plot_df = df[["well", "md_since"]].copy()
    plot_df["true_tvt"] = true_abs
    plot_df["pred_tvt"] = pred_abs

    worst = per_well.head(min(top_n, len(per_well)))["well"].tolist()
    for well in worst:
        g = plot_df[plot_df["well"] == well].reset_index(drop=True)
        x = g["md_since"].to_numpy(np.float64) if "md_since" in g.columns else np.arange(len(g), dtype=np.float64)

        plt.figure(figsize=(10, 4))
        plt.plot(x, g["true_tvt"], label="true_tvt", linewidth=1.5)
        plt.plot(x, g["pred_tvt"], label="pred_tvt", linewidth=1.5)
        plt.title(f"Worst-well diagnostic: {well}")
        plt.xlabel("md_since")
        plt.ylabel("TVT")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{well}.png", dpi=150)
        plt.close()


def export_artifacts(
    artifact_root: Path,
    feature_list: list[str],
    blend_weights: dict[str, float],
    model_params: dict[str, Any],
    optuna_params: dict[str, Any],
    family_models: dict[str, list[Any]],
) -> None:
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "models").mkdir(parents=True, exist_ok=True)

    (artifact_root / "feature_list.txt").write_text("\n".join(feature_list) + "\n", encoding="utf-8")
    (artifact_root / "blend_weights.json").write_text(json.dumps(blend_weights, indent=2), encoding="utf-8")
    (artifact_root / "model_params.json").write_text(json.dumps(model_params, indent=2), encoding="utf-8")
    (artifact_root / "optuna_params.json").write_text(json.dumps(optuna_params, indent=2), encoding="utf-8")

    for family, models in family_models.items():
        model_dir = artifact_root / "models" / family
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, model_dir / "models.pkl")


def main() -> None:
    cfg = parse_args()
    set_seeds(cfg.seed)
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    cfg.artifact_output_root.mkdir(parents=True, exist_ok=True)

    mod = load_inference_module(
        module_path=cfg.inference_module,
        cache_dir=cfg.output_root / "numba_cache",
    )
    mod.CFG.n_jobs = min(4, os.cpu_count() or 1)
    mod.CFG.seed = cfg.seed

    train_df = build_train_features(
        mod,
        cfg.dataset_root,
        max_train_wells=cfg.max_train_wells,
        max_train_rows=cfg.max_train_rows,
    )
    features = select_feature_columns(train_df, cfg.feature_list_source)
    fold_idx = assign_group_folds(train_df, cfg.n_splits, cfg.seed)

    family_oof: dict[str, np.ndarray] = {}
    family_models: dict[str, list[Any]] = {}
    rmse_by_family: dict[str, float] = {}
    fold_logs: list[pd.DataFrame] = []
    model_params: dict[str, Any] = {}

    for family_name, family_cfg in MODEL_FAMILIES.items():
        lr = float(family_cfg["learning_rate"])
        oof, models, fold_df = train_family_cv(
            train_df=train_df,
            features=features,
            fold_idx=fold_idx,
            learning_rate=lr,
            seed=cfg.seed,
            n_estimators=cfg.n_estimators,
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        family_oof[family_name] = oof
        family_models[family_name] = models
        rmse = float(np.sqrt(np.mean((oof - train_df["target"].to_numpy(np.float64)) ** 2)))
        rmse_by_family[family_name] = rmse

        fold_df["family"] = family_name
        fold_logs.append(fold_df)
        model_params[family_name] = {
            "params": make_lgbm_params(lr, cfg.seed, cfg.n_estimators),
            "cv_rmse_delta": rmse,
            "fold_rows": fold_df[["fold", "rows", "rmse", "best_iteration"]].to_dict(orient="records"),
        }

    weights = blend_weights_from_rmse(rmse_by_family)
    blend_delta = np.zeros(len(train_df), dtype=np.float64)
    for family, w in weights.items():
        blend_delta += family_oof[family] * float(w)

    post_params, smooth_params, best_abs_rmse = run_postprocess_sweep(
        train_df,
        blend_delta,
        mode=cfg.sweep_mode,
    )
    pred_abs = apply_postprocess_delta(train_df, blend_delta, **post_params)
    pred_abs = smooth_predictions_by_well(
        train_df,
        pred_abs,
        window=smooth_params["window"],
        polyorder=smooth_params["polyorder"],
    )

    per_well = make_per_well_rmse(train_df, pred_abs)
    overall_abs_rmse = evaluate_abs_rmse(train_df, pred_abs)

    fold_rmse = pd.concat(fold_logs, ignore_index=True).sort_values(["family", "fold"]).reset_index(drop=True)
    fold_rmse.to_csv(cfg.output_root / "fold_rmse.csv", index=False)
    per_well.to_csv(cfg.output_root / "per_well_rmse.csv", index=False)
    pd.DataFrame([{"overall_abs_rmse": overall_abs_rmse, "sweep_best_abs_rmse": best_abs_rmse}]).to_csv(
        cfg.output_root / "overall_rmse.csv",
        index=False,
    )

    oof_df = train_df[["id", "well", "target", "last_known_tvt", "md_since"]].copy()
    oof_df["true_tvt"] = train_df["last_known_tvt"] + train_df["target"]
    oof_df["pred_delta"] = blend_delta
    oof_df["pred_tvt"] = pred_abs
    oof_df["abs_error"] = np.abs(oof_df["pred_tvt"] - oof_df["true_tvt"])
    oof_df.to_csv(cfg.output_root / "oof_predictions.csv", index=False)

    if cfg.export_worst_well_plots:
        save_worst_well_plots(
            df=train_df,
            pred_abs=pred_abs,
            per_well=per_well,
            output_dir=cfg.output_root / "worst_well_plots",
            top_n=cfg.max_worst_wells,
        )

    if cfg.export_rogii_viewer_csv:
        viewer = oof_df[["id", "well", "pred_tvt", "true_tvt", "abs_error"]].copy()
        viewer.to_csv(cfg.output_root / "rogii_viewer_export.csv", index=False)

    optuna_params = {"all": post_params}
    export_artifacts(
        artifact_root=cfg.artifact_output_root,
        feature_list=features,
        blend_weights=weights,
        model_params=model_params,
        optuna_params=optuna_params,
        family_models=family_models,
    )

    run_metrics = {
        "family_delta_rmse": rmse_by_family,
        "blend_weights": weights,
        "postprocess_params": post_params,
        "smoothing_params": smooth_params,
        "overall_abs_rmse": overall_abs_rmse,
        "feature_count": len(features),
        "n_rows": int(len(train_df)),
        "n_wells": int(train_df["well"].nunique()),
        "max_train_wells": int(cfg.max_train_wells),
        "max_train_rows": int(cfg.max_train_rows),
        "sweep_mode": cfg.sweep_mode,
        "artifact_output_root": str(cfg.artifact_output_root),
    }
    (cfg.output_root / "run_metrics.json").write_text(json.dumps(run_metrics, indent=2), encoding="utf-8")

    print(json.dumps(run_metrics, indent=2))


if __name__ == "__main__":
    main()
