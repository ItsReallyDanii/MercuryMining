#!/usr/bin/env python
"""Local v1.5 model-stack smoke experiment.

This entrypoint preserves the v1 training and Kaggle inference contract. It
builds the existing v1 feature table, trains additional model families locally,
and writes OOF blend diagnostics plus model metadata. It intentionally does not
export a drop-in Kaggle artifact.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from rogii_pipeline.artifacts import sha256_file, sha256_json, write_json
from rogii_pipeline.features import DEFAULT_BEAMS, DEFAULT_DTW_RADII, FeatureBuildConfig, InferenceFeatureBuilder
from rogii_pipeline.model_stack import (
    build_blends,
    build_stack_families,
    dependency_status,
    ensure_dependencies,
    parse_family_names,
    train_stack_family_cv,
)
from rogii_pipeline.training import (
    PostprocessGrid,
    apply_postprocess_delta,
    evaluate_abs_rmse,
    make_groupkfold_splits,
    make_per_well_rmse,
    parse_json_overrides,
    rmse,
    run_postprocess_sweep,
    select_feature_columns,
    smooth_predictions_by_well,
    true_abs_tvt,
)
from rogii_pipeline.validation import (
    validate_dataset_root,
    validate_feature_frame,
    validate_no_eval_target_feature_leakage_from_source,
)
from train import (
    optional_path,
    parse_beam_params,
    parse_float_tuple,
    parse_int_tuple,
    str_to_bool,
)


@dataclass(frozen=True)
class StackSmokeConfig:
    dataset_root: Path
    inference_module: Path
    output_root: Path
    feature_list_source: Path | None
    seed: int
    n_jobs: int
    n_splits: int
    max_train_wells: int
    max_train_rows: int
    include_pf_features: bool
    include_dtw_features: bool
    include_dense_features: bool
    dtw_radii: tuple[int, ...]
    beam_params: tuple[tuple[int, float, float, int, str], ...]
    model_families: tuple[str, ...]
    catboost_variants: tuple[dict[str, Any], ...] | None
    n_estimators: int
    early_stopping_rounds: int
    device_type: str
    ridge_alpha: float
    hill_iterations: int
    hill_step_scale: float
    tune_postprocess: bool
    fixed_alpha: float | None
    fixed_tau: float | None
    fixed_w_pf: float | None
    smoothing_window: int
    smoothing_polyorder: int
    postprocess_grid: PostprocessGrid
    max_worst_wells: int
    feature_cache: Path | None
    skip_leakage_source_check: bool


def parse_args() -> StackSmokeConfig:
    parser = argparse.ArgumentParser(description="Run a local v1.5 model-stack smoke experiment.")
    parser.add_argument("--dataset-root", type=Path, default=Path("input/rogii-wellbore-geology-prediction"))
    parser.add_argument("--inference-module", type=Path, default=Path("inference/rogii-rolling_inference_only.py"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/v1_5_stack_smoke"))
    parser.add_argument("--feature-list-source", type=optional_path, default=Path("artifacts/baseline_feature_list.txt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--max-train-wells", type=int, default=50)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--include-pf-features", type=str_to_bool, default=True)
    parser.add_argument("--include-dtw-features", type=str_to_bool, default=True)
    parser.add_argument("--include-dense-features", type=str_to_bool, default=True)
    parser.add_argument("--dtw-radii", type=parse_int_tuple, default=DEFAULT_DTW_RADII)
    parser.add_argument("--beam-params-json", type=str, default="")
    parser.add_argument("--model-families", type=str, default="lightgbm,catboost,xgboost,hgb")
    parser.add_argument(
        "--catboost-variants-json",
        type=str,
        default="",
        help=(
            "Optional CatBoost variants. Accepts JSON list of objects or compact "
            "'lr,depth,l2,seed;lr,depth,l2,seed'. JSON objects may set learning_rate, "
            "depth, l2_leaf_reg, min_data_in_leaf, border_count, seed_offset."
        ),
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--device-type", type=str, default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--hill-iterations", type=int, default=3000)
    parser.add_argument("--hill-step-scale", type=float, default=0.02)
    parser.add_argument("--tune-postprocess", type=str_to_bool, default=True)
    parser.add_argument("--fixed-alpha", type=float, default=None)
    parser.add_argument("--fixed-tau", type=float, default=None)
    parser.add_argument("--fixed-w-pf", type=float, default=None)
    parser.add_argument("--smoothing-window", type=int, default=17)
    parser.add_argument("--smoothing-polyorder", type=int, default=3)
    parser.add_argument("--postprocess-alpha-grid", type=parse_float_tuple, default=(0.99, 1.0, 1.01))
    parser.add_argument("--postprocess-tau-grid", type=parse_float_tuple, default=(0.0, 100.0, 200.0))
    parser.add_argument("--postprocess-w-pf-grid", type=parse_float_tuple, default=(0.0, 0.25))
    parser.add_argument("--smoothing-windows", type=parse_int_tuple, default=(0, 17, 21))
    parser.add_argument("--smoothing-polyorders", type=parse_int_tuple, default=(2, 3))
    parser.add_argument("--max-worst-wells", type=int, default=20)
    parser.add_argument("--feature-cache", type=optional_path, default=None)
    parser.add_argument("--skip-leakage-source-check", type=str_to_bool, default=False)
    args = parser.parse_args()

    return StackSmokeConfig(
        dataset_root=args.dataset_root,
        inference_module=args.inference_module,
        output_root=args.output_root,
        feature_list_source=args.feature_list_source,
        seed=args.seed,
        n_jobs=args.n_jobs,
        n_splits=args.n_splits,
        max_train_wells=args.max_train_wells,
        max_train_rows=args.max_train_rows,
        include_pf_features=args.include_pf_features,
        include_dtw_features=args.include_dtw_features,
        include_dense_features=args.include_dense_features,
        dtw_radii=args.dtw_radii,
        beam_params=parse_beam_params(args.beam_params_json),
        model_families=parse_family_names(args.model_families),
        catboost_variants=parse_catboost_variants(args.catboost_variants_json),
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        device_type=args.device_type,
        ridge_alpha=args.ridge_alpha,
        hill_iterations=args.hill_iterations,
        hill_step_scale=args.hill_step_scale,
        tune_postprocess=args.tune_postprocess,
        fixed_alpha=args.fixed_alpha,
        fixed_tau=args.fixed_tau,
        fixed_w_pf=args.fixed_w_pf,
        smoothing_window=args.smoothing_window,
        smoothing_polyorder=args.smoothing_polyorder,
        postprocess_grid=PostprocessGrid(
            alpha=args.postprocess_alpha_grid,
            tau=args.postprocess_tau_grid,
            w_pf=args.postprocess_w_pf_grid,
            smoothing_windows=args.smoothing_windows,
            smoothing_polyorders=args.smoothing_polyorders,
        ),
        max_worst_wells=args.max_worst_wells,
        feature_cache=args.feature_cache,
        skip_leakage_source_check=args.skip_leakage_source_check,
    )


def parse_catboost_variants(raw: str | None) -> tuple[dict[str, Any], ...] | None:
    if raw is None or raw.strip() == "":
        return None
    if not raw.lstrip().startswith("["):
        variants: list[dict[str, Any]] = []
        for chunk in raw.split(";"):
            if not chunk.strip():
                continue
            parts = [x.strip() for x in chunk.split(",")]
            if len(parts) not in {3, 4}:
                raise argparse.ArgumentTypeError(
                    "Compact CatBoost variants must use 'lr,depth,l2[,seed];...'."
                )
            variant = {
                "learning_rate": float(parts[0]),
                "depth": int(parts[1]),
                "l2_leaf_reg": float(parts[2]),
            }
            if len(parts) == 4:
                variant["seed_offset"] = int(parts[3])
            variants.append(variant)
        if not variants:
            raise argparse.ArgumentTypeError("CatBoost variants cannot be empty.")
        return tuple(variants)
    node = json.loads(raw)
    if not isinstance(node, list) or not node:
        raise argparse.ArgumentTypeError("CatBoost variants must be a non-empty JSON list.")
    variants: list[dict[str, Any]] = []
    allowed = {"learning_rate", "depth", "l2_leaf_reg", "min_data_in_leaf", "border_count", "seed_offset"}
    for item in node:
        if not isinstance(item, dict):
            raise argparse.ArgumentTypeError("Each CatBoost variant must be a JSON object.")
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise argparse.ArgumentTypeError(f"Unknown CatBoost variant keys: {unknown}")
        variant: dict[str, Any] = {}
        if "learning_rate" in item:
            variant["learning_rate"] = float(item["learning_rate"])
        if "depth" in item:
            variant["depth"] = int(item["depth"])
        if "l2_leaf_reg" in item:
            variant["l2_leaf_reg"] = float(item["l2_leaf_reg"])
        if "min_data_in_leaf" in item:
            variant["min_data_in_leaf"] = int(item["min_data_in_leaf"])
        if "border_count" in item:
            variant["border_count"] = int(item["border_count"])
        if "seed_offset" in item:
            variant["seed_offset"] = int(item["seed_offset"])
        variants.append(variant)
    return tuple(variants)


def json_ready_config(cfg: StackSmokeConfig) -> dict[str, Any]:
    payload = asdict(cfg)
    payload["postprocess_grid"] = asdict(cfg.postprocess_grid)
    return payload


def load_or_build_train_features(cfg: StackSmokeConfig, builder: InferenceFeatureBuilder) -> pd.DataFrame:
    if cfg.feature_cache is not None and cfg.feature_cache.exists():
        return pd.read_csv(cfg.feature_cache, low_memory=False)
    df = builder.build_train_features(
        cfg.dataset_root,
        max_train_wells=cfg.max_train_wells,
        max_train_rows=cfg.max_train_rows,
    )
    if cfg.feature_cache is not None:
        cfg.feature_cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cfg.feature_cache, index=False)
    return df


def evaluate_blend(
    train_df: pd.DataFrame,
    pred_delta: np.ndarray,
    cfg: StackSmokeConfig,
) -> tuple[dict[str, Any], np.ndarray]:
    raw_abs = train_df["last_known_tvt"].to_numpy(np.float64) + np.asarray(pred_delta, dtype=np.float64)
    raw_abs_rmse = evaluate_abs_rmse(train_df, raw_abs)

    if cfg.tune_postprocess:
        post_params, smoothing_params, best_sweep = run_postprocess_sweep(
            train_df,
            pred_delta,
            grid=cfg.postprocess_grid,
            fixed_postprocess=None,
            fixed_smoothing=None,
        )
    else:
        post_params = {
            "alpha": float(1.0 if cfg.fixed_alpha is None else cfg.fixed_alpha),
            "tau": float(0.0 if cfg.fixed_tau is None else cfg.fixed_tau),
            "w_pf": float(0.0 if cfg.fixed_w_pf is None else cfg.fixed_w_pf),
        }
        smoothing_params = {"window": int(cfg.smoothing_window), "polyorder": int(cfg.smoothing_polyorder)}
        pred_abs0 = apply_postprocess_delta(train_df, pred_delta, **post_params)
        pred_abs0 = smooth_predictions_by_well(
            train_df,
            pred_abs0,
            window=smoothing_params["window"],
            polyorder=smoothing_params["polyorder"],
        )
        best_sweep = evaluate_abs_rmse(train_df, pred_abs0)

    pred_abs = apply_postprocess_delta(train_df, pred_delta, **post_params)
    pred_abs = smooth_predictions_by_well(
        train_df,
        pred_abs,
        window=smoothing_params["window"],
        polyorder=smoothing_params["polyorder"],
    )
    metrics = {
        "raw_abs_rmse": float(raw_abs_rmse),
        "best_sweep_abs_rmse": float(best_sweep),
        "postprocess_params": post_params,
        "smoothing_params": smoothing_params,
    }
    return metrics, pred_abs


def main() -> None:
    cfg = parse_args()
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    validate_dataset_root(cfg.dataset_root)
    deps = ensure_dependencies(cfg.model_families)

    anti_leakage: dict[str, Any] = {
        "group_kfold_by_well": True,
        "target_columns_forbidden_in_features": True,
    }
    if not cfg.skip_leakage_source_check:
        anti_leakage["eval_target_source_check"] = validate_no_eval_target_feature_leakage_from_source(
            cfg.inference_module
        )

    feature_cfg = FeatureBuildConfig(
        source_module=cfg.inference_module,
        seed=cfg.seed,
        n_jobs=cfg.n_jobs,
        include_pf_features=cfg.include_pf_features,
        include_dtw_features=cfg.include_dtw_features,
        include_dense_features=cfg.include_dense_features,
        dtw_radii=cfg.dtw_radii,
        beam_params=cfg.beam_params,
        numba_cache_dir=cfg.output_root / "numba_cache",
    )
    builder = InferenceFeatureBuilder(feature_cfg)
    train_df = load_or_build_train_features(cfg, builder)
    validate_feature_frame(train_df)

    features, feature_selection = select_feature_columns(
        train_df=train_df,
        feature_list_source=cfg.feature_list_source,
        include_pf_features=cfg.include_pf_features,
        include_dtw_features=cfg.include_dtw_features,
        include_dense_features=cfg.include_dense_features,
    )
    splits = make_groupkfold_splits(train_df, cfg.n_splits)
    anti_leakage["folds"] = [
        {
            "fold": int(i),
            "train_wells": int(train_df.iloc[tr]["well"].nunique()),
            "valid_wells": int(train_df.iloc[va]["well"].nunique()),
            "train_rows": int(len(tr)),
            "valid_rows": int(len(va)),
        }
        for i, (tr, va) in enumerate(splits)
    ]

    families = build_stack_families(
        requested=cfg.model_families,
        n_estimators=cfg.n_estimators,
        seed=cfg.seed,
        device_type=cfg.device_type,
        catboost_variants=cfg.catboost_variants,
    )
    family_oof: dict[str, np.ndarray] = {}
    family_models: dict[str, list[Any]] = {}
    rmse_by_family: dict[str, float] = {}
    fold_logs: list[pd.DataFrame] = []
    model_params: dict[str, Any] = {}

    for family in families:
        oof, models, fold_df = train_stack_family_cv(
            train_df=train_df,
            features=features,
            splits=splits,
            family=family,
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        family_oof[family.name] = oof
        family_models[family.name] = models
        family_rmse = rmse(train_df["target"].to_numpy(np.float64), oof)
        rmse_by_family[family.name] = family_rmse
        fold_logs.append(fold_df)
        model_params[family.name] = {
            "family": family.family,
            "params": family.params,
            "cv_rmse_delta": float(family_rmse),
            "fold_rows": fold_df.to_dict(orient="records"),
        }

    family_order = [family.name for family in families]
    blends = build_blends(
        family_oof,
        rmse_by_family,
        train_df["target"].to_numpy(np.float64),
        family_order=family_order,
        seed=cfg.seed,
        ridge_alpha=cfg.ridge_alpha,
        hill_iterations=cfg.hill_iterations,
        hill_step_scale=cfg.hill_step_scale,
    )

    blend_rows: list[dict[str, Any]] = []
    blend_predictions: dict[str, np.ndarray] = {}
    blend_abs_predictions: dict[str, np.ndarray] = {}
    for blend in blends:
        metrics, pred_abs = evaluate_blend(train_df, blend.pred_delta, cfg)
        delta_score = rmse(train_df["target"].to_numpy(np.float64), blend.pred_delta)
        row = {
            "blend_method": blend.method,
            "delta_rmse": float(delta_score),
            **metrics,
            "weights_json": json.dumps(blend.weights, sort_keys=True),
            "diagnostics_json": json.dumps(blend.diagnostics, sort_keys=True),
        }
        blend_rows.append(row)
        blend_predictions[blend.method] = blend.pred_delta
        blend_abs_predictions[blend.method] = pred_abs

    blend_metrics = pd.DataFrame(blend_rows).sort_values("best_sweep_abs_rmse").reset_index(drop=True)
    best_method = str(blend_metrics.iloc[0]["blend_method"])
    best_delta = blend_predictions[best_method]
    best_abs = blend_abs_predictions[best_method]
    per_well = make_per_well_rmse(train_df, best_abs)

    fold_metrics = pd.concat(fold_logs, ignore_index=True).sort_values(["family", "fold"]).reset_index(drop=True)
    oof_df = train_df[["id", "well", "target", "last_known_tvt", "md_since"]].copy()
    oof_df["true_tvt"] = true_abs_tvt(train_df)
    for name in family_order:
        oof_df[f"oof_{name}"] = family_oof[name]
    for method, delta in blend_predictions.items():
        oof_df[f"blend_delta_{method}"] = delta
    oof_df["best_blend_method"] = best_method
    oof_df["pred_delta"] = best_delta
    oof_df["pred_tvt"] = best_abs
    oof_df["abs_error"] = np.abs(oof_df["pred_tvt"] - oof_df["true_tvt"])

    models_root = cfg.output_root / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    for family_name, models in family_models.items():
        family_dir = models_root / family_name
        family_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, family_dir / "models.pkl")

    fold_metrics.to_csv(cfg.output_root / "v1_5_stack_fold_metrics.csv", index=False)
    blend_metrics.to_csv(cfg.output_root / "v1_5_stack_blend_metrics.csv", index=False)
    per_well.to_csv(cfg.output_root / "v1_5_stack_per_well_rmse.csv", index=False)
    oof_df.to_csv(cfg.output_root / "v1_5_stack_oof_predictions.csv", index=False)

    config_payload = json_ready_config(cfg)
    feature_config = builder.feature_config_dict()
    source_hashes = {
        "inference_module": sha256_file(cfg.inference_module),
        "train_v1_5_stack_py": sha256_file(Path(__file__).resolve()),
        "model_stack_py": sha256_file(Path(__file__).resolve().parent / "rogii_pipeline" / "model_stack.py"),
    }
    metadata = {
        "artifact_spec_version": "2026-05-31-v1.5-stack-smoke",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Local v1.5 model-stack smoke. Not a drop-in v1 Kaggle inference artifact.",
        "preserves_v1_mainline": True,
        "drop_in_for_existing_inference": False,
        "v1_reference_public_lb": 10.392,
        "v1_reference_cv_rmse": 10.5703,
        "model_families_requested": list(cfg.model_families),
        "model_families_trained": family_order,
        "blend_methods": blend_metrics["blend_method"].tolist(),
        "best_blend_method": best_method,
        "best_blend_abs_rmse": float(blend_metrics.iloc[0]["best_sweep_abs_rmse"]),
        "family_delta_rmse": rmse_by_family,
        "feature_count": len(features),
        "feature_selection": feature_selection,
        "n_rows": int(len(train_df)),
        "n_wells": int(train_df["well"].nunique()),
        "fold_count": int(cfg.n_splits),
        "dependency_status": dependency_status(),
        "anti_leakage": anti_leakage,
        "source_refs": [
            "docs/ROGII_LEADERBOARD_FIRST_STRATEGY.md",
            "docs/METHOD_TO_V1_DELTA_MATRIX.md",
            "docs/SUBMISSION_LEDGER.md",
            "public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb",
            "public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb",
        ],
        "config_hash": sha256_json(config_payload),
        "feature_config_hash": sha256_json(feature_config),
        "source_hashes": source_hashes,
        "outputs": {
            "fold_metrics": "v1_5_stack_fold_metrics.csv",
            "blend_metrics": "v1_5_stack_blend_metrics.csv",
            "per_well_rmse": "v1_5_stack_per_well_rmse.csv",
            "oof_predictions": "v1_5_stack_oof_predictions.csv",
            "models_dir": "models/",
        },
    }
    results = {
        "overall": {
            "best_blend_method": best_method,
            "best_blend_abs_rmse": float(blend_metrics.iloc[0]["best_sweep_abs_rmse"]),
            "best_blend_delta_rmse": float(blend_metrics.iloc[0]["delta_rmse"]),
            "n_rows": int(len(train_df)),
            "n_wells": int(train_df["well"].nunique()),
            "feature_count": len(features),
        },
        "family_delta_rmse": rmse_by_family,
        "blend_metrics": blend_metrics.to_dict(orient="records"),
    }

    write_json(cfg.output_root / "v1_5_stack_config.json", config_payload)
    write_json(cfg.output_root / "v1_5_stack_feature_config.json", feature_config)
    write_json(cfg.output_root / "v1_5_stack_model_params.json", model_params)
    write_json(cfg.output_root / "v1_5_stack_metadata.json", metadata)
    write_json(cfg.output_root / "v1_5_stack_results.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
