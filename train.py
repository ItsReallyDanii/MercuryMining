#!/usr/bin/env python
"""Azure/local training entrypoint for ROGII LightGBM artifact generation."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rogii_pipeline.artifacts import (
    export_artifact_contract,
    package_artifact_zip,
    sha256_file,
    sha256_json,
    write_json,
)
from rogii_pipeline.features import DEFAULT_BEAMS, DEFAULT_DTW_RADII, FeatureBuildConfig, InferenceFeatureBuilder
from rogii_pipeline.training import (
    PostprocessGrid,
    apply_postprocess_delta,
    blend_weights_from_rmse,
    build_lgbm_families,
    evaluate_abs_rmse,
    make_groupkfold_splits,
    make_per_well_rmse,
    parse_json_overrides,
    run_postprocess_sweep,
    select_feature_columns,
    smooth_predictions_by_well,
    train_family_cv,
    true_abs_tvt,
)
from rogii_pipeline.validation import (
    validate_dataset_root,
    validate_feature_frame,
    validate_no_eval_target_feature_leakage_from_source,
)


@dataclass(frozen=True)
class TrainConfig:
    dataset_root: Path
    inference_module: Path
    output_root: Path
    artifact_output_root: Path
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
    lgb_learning_rates: tuple[float, ...]
    lgb_seeds: tuple[int, ...]
    lgb_params: dict[str, Any]
    n_estimators: int
    early_stopping_rounds: int
    device_type: str
    fixed_alpha: float | None
    fixed_tau: float | None
    fixed_w_pf: float | None
    smoothing_window: int
    smoothing_polyorder: int
    tune_postprocess: bool
    tune_smoothing: bool
    postprocess_grid: PostprocessGrid
    max_worst_wells: int
    feature_cache: Path | None
    package_name: str
    skip_leakage_source_check: bool
    log_mlflow: bool


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def parse_int_tuple(raw: str) -> tuple[int, ...]:
    values = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    return values


def parse_float_tuple(raw: str) -> tuple[float, ...]:
    values = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one float.")
    return values


def parse_beam_params(raw: str | None) -> tuple[tuple[int, float, float, int, str], ...]:
    if raw is None or raw.strip() == "":
        return DEFAULT_BEAMS
    node = json.loads(raw)
    if not isinstance(node, list):
        raise argparse.ArgumentTypeError("Beam params must be a JSON list.")
    beams: list[tuple[int, float, float, int, str]] = []
    for item in node:
        if isinstance(item, dict):
            beams.append(
                (
                    int(item["beam_size"]),
                    float(item["move_cost"]),
                    float(item["error_scale"]),
                    int(item["smooth_radius"]),
                    str(item["tag"]),
                )
            )
        elif isinstance(item, list | tuple) and len(item) == 5:
            beams.append((int(item[0]), float(item[1]), float(item[2]), int(item[3]), str(item[4])))
        else:
            raise argparse.ArgumentTypeError(f"Invalid beam parameter entry: {item!r}")
    if not beams:
        raise argparse.ArgumentTypeError("Beam params cannot be empty.")
    return tuple(beams)


def optional_path(raw: str) -> Path | None:
    if raw.strip() == "":
        return None
    return Path(raw)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train ROGII LightGBM families and export Kaggle artifacts.")
    parser.add_argument("--dataset-root", type=Path, default=Path("input/rogii-wellbore-geology-prediction"))
    parser.add_argument("--inference-module", type=Path, default=Path("inference/rogii-rolling_inference_only.py"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/azure_training"))
    parser.add_argument("--artifact-output-root", type=Path, default=Path("outputs/azure_training/kaggle_artifacts"))
    parser.add_argument("--feature-list-source", type=optional_path, default=Path("artifacts/baseline_feature_list.txt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--max-train-wells", type=int, default=0)
    parser.add_argument("--max-train-rows", type=int, default=0)

    parser.add_argument("--include-pf-features", type=str_to_bool, default=True)
    parser.add_argument("--include-dtw-features", type=str_to_bool, default=True)
    parser.add_argument("--include-dense-features", type=str_to_bool, default=True)
    parser.add_argument("--dtw-radii", type=parse_int_tuple, default=DEFAULT_DTW_RADII)
    parser.add_argument(
        "--beam-params-json",
        type=str,
        default="",
        help="Optional JSON list of beam params: [beam_size, move_cost, error_scale, smooth_radius, tag].",
    )

    parser.add_argument("--lgb-learning-rates", type=parse_float_tuple, default=(0.025, 0.020, 0.030))
    parser.add_argument("--lgb-seeds", type=parse_int_tuple, default=(42, 7, 123))
    parser.add_argument("--lgb-params-json", type=str, default="")
    parser.add_argument("--n-estimators", type=int, default=8000)
    parser.add_argument("--early-stopping-rounds", type=int, default=300)
    parser.add_argument("--device-type", type=str, default="cpu", choices=["cpu", "gpu"])

    parser.add_argument("--fixed-alpha", type=float, default=None)
    parser.add_argument("--fixed-tau", type=float, default=None)
    parser.add_argument("--fixed-w-pf", type=float, default=None)
    parser.add_argument("--smoothing-window", type=int, default=17)
    parser.add_argument("--smoothing-polyorder", type=int, default=3)
    parser.add_argument("--tune-postprocess", type=str_to_bool, default=True)
    parser.add_argument("--tune-smoothing", type=str_to_bool, default=True)
    parser.add_argument("--postprocess-alpha-grid", type=parse_float_tuple, default=(0.95, 0.99, 1.0, 1.01))
    parser.add_argument("--postprocess-tau-grid", type=parse_float_tuple, default=(0.0, 100.0, 200.0, 300.0))
    parser.add_argument("--postprocess-w-pf-grid", type=parse_float_tuple, default=(0.0, 0.25, 0.5))
    parser.add_argument("--smoothing-windows", type=parse_int_tuple, default=(0, 11, 17, 21))
    parser.add_argument("--smoothing-polyorders", type=parse_int_tuple, default=(2, 3))

    parser.add_argument("--max-worst-wells", type=int, default=20)
    parser.add_argument("--feature-cache", type=optional_path, default=None)
    parser.add_argument("--package-name", type=str, default="kaggle_artifacts_upload.zip")
    parser.add_argument("--skip-leakage-source-check", type=str_to_bool, default=False)
    parser.add_argument("--log-mlflow", type=str_to_bool, default=True)
    args = parser.parse_args()

    return TrainConfig(
        dataset_root=args.dataset_root,
        inference_module=args.inference_module,
        output_root=args.output_root,
        artifact_output_root=args.artifact_output_root,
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
        lgb_learning_rates=args.lgb_learning_rates,
        lgb_seeds=args.lgb_seeds,
        lgb_params=parse_json_overrides(args.lgb_params_json),
        n_estimators=args.n_estimators,
        early_stopping_rounds=args.early_stopping_rounds,
        device_type=args.device_type,
        fixed_alpha=args.fixed_alpha,
        fixed_tau=args.fixed_tau,
        fixed_w_pf=args.fixed_w_pf,
        smoothing_window=args.smoothing_window,
        smoothing_polyorder=args.smoothing_polyorder,
        tune_postprocess=args.tune_postprocess,
        tune_smoothing=args.tune_smoothing,
        postprocess_grid=PostprocessGrid(
            alpha=args.postprocess_alpha_grid,
            tau=args.postprocess_tau_grid,
            w_pf=args.postprocess_w_pf_grid,
            smoothing_windows=args.smoothing_windows,
            smoothing_polyorders=args.smoothing_polyorders,
        ),
        max_worst_wells=args.max_worst_wells,
        feature_cache=args.feature_cache,
        package_name=args.package_name,
        skip_leakage_source_check=args.skip_leakage_source_check,
        log_mlflow=args.log_mlflow,
    )


def config_for_json(cfg: TrainConfig) -> dict[str, Any]:
    payload = asdict(cfg)
    payload["postprocess_grid"] = asdict(cfg.postprocess_grid)
    return payload


def maybe_log_mlflow(metrics: dict[str, Any], cfg: TrainConfig) -> None:
    if not cfg.log_mlflow:
        return
    try:
        import mlflow
    except Exception:
        return
    scalar_keys = [
        "overall_abs_rmse",
        "best_sweep_abs_rmse",
        "feature_count",
        "n_rows",
        "n_wells",
        "worst_well_rmse",
    ]
    for key in scalar_keys:
        value = metrics.get(key)
        if isinstance(value, int | float):
            mlflow.log_metric(key, float(value))
    mlflow.log_params(
        {
            "include_pf_features": cfg.include_pf_features,
            "include_dtw_features": cfg.include_dtw_features,
            "include_dense_features": cfg.include_dense_features,
            "dtw_radii": ",".join(str(x) for x in cfg.dtw_radii),
            "n_splits": cfg.n_splits,
            "n_estimators": cfg.n_estimators,
            "device_type": cfg.device_type,
        }
    )


def load_or_build_train_features(cfg: TrainConfig, builder: InferenceFeatureBuilder) -> pd.DataFrame:
    if cfg.feature_cache is not None and cfg.feature_cache.exists():
        return pd.read_csv(cfg.feature_cache, low_memory=False)

    train_df = builder.build_train_features(
        cfg.dataset_root,
        max_train_wells=cfg.max_train_wells,
        max_train_rows=cfg.max_train_rows,
    )
    if cfg.feature_cache is not None:
        cfg.feature_cache.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(cfg.feature_cache, index=False)
    return train_df


def main() -> None:
    cfg = parse_args()
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    cfg.artifact_output_root.mkdir(parents=True, exist_ok=True)
    validate_dataset_root(cfg.dataset_root)

    source_hashes = {
        "inference_module": sha256_file(cfg.inference_module),
        "train_py": sha256_file(Path(__file__).resolve()),
    }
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

    families = build_lgbm_families(
        learning_rates=cfg.lgb_learning_rates,
        seeds=cfg.lgb_seeds,
        n_estimators=cfg.n_estimators,
        device_type=cfg.device_type,
        params_override=cfg.lgb_params,
    )

    family_oof: dict[str, np.ndarray] = {}
    family_models: dict[str, list[Any]] = {}
    rmse_by_family: dict[str, float] = {}
    fold_logs: list[pd.DataFrame] = []
    model_params: dict[str, Any] = {}

    for family in families:
        oof, models, fold_df = train_family_cv(
            train_df=train_df,
            features=features,
            splits=splits,
            family=family,
            early_stopping_rounds=cfg.early_stopping_rounds,
        )
        family_oof[family.name] = oof
        family_models[family.name] = models
        family_rmse = float(np.sqrt(np.mean((oof - train_df["target"].to_numpy(np.float64)) ** 2)))
        rmse_by_family[family.name] = family_rmse
        fold_logs.append(fold_df)
        model_params[family.name] = {
            "family": "lightgbm",
            "params": family.params,
            "cv_rmse_delta": family_rmse,
            "fold_rows": fold_df.to_dict(orient="records"),
        }

    weights = blend_weights_from_rmse(rmse_by_family)
    blend_delta = np.zeros(len(train_df), dtype=np.float64)
    for name, weight in weights.items():
        blend_delta += family_oof[name] * float(weight)

    fixed_postprocess = None
    if not cfg.tune_postprocess:
        fixed_postprocess = {
            "alpha": float(1.0 if cfg.fixed_alpha is None else cfg.fixed_alpha),
            "tau": float(0.0 if cfg.fixed_tau is None else cfg.fixed_tau),
            "w_pf": float(0.0 if cfg.fixed_w_pf is None else cfg.fixed_w_pf),
        }
    elif cfg.fixed_alpha is not None and cfg.fixed_tau is not None and cfg.fixed_w_pf is not None:
        fixed_postprocess = {"alpha": cfg.fixed_alpha, "tau": cfg.fixed_tau, "w_pf": cfg.fixed_w_pf}

    fixed_smoothing = None
    if not cfg.tune_smoothing:
        fixed_smoothing = {"window": int(cfg.smoothing_window), "polyorder": int(cfg.smoothing_polyorder)}

    post_params, smoothing_params, best_sweep_abs_rmse = run_postprocess_sweep(
        train_df,
        blend_delta,
        grid=cfg.postprocess_grid,
        fixed_postprocess=fixed_postprocess,
        fixed_smoothing=fixed_smoothing,
    )
    pred_abs = apply_postprocess_delta(train_df, blend_delta, **post_params)
    pred_abs = smooth_predictions_by_well(
        train_df,
        pred_abs,
        window=smoothing_params["window"],
        polyorder=smoothing_params["polyorder"],
    )
    overall_abs_rmse = evaluate_abs_rmse(train_df, pred_abs)
    per_well = make_per_well_rmse(train_df, pred_abs)
    worst_wells = per_well.head(cfg.max_worst_wells).to_dict(orient="records")
    fold_rmse = pd.concat(fold_logs, ignore_index=True).sort_values(["family", "fold"]).reset_index(drop=True)

    oof_df = train_df[["id", "well", "target", "last_known_tvt", "md_since"]].copy()
    oof_df["true_tvt"] = true_abs_tvt(train_df)
    oof_df["pred_delta"] = blend_delta
    oof_df["pred_tvt"] = pred_abs
    oof_df["abs_error"] = np.abs(oof_df["pred_tvt"] - oof_df["true_tvt"])

    fold_rmse.to_csv(cfg.output_root / "fold_rmse.csv", index=False)
    per_well.to_csv(cfg.output_root / "per_well_rmse.csv", index=False)
    oof_df.to_csv(cfg.output_root / "oof_predictions.csv", index=False)
    pd.DataFrame(
        [{"overall_abs_rmse": overall_abs_rmse, "best_sweep_abs_rmse": best_sweep_abs_rmse}]
    ).to_csv(cfg.output_root / "overall_rmse.csv", index=False)

    optuna_params = {"all": post_params}
    training_config = config_for_json(cfg)
    feature_config = builder.feature_config_dict()
    compatibility = {
        "required_files": [
            "feature_list.txt",
            "blend_weights.json",
            "model_params.json",
            "optuna_params.json",
            "run_metrics.json",
            "models/lightgbm-*/models.pkl",
        ],
        "drop_in_for_existing_notebook": cfg.dtw_radii == DEFAULT_DTW_RADII and cfg.beam_params == DEFAULT_BEAMS,
        "note": "Default DTW radii and beam params preserve the existing notebook feature names.",
    }
    if not compatibility["drop_in_for_existing_notebook"]:
        compatibility["note"] = (
            "Non-default DTW radii or beam params require matching feature-builder settings during Kaggle inference."
        )

    run_metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "overall_abs_rmse": overall_abs_rmse,
        "best_sweep_abs_rmse": best_sweep_abs_rmse,
        "family_delta_rmse": rmse_by_family,
        "blend_weights": weights,
        "postprocess_params": post_params,
        "optuna_params": optuna_params,
        "smoothing_params": smoothing_params,
        "feature_count": len(features),
        "feature_selection": feature_selection,
        "n_rows": int(len(train_df)),
        "n_wells": int(train_df["well"].nunique()),
        "fold_count": int(cfg.n_splits),
        "worst_well_rmse": float(per_well["rmse"].iloc[0]),
        "worst_wells": worst_wells,
        "anti_leakage": anti_leakage,
        "training_config_hash": sha256_json(training_config),
        "feature_config_hash": sha256_json(feature_config),
        "source_hashes": source_hashes,
        "compatibility": compatibility,
    }
    inference_diagnostics = {
        "purpose": "Training-time diagnostics for the Kaggle artifact package.",
        "artifact_root": str(cfg.artifact_output_root),
        "dataset_root": str(cfg.dataset_root),
        "feature_count": len(features),
        "model_families": list(weights.keys()),
        "blend_weights": weights,
        "postprocess_source": "optuna_params.json",
        "smoothing_params": smoothing_params,
        "anti_leakage": anti_leakage,
        "compatibility": compatibility,
    }

    manifest = export_artifact_contract(
        artifact_root=cfg.artifact_output_root,
        feature_list=features,
        blend_weights=weights,
        model_params=model_params,
        optuna_params=optuna_params,
        family_models=family_models,
        run_metrics=run_metrics,
        inference_diagnostics=inference_diagnostics,
        feature_config=feature_config,
        source_hashes=source_hashes,
    )
    package_info = package_artifact_zip(cfg.artifact_output_root, cfg.output_root / cfg.package_name)
    run_metrics_for_output = dict(run_metrics)
    run_metrics_for_output["artifact_manifest_sha256"] = sha256_file(cfg.artifact_output_root / "artifact_manifest.json")
    run_metrics_for_output["artifact_manifest"] = manifest
    run_metrics_for_output["package"] = package_info

    write_json(cfg.output_root / "run_metrics.json", run_metrics_for_output)
    write_json(cfg.output_root / "inference_diagnostics.json", inference_diagnostics)
    write_json(cfg.output_root / "training_config.json", training_config)
    write_json(cfg.output_root / "packaging.json", package_info)

    # Azure ML outputs are directories; keep a copy of the zip adjacent to the artifact folder as well.
    artifact_zip_copy = cfg.artifact_output_root.parent / cfg.package_name
    if artifact_zip_copy.resolve() != (cfg.output_root / cfg.package_name).resolve():
        shutil.copy2(cfg.output_root / cfg.package_name, artifact_zip_copy)

    maybe_log_mlflow(run_metrics, cfg)
    print(json.dumps(run_metrics_for_output, indent=2, default=str))


if __name__ == "__main__":
    main()
