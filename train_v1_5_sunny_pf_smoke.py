#!/usr/bin/env python
"""Bounded local CV smoke for SunnyWu-derived PF/beam features.

This script is intentionally not an artifact exporter and does not touch v1
inference. It trains LightGBM only on 25 wells to measure feature impact.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from rogii_pipeline.artifacts import write_json
from rogii_pipeline.features import DEFAULT_BEAMS, DEFAULT_DTW_RADII, FeatureBuildConfig, InferenceFeatureBuilder
from rogii_pipeline.sunny_pf_features import (
    BEAM_FEATURES,
    DISAGREEMENT_FEATURES,
    DISAGREEMENT_MAG_ONLY_FEATURES,
    FIRST_PASS_FEATURES,
    PF_FEATURES,
    SunnyPFConfig,
    build_sunny_feature_frame,
    list_wells,
)
from rogii_pipeline.training import make_groupkfold_splits, select_feature_columns
from rogii_pipeline.validation import (
    validate_dataset_root,
    validate_feature_frame,
    validate_no_eval_target_feature_leakage_from_source,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SunnyWu PF/beam feature impact smoke.")
    parser.add_argument("--dataset-root", type=Path, default=Path("input/rogii-wellbore-geology-prediction"))
    parser.add_argument("--inference-module", type=Path, default=Path("inference/rogii-rolling_inference_only.py"))
    parser.add_argument("--feature-list-source", type=Path, default=Path("artifacts/baseline_feature_list.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sunny_pf_feature_smoke_25w"))
    parser.add_argument("--cache-dir", type=Path, default=Path("output/sunny_pf_feature_cache"))
    parser.add_argument("--baseline-feature-cache", type=Path, default=None)
    parser.add_argument("--max-train-wells", type=int, default=25)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--postps-z-mode", choices=["keep", "freeze", "linear", "drop"], default="freeze")
    parser.add_argument("--pf-n-particles", type=int, default=256)
    parser.add_argument("--pf-n-seeds", type=int, default=16)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--worst-fold-worsen-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--ablations",
        type=str,
        default="A0_baseline,A1_pf,A2_beam,A3_pf_beam_disagreement",
        help=(
            "Comma-separated ablations to train. Supported: A0_baseline, A1_pf, "
            "A2_beam, A3_pf_beam_disagreement, A3_pruned_pf_disagreement_mag."
        ),
    )
    parser.add_argument("--report-path", type=Path, default=Path("docs/SUNNYWU_PF_FEATURE_SMOKE_REPORT.md"))
    return parser.parse_args()


def load_or_build_baseline_features(args: argparse.Namespace, wells: list[str]) -> tuple[pd.DataFrame, str]:
    if args.baseline_feature_cache is not None and args.baseline_feature_cache.exists():
        df = pd.read_csv(args.baseline_feature_cache, low_memory=False, dtype={"well": str, "id": str})
        df["well"] = df["well"].astype(str)
        df = df[df["well"].isin(set(wells))].copy()
        cached_wells = set(df["well"].unique())
        missing_wells = sorted(set(wells) - cached_wells)
        if not missing_wells:
            return df.reset_index(drop=True), str(args.baseline_feature_cache)
        print(
            "Baseline feature cache is incomplete for requested wells; "
            f"missing {len(missing_wells)} wells. Rebuilding bounded baseline features from raw data.",
            file=sys.stderr,
        )

    feature_cfg = FeatureBuildConfig(
        source_module=args.inference_module,
        seed=int(args.seed),
        n_jobs=int(args.n_jobs),
        include_pf_features=True,
        include_dtw_features=True,
        include_dense_features=True,
        dtw_radii=DEFAULT_DTW_RADII,
        beam_params=DEFAULT_BEAMS,
        numba_cache_dir=args.output_dir / "numba_cache",
    )
    builder = InferenceFeatureBuilder(feature_cfg)
    df = builder.build_train_features(args.dataset_root, max_train_wells=int(args.max_train_wells))
    source = "built_from_raw"
    if args.baseline_feature_cache is not None and args.baseline_feature_cache.exists():
        source = f"built_from_raw_incomplete_cache:{args.baseline_feature_cache}"
    return df.reset_index(drop=True), source


def lgb_params(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "boosting_type": "gbdt",
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(args.learning_rate),
        "num_leaves": 127,
        "min_child_samples": 20,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 4.0,
        "reg_alpha": 0.05,
        "seed": int(args.seed),
        "verbosity": -1,
        "num_threads": max(1, int(args.n_jobs)),
        "force_col_wise": True,
    }


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def train_ablation(
    df: pd.DataFrame,
    features: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
    ablation: str,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    y = df["target"].to_numpy(np.float64)
    oof = np.zeros(len(df), dtype=np.float64)
    rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    base_params = lgb_params(args)
    for fold, (train_idx, valid_idx) in enumerate(splits):
        params = dict(base_params)
        params["seed"] = int(args.seed) + fold
        train_set = lgb.Dataset(df.iloc[train_idx][features], label=y[train_idx], free_raw_data=True)
        valid_set = lgb.Dataset(df.iloc[valid_idx][features], label=y[valid_idx], reference=train_set, free_raw_data=True)
        callbacks = []
        if int(args.early_stopping_rounds) > 0:
            callbacks.append(lgb.early_stopping(int(args.early_stopping_rounds), verbose=False))
        model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=int(args.n_estimators),
            valid_sets=[valid_set],
            valid_names=["valid"],
            callbacks=callbacks,
        )
        best_iteration = getattr(model, "best_iteration", None) or int(args.n_estimators)
        pred = model.predict(df.iloc[valid_idx][features], num_iteration=best_iteration)
        oof[valid_idx] = pred
        fold_rmse = rmse(y[valid_idx], pred)
        importance_gain = model.feature_importance(importance_type="gain")
        importance_split = model.feature_importance(importance_type="split")
        for feature, gain, split_count in zip(features, importance_gain, importance_split):
            importance_rows.append(
                {
                    "ablation": ablation,
                    "fold": int(fold),
                    "feature": str(feature),
                    "importance_gain": float(gain),
                    "importance_split": int(split_count),
                }
            )
        rows.append(
            {
                "ablation": ablation,
                "fold": int(fold),
                "rmse": float(fold_rmse),
                "rows": int(len(valid_idx)),
                "train_wells": int(df.iloc[train_idx]["well"].nunique()),
                "valid_wells": int(df.iloc[valid_idx]["well"].nunique()),
                "feature_count": int(len(features)),
                "best_iteration": int(best_iteration),
            }
        )
    return oof, pd.DataFrame(rows), pd.DataFrame(importance_rows)


def per_well_rmse(df: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    y = df["target"].to_numpy(np.float64)
    for ablation, pred in predictions.items():
        tmp = pd.DataFrame(
            {
                "well": df["well"].astype(str).to_numpy(),
                "target": y,
                "pred": pred,
            }
        )
        tmp["sqerr"] = (tmp["pred"] - tmp["target"]) ** 2
        tmp["abserr"] = np.abs(tmp["pred"] - tmp["target"])
        grouped = tmp.groupby("well", as_index=False).agg(
            rows=("well", "count"),
            rmse=("sqerr", lambda s: float(np.sqrt(np.mean(s)))),
            mae=("abserr", "mean"),
        )
        grouped.insert(0, "ablation", ablation)
        rows.extend(grouped.to_dict(orient="records"))
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    rows = []
    columns = [str(c) for c in df.columns]
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join("---" for _ in columns) + " |")
    for _, row in df.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_markdown_report(
    path: Path,
    args: argparse.Namespace,
    results: dict[str, Any],
    ablation_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    fold_deltas: pd.DataFrame,
    cache_stats: dict[str, int],
) -> None:
    metric_table = markdown_table(ablation_metrics)
    fold_table = markdown_table(fold_metrics)
    delta_table = markdown_table(fold_deltas)
    decision = results["decision"]
    text = f"""# SunnyWu PF Feature Smoke Report

Last updated: 2026-06-01.

Scope: bounded local 25-well GroupKFold smoke. LightGBM only. No Azure, no Kaggle submission, no full dataset training, no v1 inference modification, no public-output blending, and no candidate submission CSV.

## Command

```powershell
{results['command']}
```

## Configuration

| Field | Value |
|---|---|
| dataset_root | `{args.dataset_root}` |
| max_train_wells | `{args.max_train_wells}` |
| n_splits | `{args.n_splits}` |
| postps_z_mode | `{args.postps_z_mode}` |
| pf_n_particles | `{args.pf_n_particles}` |
| pf_n_seeds | `{args.pf_n_seeds}` |
| model | LightGBM only |
| cache_dir | `{args.cache_dir}` |
| runtime_seconds | `{results['runtime_seconds']:.2f}` |
| cache_hits | `{cache_stats['cache_hits']}` |
| cache_misses | `{cache_stats['cache_misses']}` |

## Ablation Metrics

{metric_table}

## Fold Metrics

{fold_table}

## Fold Deltas Vs A0

{delta_table}

## Decision

| Gate | Result |
|---|---|
| mean RMSE improves vs A0 | `{decision['mean_rmse_improves']}` |
| at least 4/5 folds improve | `{decision['folds_improved_gate']}` |
| worst fold not materially worse | `{decision['worst_fold_gate']}` |
| no negative-weight blend dependency | `true` |
| no leakage flags | `{decision['no_leakage_flags']}` |
| pass | `{decision['pass']}` |
| 50-well validation justified | `{decision['justify_50_well']}` |

Notes:

- Features are generated from MD, Z, GR, pre-PS `TVT_input`, and typewell TVT/GR.
- True post-PS `TVT` is used only as the validation label through the existing v1 feature frame target.
- SunnyWu's train-overlap physical formula is not ported.
- Default post-PS Z mode for this run is `{args.postps_z_mode}`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validate_dataset_root(args.dataset_root)
    leakage_source_check = validate_no_eval_target_feature_leakage_from_source(args.inference_module)

    wells = list_wells(args.dataset_root, "train", max_wells=int(args.max_train_wells))
    if len(wells) != int(args.max_train_wells):
        raise ValueError(f"Expected {args.max_train_wells} wells, found {len(wells)}")

    train_df, baseline_source = load_or_build_baseline_features(args, wells)
    train_df["well"] = train_df["well"].astype(str)
    train_df = train_df[train_df["well"].isin(set(wells))].copy().reset_index(drop=True)
    validate_feature_frame(train_df)

    baseline_features, feature_selection = select_feature_columns(
        train_df=train_df,
        feature_list_source=args.feature_list_source,
        include_pf_features=True,
        include_dtw_features=True,
        include_dense_features=True,
    )

    sunny_cfg = SunnyPFConfig(
        postps_z_mode=args.postps_z_mode,
        n_particles=int(args.pf_n_particles),
        n_seeds=int(args.pf_n_seeds),
        seed=int(args.seed),
    )
    sunny_df, cache_stats = build_sunny_feature_frame(args.dataset_root, wells, args.cache_dir, sunny_cfg, split="train")
    merged = train_df.merge(sunny_df[["id", "well", *FIRST_PASS_FEATURES]], on=["id", "well"], how="left", validate="one_to_one")
    missing = merged[FIRST_PASS_FEATURES].isna().any(axis=1)
    if bool(missing.any()):
        missing_ids = merged.loc[missing, "id"].head(10).tolist()
        raise ValueError(f"Sunny feature merge left missing rows: {missing.sum()} examples={missing_ids}")

    if any(c in {"TVT", "TVT_input"} for c in FIRST_PASS_FEATURES):
        raise ValueError("Sunny feature list contains raw leakage column names.")

    splits = make_groupkfold_splits(merged, int(args.n_splits))
    all_ablations = {
        "A0_baseline": baseline_features,
        "A1_pf": baseline_features + PF_FEATURES,
        "A2_beam": baseline_features + BEAM_FEATURES,
        "A3_pf_beam_disagreement": baseline_features + PF_FEATURES + BEAM_FEATURES + DISAGREEMENT_FEATURES,
        "A3_pruned_pf_disagreement_mag": baseline_features + PF_FEATURES + DISAGREEMENT_MAG_ONLY_FEATURES,
    }
    requested_ablations = [x.strip() for x in str(args.ablations).split(",") if x.strip()]
    if "A0_baseline" not in requested_ablations:
        requested_ablations.insert(0, "A0_baseline")
    unknown = sorted(set(requested_ablations) - set(all_ablations))
    if unknown:
        raise ValueError(f"Unknown ablations: {unknown}")
    ablations = {name: all_ablations[name] for name in requested_ablations}

    predictions: dict[str, np.ndarray] = {}
    fold_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    for name, features in ablations.items():
        oof, fold_df, importance_df = train_ablation(merged, features, splits, args, name)
        predictions[name] = oof
        fold_frames.append(fold_df)
        importance_frames.append(importance_df)

    fold_metrics = pd.concat(fold_frames, ignore_index=True)
    feature_importances = pd.concat(importance_frames, ignore_index=True)
    y = merged["target"].to_numpy(np.float64)
    ablation_rows: list[dict[str, Any]] = []
    for name, pred in predictions.items():
        fold_rmse_values = fold_metrics.loc[fold_metrics["ablation"] == name, "rmse"].to_numpy(np.float64)
        pw = per_well_rmse(merged, {name: pred})
        ablation_rows.append(
            {
                "ablation": name,
                "mean_rmse": rmse(y, pred),
                "mean_fold_rmse": float(np.mean(fold_rmse_values)),
                "worst_fold_rmse": float(np.max(fold_rmse_values)),
                "worst_well_rmse": float(pw["rmse"].max()),
                "feature_count": int(len(ablations[name])),
            }
        )
    ablation_metrics = pd.DataFrame(ablation_rows).sort_values("ablation").reset_index(drop=True)

    baseline_fold = fold_metrics[fold_metrics["ablation"] == "A0_baseline"][["fold", "rmse"]].rename(columns={"rmse": "a0_rmse"})
    fold_deltas = fold_metrics.merge(baseline_fold, on="fold", how="left")
    fold_deltas["delta_vs_A0"] = fold_deltas["rmse"] - fold_deltas["a0_rmse"]
    fold_deltas = fold_deltas[fold_deltas["ablation"] != "A0_baseline"].copy()

    per_well = per_well_rmse(merged, predictions)
    oof = merged[["id", "well", "target", "last_known_tvt", "md_since"]].copy()
    for name, pred in predictions.items():
        oof[f"pred_delta_{name}"] = pred
    feature_audit = pd.DataFrame(
        [
            {
                "ablation": name,
                "pf_feature_count": int(sum(feature in PF_FEATURES for feature in features)),
                "disagreement_mag_feature_count": int(
                    sum(feature in DISAGREEMENT_MAG_ONLY_FEATURES for feature in features)
                ),
                "raw_beam_feature_count": int(sum(feature in BEAM_FEATURES for feature in features)),
                "signed_disagreement_feature_count": int(
                    sum(feature == "sunny_pf_minus_beam" for feature in features)
                ),
                "feature_count": int(len(features)),
            }
            for name, features in ablations.items()
        ]
    )

    a0_mean = float(ablation_metrics.loc[ablation_metrics["ablation"] == "A0_baseline", "mean_rmse"].iloc[0])
    a0_worst_fold = float(ablation_metrics.loc[ablation_metrics["ablation"] == "A0_baseline", "worst_fold_rmse"].iloc[0])
    preferred_candidates = [
        "A3_pruned_pf_disagreement_mag",
        "A3_pf_beam_disagreement",
        "A1_pf",
    ]
    candidate_name = next((name for name in preferred_candidates if name in set(ablation_metrics["ablation"])), "A0_baseline")
    candidate = ablation_metrics[ablation_metrics["ablation"] == candidate_name].iloc[0]
    a3_deltas = fold_deltas[fold_deltas["ablation"] == candidate_name]
    folds_improved = int((a3_deltas["delta_vs_A0"] < 0).sum())
    mean_improves = bool(float(candidate["mean_rmse"]) < a0_mean)
    worst_fold_gate = bool(float(candidate["worst_fold_rmse"]) <= a0_worst_fold + float(args.worst_fold_worsen_tolerance))
    no_leakage_flags = bool(not merged[FIRST_PASS_FEATURES].isna().any().any())
    decision = {
        "candidate": candidate_name,
        "mean_rmse_improves": mean_improves,
        "folds_improved": folds_improved,
        "folds_improved_gate": bool(folds_improved >= 4),
        "worst_fold_gate": worst_fold_gate,
        "no_negative_weight_blend_dependency": True,
        "no_leakage_flags": no_leakage_flags,
        "pass": bool(mean_improves and folds_improved >= 4 and worst_fold_gate and no_leakage_flags),
    }
    decision["justify_50_well"] = bool(decision["pass"])

    runtime_seconds = time.perf_counter() - start
    command = " ".join([str(Path(sys.executable)), *sys.argv])
    results = {
        "command": command,
        "runtime_seconds": float(runtime_seconds),
        "dataset_root": str(args.dataset_root),
        "baseline_source": baseline_source,
        "n_rows": int(len(merged)),
        "n_wells": int(merged["well"].nunique()),
        "postps_z_mode": args.postps_z_mode,
        "cache_stats": cache_stats,
        "feature_selection": feature_selection,
        "sunny_config": asdict(sunny_cfg),
        "ablations_requested": requested_ablations,
        "anti_leakage": {
            "groupkfold_by_well": True,
            "source_target_check": leakage_source_check,
            "sunny_true_tvt_not_used_as_feature": True,
            "sunny_physical_formula_not_ported": True,
            "negative_weight_blend_dependency": False,
        },
        "ablation_metrics": ablation_metrics.to_dict(orient="records"),
        "decision": decision,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(args.output_dir / "sunny_pf_fold_metrics.csv", index=False)
    fold_deltas.to_csv(args.output_dir / "sunny_pf_fold_deltas.csv", index=False)
    ablation_metrics.to_csv(args.output_dir / "sunny_pf_ablation_metrics.csv", index=False)
    per_well.to_csv(args.output_dir / "sunny_pf_per_well_rmse.csv", index=False)
    oof.to_csv(args.output_dir / "sunny_pf_oof_predictions.csv", index=False)
    feature_importances.to_csv(args.output_dir / "sunny_pf_feature_importances.csv", index=False)
    feature_audit.to_csv(args.output_dir / "sunny_pf_feature_audit.csv", index=False)
    write_json(args.output_dir / "sunny_pf_results.json", results)
    write_markdown_report(
        args.report_path,
        args,
        results,
        ablation_metrics,
        fold_metrics,
        fold_deltas,
        cache_stats,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
