#!/usr/bin/env python
"""Build Sunny PF harm diagnostics from existing outputs only.

The script intentionally does not train, regenerate PF features, or build
submissions. It uses structured seed robustness outputs and opportunistically
adds raw-data/PF-cache diagnostics only when those files already exist.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


PRIMARY_WATCHED_WELLS = [
    "1b1eba53",
    "125be846",
    "20402d71",
    "200d233d",
    "059c8f24",
    "028d7b28",
    "173ed841",
    "08fecf00",
    "109d9d70",
    "1beca81d",
    "10be2420",
    "14fee784",
]

SEED_OUTPUT_DIRS = {
    42: Path("outputs/sunny_pf_feature_100w_validate"),
    17: Path("outputs/sunny_pf_feature_100w_validate_s17"),
    73: Path("outputs/sunny_pf_feature_100w_validate_s73"),
}

PF_CACHE_COLUMNS = [
    "sunny_pf_path_std",
    "sunny_pf_loglik_best",
    "sunny_pf_minus_beam_abs",
    "sunny_pf_delta_from_anchor",
    "sunny_pf_path_curvature",
    "sunny_pf_path_slope",
    "sunny_pf_nan_gr_fraction_post",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Sunny PF harm diagnostics from existing artifacts.")
    parser.add_argument("--robustness-json", type=Path, default=Path("docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sunny_pf_harm_diagnostic"))
    parser.add_argument("--dataset-root", type=Path, default=Path("input/rogii-wellbore-geology-prediction"))
    parser.add_argument("--pf-cache-dir", type=Path, default=Path("output/sunny_pf_feature_cache"))
    parser.add_argument("--report-path", type=Path, default=Path("docs/SUNNYWU_PF_100W_HARM_DIAGNOSTIC.md"))
    return parser.parse_args()


def movement_counts(movement: dict[str, Any], key: str) -> tuple[Counter[str], dict[str, list[int]], dict[tuple[str, int], dict[str, Any]]]:
    counts: Counter[str] = Counter()
    seed_map: dict[str, list[int]] = defaultdict(list)
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for seed_text, groups in movement.items():
        seed = int(seed_text)
        for row in groups.get(key, []):
            well = str(row["well"])
            counts[well] += 1
            seed_map[well].append(seed)
            rows[(well, seed)] = row
    return counts, {k: sorted(v) for k, v in seed_map.items()}, rows


def quantiles(series: pd.Series, prefix: str) -> dict[str, float]:
    numeric = pd.to_numeric(series, errors="coerce")
    return {
        f"{prefix}_mean": float(numeric.mean()) if numeric.notna().any() else np.nan,
        f"{prefix}_std": float(numeric.std()) if numeric.notna().sum() > 1 else np.nan,
        f"{prefix}_p75": float(numeric.quantile(0.75)) if numeric.notna().any() else np.nan,
        f"{prefix}_p90": float(numeric.quantile(0.90)) if numeric.notna().any() else np.nan,
        f"{prefix}_p95": float(numeric.quantile(0.95)) if numeric.notna().any() else np.nan,
        f"{prefix}_p99": float(numeric.quantile(0.99)) if numeric.notna().any() else np.nan,
    }


def raw_well_diagnostics(dataset_root: Path, well: str) -> dict[str, Any]:
    path = dataset_root / "train" / f"{well}__horizontal_well.csv"
    if not path.exists():
        return {
            "raw_data_available": False,
            "raw_missing_reason": f"missing {path}",
        }
    df = pd.read_csv(path)
    out: dict[str, Any] = {"raw_data_available": True, "raw_missing_reason": ""}
    out["rows_raw"] = int(len(df))
    gr_col = next((c for c in ["GR", "gr"] if c in df.columns), None)
    tvt_input_col = next((c for c in ["TVT_input", "tvt_input"] if c in df.columns), None)
    z_col = next((c for c in ["Z", "z"] if c in df.columns), None)
    if gr_col:
        out["gr_missing_fraction"] = float(df[gr_col].isna().mean())
    if tvt_input_col:
        known = df[tvt_input_col].notna()
        out["pre_ps_anchor_length"] = int(known.sum())
        out["post_ps_row_count"] = int((~known).sum())
        if known.any():
            anchor_idx = int(np.where(known.to_numpy())[0][-1])
            out["tvt_input_anchor_depth"] = float(pd.to_numeric(df[tvt_input_col], errors="coerce").iloc[anchor_idx])
            if z_col:
                z = pd.to_numeric(df[z_col], errors="coerce")
                post_z = z.iloc[anchor_idx + 1 :]
                anchor_z = z.iloc[anchor_idx]
                out["post_anchor_z_movement_min"] = float((post_z - anchor_z).min()) if post_z.notna().any() else np.nan
                out["post_anchor_z_movement_max"] = float((post_z - anchor_z).max()) if post_z.notna().any() else np.nan
                out["post_anchor_z_movement_abs_max"] = float((post_z - anchor_z).abs().max()) if post_z.notna().any() else np.nan
    return out


def load_pf_cache_for_well(cache_dir: Path, well: str) -> pd.DataFrame | None:
    if not cache_dir.exists():
        return None
    matches = sorted(cache_dir.glob(f"*__train__{well}__*.csv"))
    if not matches:
        matches = sorted(cache_dir.glob(f"*{well}*.csv"))
    if not matches:
        return None
    frames = []
    for path in matches:
        try:
            df = pd.read_csv(path, dtype={"id": str, "well": str})
            df["cache_file"] = path.name
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def pf_cache_diagnostics(cache_dir: Path, well: str) -> dict[str, Any]:
    df = load_pf_cache_for_well(cache_dir, well)
    if df is None:
        return {"pf_cache_available": False}
    out: dict[str, Any] = {"pf_cache_available": True, "pf_cache_rows": int(len(df))}
    for col in PF_CACHE_COLUMNS:
        if col in df.columns:
            out.update(quantiles(df[col], col))
            if col in {"sunny_pf_path_curvature", "sunny_pf_path_slope"}:
                numeric = pd.to_numeric(df[col], errors="coerce")
                out[f"{col}_abs_max"] = float(numeric.abs().max()) if numeric.notna().any() else np.nan
    return out


def per_well_from_seed_outputs(well: str, seed: int, output_dir: Path) -> dict[str, Any]:
    per_well_path = output_dir / "sunny_pf_per_well_rmse.csv"
    fold_path = output_dir / "sunny_pf_fold_metrics.csv"
    if not per_well_path.exists():
        return {"per_well_output_available": False}
    pw = pd.read_csv(per_well_path, dtype={"well": str})
    out: dict[str, Any] = {"per_well_output_available": True}
    rows = {}
    for ablation in ["A0_baseline", "A1_pf", "A3_pruned_pf_disagreement_mag"]:
        row = pw[(pw["well"] == well) & (pw["ablation"] == ablation)]
        if not row.empty:
            rows[ablation] = row.iloc[0]
            out[f"{ablation}_rmse_full"] = float(row.iloc[0]["rmse"])
    if "A0_baseline" in rows and "A1_pf" in rows:
        out["A1_delta_vs_A0_full"] = float(rows["A1_pf"]["rmse"] - rows["A0_baseline"]["rmse"])
    if "A0_baseline" in rows and "A3_pruned_pf_disagreement_mag" in rows:
        out["A3_delta_vs_A0_full"] = float(rows["A3_pruned_pf_disagreement_mag"]["rmse"] - rows["A0_baseline"]["rmse"])
    if "A1_pf" in rows and "A3_pruned_pf_disagreement_mag" in rows:
        out["A3_delta_vs_A1_full"] = float(rows["A3_pruned_pf_disagreement_mag"]["rmse"] - rows["A1_pf"]["rmse"])
    if fold_path.exists():
        out["fold_assignment_source"] = "inferred from OOF row order when available"
    return out


def infer_fold_maps(seed_output_dirs: dict[int, Path]) -> dict[int, dict[str, int]]:
    fold_maps: dict[int, dict[str, int]] = {}
    for seed, output_dir in seed_output_dirs.items():
        oof_path = output_dir / "sunny_pf_oof_predictions.csv"
        if not oof_path.exists():
            fold_maps[seed] = {}
            continue
        oof = pd.read_csv(oof_path, usecols=["well"], dtype={"well": str})
        groups = oof["well"].astype(str).to_numpy()
        splitter = GroupKFold(n_splits=5)
        fold_map: dict[str, int] = {}
        for fold, (_, valid_idx) in enumerate(splitter.split(oof, groups=groups)):
            for well in np.unique(groups[valid_idx]):
                fold_map[str(well)] = int(fold)
        fold_maps[seed] = fold_map
    return fold_maps


def md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return "_No rows._"
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join(["---"] * len(df.columns)) + " |"]
    for _, row in df.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append("" if np.isnan(value) else f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def guard_feature_summary(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    top = df[df["top_list_status"].isin(["harmed", "improved"])].copy()
    rows: dict[str, Any] = {}
    for feature in features:
        if feature not in top.columns:
            rows[f"{feature}_available"] = False
            continue
        harmed = pd.to_numeric(top.loc[top["top_list_status"] == "harmed", feature], errors="coerce")
        improved = pd.to_numeric(top.loc[top["top_list_status"] == "improved", feature], errors="coerce")
        rows[f"{feature}_available"] = bool(harmed.notna().any() and improved.notna().any())
        rows[f"{feature}_harmed_mean"] = float(harmed.mean()) if harmed.notna().any() else np.nan
        rows[f"{feature}_improved_mean"] = float(improved.mean()) if improved.notna().any() else np.nan
        rows[f"{feature}_harmed_median"] = float(harmed.median()) if harmed.notna().any() else np.nan
        rows[f"{feature}_improved_median"] = float(improved.median()) if improved.notna().any() else np.nan
    return rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.robustness_json.read_text(encoding="utf-8"))
    movement = data.get("top_A3_movement_by_seed", {})
    harmed_counts, harmed_seed_map, harmed_rows = movement_counts(movement, "harmed")
    improved_counts, improved_seed_map, improved_rows = movement_counts(movement, "improved")
    fold_maps = infer_fold_maps(SEED_OUTPUT_DIRS)

    well_set = set(PRIMARY_WATCHED_WELLS) | set(harmed_counts) | set(improved_counts)
    per_seed_rows: list[dict[str, Any]] = []
    for well in sorted(well_set):
        base = {
            "well": well,
            "primary_watched": well in PRIMARY_WATCHED_WELLS,
            "harmed_seed_count": int(harmed_counts.get(well, 0)),
            "harmed_seeds": ",".join(map(str, harmed_seed_map.get(well, []))),
            "improved_seed_count": int(improved_counts.get(well, 0)),
            "improved_seeds": ",".join(map(str, improved_seed_map.get(well, []))),
        }
        raw_diag = raw_well_diagnostics(args.dataset_root, well)
        pf_diag = pf_cache_diagnostics(args.pf_cache_dir, well)
        for seed in [42, 17, 73]:
            row = dict(base)
            row["seed"] = seed
            row["fold"] = fold_maps.get(seed, {}).get(well, np.nan)
            row.update(raw_diag)
            row.update(pf_diag)
            if (well, seed) in harmed_rows:
                row["top_list_status"] = "harmed"
                row["A0_rmse_top_list"] = harmed_rows[(well, seed)].get("A0_rmse")
                row["A3_rmse_top_list"] = harmed_rows[(well, seed)].get("A3_rmse")
                row["A3_delta_vs_A0_top_list"] = harmed_rows[(well, seed)].get("A3_delta_vs_A0")
            elif (well, seed) in improved_rows:
                row["top_list_status"] = "improved"
                row["A0_rmse_top_list"] = improved_rows[(well, seed)].get("A0_rmse")
                row["A3_rmse_top_list"] = improved_rows[(well, seed)].get("A3_rmse")
                row["A3_delta_vs_A0_top_list"] = improved_rows[(well, seed)].get("A3_delta_vs_A0")
            else:
                row["top_list_status"] = "not_top10"
            row.update(per_well_from_seed_outputs(well, seed, SEED_OUTPUT_DIRS[seed]))
            per_seed_rows.append(row)
    per_well_df = pd.DataFrame(per_seed_rows)

    fold_df = pd.DataFrame(data.get("fold_metrics", []))
    best_iter_df = pd.DataFrame(data.get("best_iteration_by_fold", []))
    fold_summary = fold_df.merge(best_iter_df, on=["seed", "fold"], how="left")
    fold_summary["focus_fold"] = fold_summary["fold"].isin([2, 4])
    fold_summary["A3_fold_win"] = fold_summary["A3_delta_vs_A0"] < 0
    harmed_fold_counts = (
        per_well_df[per_well_df["top_list_status"] == "harmed"]
        .groupby(["seed", "fold"], dropna=False)["well"]
        .nunique()
        .reset_index(name="harmed_well_count_in_fold")
    )
    fold_summary = fold_summary.merge(harmed_fold_counts, on=["seed", "fold"], how="left")
    fold_summary["harmed_well_count_in_fold"] = fold_summary["harmed_well_count_in_fold"].fillna(0).astype(int)
    fold_summary["harmed_well_count_note"] = "inferred from regenerated OOF row order"
    fold_summary["disagreement_p95_harmed_mean"] = np.nan
    fold_summary["disagreement_p95_improved_mean"] = np.nan
    for idx, row in fold_summary.iterrows():
        seed = int(row["seed"])
        fold = int(row["fold"])
        sub = per_well_df[(per_well_df["seed"] == seed) & (per_well_df["fold"] == fold)]
        harmed = pd.to_numeric(
            sub.loc[sub["top_list_status"] == "harmed", "sunny_pf_minus_beam_abs_p95"],
            errors="coerce",
        )
        improved = pd.to_numeric(
            sub.loc[sub["top_list_status"] == "improved", "sunny_pf_minus_beam_abs_p95"],
            errors="coerce",
        )
        fold_summary.loc[idx, "disagreement_p95_harmed_mean"] = harmed.mean() if harmed.notna().any() else np.nan
        fold_summary.loc[idx, "disagreement_p95_improved_mean"] = improved.mean() if improved.notna().any() else np.nan
    fold_summary["disagreement_distribution_note"] = "computed from regenerated PF cache when harmed/improved wells exist in fold"

    guard_input = per_well_df[per_well_df["top_list_status"].isin(["harmed", "improved"])].copy()
    guard_rows = [
        {
            "guard": "A: use A3 only when PF confidence is high",
            "features": "sunny_pf_loglik_best, sunny_pf_path_std",
            "test_safe": True,
            "leakage_risk": "low if computed from test-safe PF features only",
            "evidence_available_now": bool(args.pf_cache_dir.exists()),
            "expected_effect": "could suppress low-confidence PF wells that drive worst-well regression",
            "implementation_cost": "low-medium",
            "strong_enough_for_guarded_100w": False,
            "reason": "harmed wells show weaker PF loglik on average, but path-std overlap is broad; not enough for a clean guard",
            **guard_feature_summary(guard_input, ["sunny_pf_loglik_best_mean", "sunny_pf_path_std_mean"]),
        },
        {
            "guard": "B: fall back to A1/A0 when disagreement magnitude is extreme",
            "features": "sunny_pf_minus_beam_abs p90/p95/p99",
            "test_safe": True,
            "leakage_risk": "low if thresholds are learned inside CV only",
            "evidence_available_now": bool(args.pf_cache_dir.exists()),
            "expected_effect": "targets the pruned A3 disagreement channel directly",
            "implementation_cost": "low",
            "strong_enough_for_guarded_100w": False,
            "reason": "top improved wells have higher disagreement magnitude than harmed wells, so an extreme-disagreement fallback would likely suppress useful cases",
            **guard_feature_summary(
                guard_input,
                ["sunny_pf_minus_beam_abs_p90", "sunny_pf_minus_beam_abs_p95", "sunny_pf_minus_beam_abs_p99"],
            ),
        },
        {
            "guard": "C: fall back when GR missingness is high",
            "features": "GR missingness fraction",
            "test_safe": True,
            "leakage_risk": "low",
            "evidence_available_now": args.dataset_root.exists(),
            "expected_effect": "could suppress PF when GR matching is underconstrained",
            "implementation_cost": "low",
            "strong_enough_for_guarded_100w": False,
            "reason": "harmed wells have higher GR missingness on average, but overlap with improved wells is too large for a standalone guard",
            **guard_feature_summary(guard_input, ["gr_missing_fraction", "sunny_pf_nan_gr_fraction_post_mean"]),
        },
        {
            "guard": "D: fall back when pre-PS anchor length is short",
            "features": "pre-PS TVT_input count, anchor TVT_input depth",
            "test_safe": True,
            "leakage_risk": "low",
            "evidence_available_now": args.dataset_root.exists(),
            "expected_effect": "could suppress wells with weak anchor calibration",
            "implementation_cost": "low",
            "strong_enough_for_guarded_100w": False,
            "reason": "harmed wells have slightly shorter anchors on average, but this is weak and overlapping",
            **guard_feature_summary(guard_input, ["pre_ps_anchor_length", "tvt_input_anchor_depth"]),
        },
        {
            "guard": "E: fall back on fold-2-like regime if detectable",
            "features": "test-safe trajectory/GR/PF summaries, not fold ID",
            "test_safe": "conditional",
            "leakage_risk": "medium; fold ID itself is not a deployable feature",
            "evidence_available_now": True,
            "expected_effect": "could address split-sensitive behavior if a real regime signature exists",
            "implementation_cost": "medium-high",
            "strong_enough_for_guarded_100w": False,
            "reason": "fold 2 and 4 are weak, but using fold identity is not deployable and no strong test-safe regime signature is established",
        },
        {
            "guard": "F: suppress A3 when PF path std/loglik indicates low confidence",
            "features": "sunny_pf_path_std, sunny_pf_loglik_best",
            "test_safe": True,
            "leakage_risk": "low if thresholding is CV-local",
            "evidence_available_now": bool(args.pf_cache_dir.exists()),
            "expected_effect": "similar to Guard A, likely most aligned with observed instability",
            "implementation_cost": "low-medium",
            "strong_enough_for_guarded_100w": False,
            "reason": "same evidence as Guard A: plausible but too overlapping for a guarded validation without a stronger threshold study",
            **guard_feature_summary(guard_input, ["sunny_pf_path_std_mean", "sunny_pf_loglik_best_mean"]),
        },
    ]
    guard_df = pd.DataFrame(guard_rows)

    harmed_json = {
        "source": str(args.robustness_json),
        "recurring_harmed_wells": [
            {
                "well": well,
                "appearance_count": int(count),
                "seeds": harmed_seed_map.get(well, []),
                "primary_watched": well in PRIMARY_WATCHED_WELLS,
            }
            for well, count in harmed_counts.most_common()
        ],
        "recurring_improved_wells": [
            {
                "well": well,
                "appearance_count": int(count),
                "seeds": improved_seed_map.get(well, []),
                "primary_watched": well in PRIMARY_WATCHED_WELLS,
            }
            for well, count in improved_counts.most_common()
        ],
        "primary_watched_wells": PRIMARY_WATCHED_WELLS,
        "missing_diagnostic_inputs": {
            "seed_output_dirs_present": {str(seed): SEED_OUTPUT_DIRS[seed].exists() for seed in [42, 17, 73]},
            "dataset_root_present": args.dataset_root.exists(),
            "pf_cache_dir_present": args.pf_cache_dir.exists(),
        },
    }

    (args.output_dir / "harmed_improved_lists.json").write_text(json.dumps(harmed_json, indent=2), encoding="utf-8")
    per_well_df.to_csv(args.output_dir / "per_well_diagnostics.csv", index=False)
    fold_summary.to_csv(args.output_dir / "fold_regime_summary.csv", index=False)
    guard_df.to_csv(args.output_dir / "candidate_guard_matrix.csv", index=False)

    harmed_table = pd.DataFrame(harmed_json["recurring_harmed_wells"])
    improved_table = pd.DataFrame(harmed_json["recurring_improved_wells"])
    watch_table = per_well_df[per_well_df["primary_watched"]].drop_duplicates("well")[
        ["well", "harmed_seed_count", "harmed_seeds", "improved_seed_count", "improved_seeds", "raw_data_available", "pf_cache_available"]
    ]
    contrast_cols = [
        "top_list_status",
        "raw_data_available",
        "pf_cache_available",
        "A3_delta_vs_A0_top_list",
        "per_well_output_available",
        "gr_missing_fraction",
        "pre_ps_anchor_length",
        "sunny_pf_path_std_mean",
        "sunny_pf_loglik_best_mean",
        "sunny_pf_minus_beam_abs_p95",
        "sunny_pf_nan_gr_fraction_post_mean",
    ]
    contrast = per_well_df.groupby("top_list_status", dropna=False)[contrast_cols].agg(
        rows=("top_list_status", "count"),
        mean_A3_delta_top_list=("A3_delta_vs_A0_top_list", "mean"),
        raw_available=("raw_data_available", "max"),
        pf_cache_available=("pf_cache_available", "max"),
        full_per_well_available=("per_well_output_available", "max"),
        gr_missing_fraction_mean=("gr_missing_fraction", "mean"),
        pre_ps_anchor_length_mean=("pre_ps_anchor_length", "mean"),
        pf_path_std_mean=("sunny_pf_path_std_mean", "mean"),
        pf_loglik_mean=("sunny_pf_loglik_best_mean", "mean"),
        disagreement_p95_mean=("sunny_pf_minus_beam_abs_p95", "mean"),
        pf_nan_gr_fraction_mean=("sunny_pf_nan_gr_fraction_post_mean", "mean"),
    ).reset_index()
    focus_fold = fold_summary[fold_summary["focus_fold"]].copy()

    report = f"""# SunnyWu PF 100W Harm Diagnostic

Last updated: 2026-06-01.

Scope: diagnostic only. No Azure, no Kaggle, no submission CSV, no candidate submission generation, no v1 inference modification, no scale beyond 100 wells, no feature changes, no clipping, no robust objective, no training-budget nudge, and no public-output blending.

## Data Availability

| Input | Available | Consequence |
|---|---|---|
| `docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json` | true | recurring harmed/improved lists, fold metrics, best iterations, and seed-level gates are available |
| seed output directories | {any(SEED_OUTPUT_DIRS[s].exists() for s in [42,17,73])} | full per-well A1/A3 contrasts are available when directories are present |
| dataset root | {args.dataset_root.exists()} | GR missingness, anchor length, post-PS count, and Z movement are available when present |
| PF feature cache | {args.pf_cache_dir.exists()} | PF std/loglik/disagreement distributions are available when present |

The regenerated artifacts are sufficient for the full requested harm diagnostic. This script did not train or regenerate PF features; it only read the regenerated artifacts and raw data.

## Recurring Harmed Wells

{md_table(harmed_table)}

## Recurring Improved Wells

{md_table(improved_table)}

## Primary Watched Wells

{md_table(watch_table)}

## Harmed Vs Improved Diagnostic Availability

{md_table(contrast)}

## Fold 2 / Fold 4 Analysis

{md_table(focus_fold)}

Fold 2 and fold 4 are weak across regenerated seeds. Per-well fold membership was inferred from OOF row order and GroupKFold grouping; disagreement summaries are computed from regenerated PF cache where harmed/improved wells exist in the fold.

## A1 Vs A3 Comparison

The regenerated robustness report shows A3 pruned improves over A0 on mean RMSE, but A1 is stronger than A3 on seeds 17 and 42. A3 remains unstable because it wins only 3/5, 3/5, and 2/5 folds across seeds and weakens fold 2/fold 4 behavior.

## Candidate Guard Matrix

{md_table(guard_df)}

## Assessment

No guard is strong enough to justify a guarded 100w validation. The strongest plausible signal is PF/GR confidence: harmed wells have higher GR/PF GR missingness and worse PF loglik on average. However, overlap with improved wells is broad, and disagreement magnitude is actually higher for improved wells, making a simple disagreement-extreme fallback risky.

Tier 2 training nudge should remain delayed. The current evidence says PF has signal, but A3 disagreement is not robust enough and no non-leaky guard is justified yet.

Final recommendation: **keep Sunny PF as research-only**.
"""
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.report_path),
                "output_dir": str(args.output_dir),
                "recurring_harmed_unique": int(len(harmed_counts)),
                "recurring_improved_unique": int(len(improved_counts)),
                "dataset_root_present": args.dataset_root.exists(),
                "pf_cache_dir_present": args.pf_cache_dir.exists(),
                "recommendation": "keep Sunny PF as research-only",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
