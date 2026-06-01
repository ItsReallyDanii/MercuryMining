#!/usr/bin/env python
"""Skeleton v2 path-solver inference entrypoint.

This does not modify or replace the working v1 inference notebook/script.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rogii_pipeline.path_features import append_path_features
from rogii_pipeline.path_solver import TVTPathSolver, TVTPathSolverConfig
from rogii_pipeline.trajectory_ablation import add_trajectory_flags, identify_trajectory_columns, mask_post_ps_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v2 path-solver inference and write Kaggle CSV.")
    parser.add_argument("--dataset-root", type=Path, default=Path("input/rogii-wellbore-geology-prediction"))
    parser.add_argument("--artifact-root", type=Path, default=Path("outputs/v2_ablation/artifacts"))
    parser.add_argument("--output", type=Path, default=Path("outputs/v2_ablation/v2_path_solver_submission.csv"))
    parser.add_argument("--trajectory-mode", choices=["keep", "freeze_at_ps", "relative_from_ps", "drop"], default="keep")
    return parser.parse_args()


def load_optional_artifact(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def solve_test_well(horizontal_path: Path, trajectory_mode: str, solver: TVTPathSolver) -> pd.DataFrame:
    well = horizontal_path.stem.replace("__horizontal_well", "")
    typewell_path = horizontal_path.parent / f"{well}__typewell.csv"
    if not typewell_path.exists():
        raise FileNotFoundError(f"Missing typewell file for {well}: {typewell_path}")

    hw = pd.read_csv(horizontal_path)
    tw = pd.read_csv(typewell_path)
    hw = add_trajectory_flags(hw)
    trajectory_cols = identify_trajectory_columns(hw)
    hw_safe = mask_post_ps_trajectory(hw, hw["TVT_input"].isna(), trajectory_cols, trajectory_mode)
    result = solver.solve(hw_safe, tw, well_id=well)

    eval_df = hw_safe.loc[hw_safe["TVT_input"].isna()].reset_index().rename(columns={"index": "source_row"})
    eval_df.insert(0, "well", well)
    eval_df.insert(1, "id", [f"{well}_{int(i)}" for i in eval_df["source_row"]])
    return append_path_features(eval_df, result)


def main() -> None:
    args = parse_args()
    test_paths = sorted((args.dataset_root / "test").glob("*__horizontal_well.csv"))
    if not test_paths:
        raise FileNotFoundError(f"No test horizontal well files found under {args.dataset_root / 'test'}")

    config_path = args.artifact_root / "path_solver_config.json"
    config = TVTPathSolverConfig()
    if config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        config = TVTPathSolverConfig(**payload)
    solver = TVTPathSolver(config)

    residual_model = load_optional_artifact(args.artifact_root / "residual_model.pkl")
    frames = [solve_test_well(path, args.trajectory_mode, solver) for path in test_paths]
    test_features = pd.concat(frames, ignore_index=True)
    pred = test_features["path_tvt_best"].to_numpy(np.float64)

    if residual_model is not None:
        feature_list_path = args.artifact_root / "residual_feature_list.json"
        if not feature_list_path.exists():
            raise FileNotFoundError("Residual model exists but residual_feature_list.json is missing.")
        residual_features = json.loads(feature_list_path.read_text(encoding="utf-8"))
        missing = [c for c in residual_features if c not in test_features.columns]
        if missing:
            raise KeyError(f"Residual features missing from test feature frame: {missing[:10]}")
        pred = pred + residual_model.predict(test_features[residual_features])

    nn_model = load_optional_artifact(args.artifact_root / "sequence_nn.pkl")
    if nn_model is not None:
        raise NotImplementedError("Sequence NN artifact application is not implemented in the v2 skeleton yet.")

    sub = test_features[["id"]].copy()
    sub["tvt"] = pred
    sample_path = args.dataset_root / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left", validate="one_to_one")
        if sub["tvt"].isna().any():
            missing = int(sub["tvt"].isna().sum())
            raise ValueError(f"Submission has {missing} missing predictions after sample_submission alignment.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub[["id", "tvt"]].to_csv(args.output, index=False)
    print(json.dumps({"output": str(args.output), "rows": int(len(sub)), "trajectory_mode": args.trajectory_mode}, indent=2))


if __name__ == "__main__":
    main()
