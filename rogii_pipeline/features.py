"""Feature-building wrapper around the recovered Kaggle inference script.

The recovered notebook remains the compatibility source for feature semantics.
This module gives training/Azure jobs a stable Python API without changing the
artifact files consumed by Kaggle inference.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_DTW_RADII: tuple[int, ...] = (20, 50, 100, 200)
DEFAULT_BEAMS: tuple[tuple[int, float, float, int, str], ...] = (
    (10, 20.0, 144.0, 2, "cons"),
    (10, 8.0, 64.0, 2, "loose"),
    (8, 35.0, 220.0, 1, "vcons"),
    (10, 14.0, 90.0, 5, "sm5"),
    (20, 4.0, 36.0, 3, "vloose"),
    (12, 12.0, 100.0, 3, "mid"),
    (15, 25.0, 180.0, 2, "stiff"),
)


@dataclass(frozen=True)
class FeatureBuildConfig:
    source_module: Path = Path("inference/rogii-rolling_inference_only.py")
    seed: int = 42
    n_jobs: int = 4
    include_pf_features: bool = True
    include_dtw_features: bool = True
    include_dense_features: bool = True
    dtw_radii: tuple[int, ...] = DEFAULT_DTW_RADII
    beam_params: tuple[tuple[int, float, float, int, str], ...] = DEFAULT_BEAMS
    numba_cache_dir: Path | None = None


def load_inference_module(module_path: Path, cache_dir: Path | None = None) -> ModuleType:
    """Load the recovered inference script as an importable module."""

    module_path = module_path.resolve()
    if not module_path.exists():
        raise FileNotFoundError(f"Inference feature source not found: {module_path}")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir.resolve())

    module_name = "rogii_recovered_inference_features"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import recovered inference module from {module_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class InferenceFeatureBuilder:
    """Build train/test feature frames using the recovered inference functions."""

    def __init__(self, config: FeatureBuildConfig) -> None:
        self.config = config
        self.module = load_inference_module(config.source_module, config.numba_cache_dir)
        self.apply_controls()

    def apply_controls(self) -> None:
        mod = self.module
        cfg = self.config
        np.random.seed(cfg.seed)

        mod.CFG.seed = int(cfg.seed)
        mod.CFG.n_jobs = int(cfg.n_jobs)
        mod.CFG.include_pf_features = bool(cfg.include_pf_features)
        mod.CFG.include_dtw_features = bool(cfg.include_dtw_features)
        mod.CFG.include_dense_features = bool(cfg.include_dense_features)
        mod.NCPU = int(cfg.n_jobs)
        mod.DTW_RADII = tuple(int(r) for r in cfg.dtw_radii)
        mod.BEAMS = [tuple(b) for b in cfg.beam_params]

    @staticmethod
    def horizontal_well_paths(dataset_root: Path, split: str, max_wells: int = 0) -> list[Path]:
        split_dir = dataset_root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing {split} directory: {split_dir}")
        paths = sorted(split_dir.glob("*__horizontal_well.csv"))
        if not paths:
            raise FileNotFoundError(f"No horizontal well files found under {split_dir}")
        if max_wells > 0:
            paths = paths[: int(max_wells)]
        return paths

    def fit_imputers(self, train_paths: list[Path], dataset_root: Path) -> None:
        self.module._FI, self.module._DI = self.module.init_imputers(train_paths, dataset_root)

    def build_train_features(
        self,
        dataset_root: Path,
        max_train_wells: int = 0,
        max_train_rows: int = 0,
    ) -> pd.DataFrame:
        train_paths = self.horizontal_well_paths(dataset_root, "train", max_train_wells)
        self.fit_imputers(train_paths, dataset_root)
        df = self.module.build_dataset(train_paths, is_train=True, label="train")
        if df.empty:
            raise ValueError("Recovered feature builder returned an empty training frame.")
        if max_train_rows > 0 and len(df) > max_train_rows:
            df = df.iloc[: int(max_train_rows)].copy()
        return df.reset_index(drop=True)

    def build_test_features(self, dataset_root: Path, max_test_wells: int = 0) -> pd.DataFrame:
        train_paths = self.horizontal_well_paths(dataset_root, "train", 0)
        test_paths = self.horizontal_well_paths(dataset_root, "test", max_test_wells)
        self.fit_imputers(train_paths, dataset_root)
        df = self.module.build_dataset(test_paths, is_train=False, label="test")
        if df.empty:
            raise ValueError("Recovered feature builder returned an empty test frame.")
        return df.reset_index(drop=True)

    def feature_config_dict(self) -> dict[str, Any]:
        return {
            "source_module": str(self.config.source_module),
            "seed": int(self.config.seed),
            "n_jobs": int(self.config.n_jobs),
            "include_pf_features": bool(self.config.include_pf_features),
            "include_dtw_features": bool(self.config.include_dtw_features),
            "include_dense_features": bool(self.config.include_dense_features),
            "dtw_radii": [int(r) for r in self.config.dtw_radii],
            "beam_params": [
                {
                    "beam_size": int(bs),
                    "move_cost": float(mc),
                    "error_scale": float(es),
                    "smooth_radius": int(sr),
                    "tag": str(tag),
                }
                for bs, mc, es, sr, tag in self.config.beam_params
            ],
        }
