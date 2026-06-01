"""Artifact export, hashing, and Kaggle package utilities."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np


ARTIFACT_SPEC_VERSION = "2026-05-29-azure-training-v1"
REQUIRED_ARTIFACT_FILES = (
    "feature_list.txt",
    "blend_weights.json",
    "model_params.json",
    "optuna_params.json",
    "run_metrics.json",
)
COMPETITION_DATA_PATTERNS = (
    "*__horizontal_well.csv",
    "*__typewell.csv",
    "sample_submission.csv",
)


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def collect_file_hashes(root: Path) -> dict[str, dict[str, Any]]:
    hashes: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name == "artifact_manifest.json":
            continue
        rel = path.relative_to(root).as_posix()
        hashes[rel] = {
            "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size),
        }
    return hashes


def assert_no_competition_data(artifact_root: Path) -> None:
    leaked: list[str] = []
    for pattern in COMPETITION_DATA_PATTERNS:
        leaked.extend(str(p.relative_to(artifact_root)) for p in artifact_root.rglob(pattern))
    if leaked:
        raise ValueError(f"Artifact package includes competition data files: {leaked[:10]}")


def export_artifact_contract(
    artifact_root: Path,
    feature_list: list[str],
    blend_weights: dict[str, float],
    model_params: dict[str, Any],
    optuna_params: dict[str, Any],
    family_models: dict[str, list[Any]],
    run_metrics: dict[str, Any],
    inference_diagnostics: dict[str, Any],
    feature_config: dict[str, Any],
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    """Write artifacts in the exact layout expected by Kaggle inference."""

    artifact_root.mkdir(parents=True, exist_ok=True)
    models_root = artifact_root / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    (artifact_root / "feature_list.txt").write_text("\n".join(feature_list) + "\n", encoding="utf-8")
    write_json(artifact_root / "blend_weights.json", blend_weights)
    write_json(artifact_root / "model_params.json", model_params)
    write_json(artifact_root / "optuna_params.json", optuna_params)
    write_json(artifact_root / "run_metrics.json", run_metrics)
    write_json(artifact_root / "inference_diagnostics.json", inference_diagnostics)
    write_json(artifact_root / "feature_config.json", feature_config)

    for family, models in family_models.items():
        family_dir = models_root / family
        family_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, family_dir / "models.pkl")

    for required in REQUIRED_ARTIFACT_FILES:
        if not (artifact_root / required).exists():
            raise FileNotFoundError(f"Missing required artifact file after export: {required}")
    for family in blend_weights:
        model_file = artifact_root / "models" / family / "models.pkl"
        if not model_file.exists():
            raise FileNotFoundError(f"Missing model artifact for {family}: {model_file}")

    assert_no_competition_data(artifact_root)
    manifest = {
        "artifact_spec_version": ARTIFACT_SPEC_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "required_contract_files": list(REQUIRED_ARTIFACT_FILES),
        "model_families": list(blend_weights.keys()),
        "source_hashes": source_hashes,
        "feature_config_hash": sha256_json(feature_config),
        "run_metrics_hash": sha256_json(run_metrics),
        "files": collect_file_hashes(artifact_root),
    }
    write_json(artifact_root / "artifact_manifest.json", manifest)
    return manifest


def package_artifact_zip(artifact_root: Path, zip_path: Path) -> dict[str, Any]:
    assert_no_competition_data(artifact_root)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    archive_base = zip_path.with_suffix("")
    created = shutil.make_archive(str(archive_base), "zip", root_dir=artifact_root)
    created_path = Path(created)
    if created_path != zip_path:
        if zip_path.exists():
            zip_path.unlink()
        created_path.replace(zip_path)
    return {
        "zip_path": str(zip_path),
        "sha256": sha256_file(zip_path),
        "bytes": int(zip_path.stat().st_size),
    }
