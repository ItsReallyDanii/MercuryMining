# Drift/NCC/Tree Artifact Package — Discovery Report

**Date**: 2026-06 (executed 2026-06 session)  
**Scope**: Read-only discovery + verification only. No training, notebooks, smokes, submissions, CSV generation, v1 modifications, or automatic large downloads.  
**Goal**: Determine whether the real artifact package required by `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` (and companion gr_outlier notebook) exists locally or on Kaggle.

**Required files for completeness** (from notebook + DRIFT_NCC_TREE_AUDIT.md):
- `feature_cols.json` (discovery sentinel)
- `utils.py` (the artifact package version containing FormationPlaneKNN / FormationKNN / RowKNN / DenseANCCImputer, ncc_match, multi_scale_ncc*, gr_xcorr*, particle_filter*, BEAM_VARIANTS, etc.)
- `train_gt.parquet`
- `formation_plane_knn.joblib`, `formation_knn.joblib`, `row_knn.joblib`, `dense_imputer.joblib`
- `xgb_oof_v4.npy`, `cb_oof_v4.npy`, `hgb_oof_v4.npy`
- `blend_weights.json`
- `xgb_fold0.json` … `xgb_fold4.json`
- `cb_fold0.cbm` … `cb_fold4.cbm`
- `hgb_fold0.joblib` … `hgb_fold4.joblib`
- (Referenced in cells: `xgb_drift_best_params.json`, `cb_drift_best_params.json`)

---

## Local Searches Performed (Section 1 of plan)

**Roots scanned**:
- `C:\Users\slyki\Downloads`
- `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template` (and parent)
- `C:\Users\slyki\.kaggle` (only credentials.json + kaggle.json; no dataset cache)

**Commands / methods**:
- Recursive `Get-ChildItem -Recurse -Include` for all required filename patterns (`*feature_cols*`, `*train_gt.parquet*`, `*formation*knn*`, `*dense_imputer*`, `*_oof_v4*`, `*xgb_fold*.json`, `*cb_fold*.cbm`, `*hgb_fold*.joblib`, `*utils.py*`).
- Safe `python -c "import zipfile; ..."` readonly listings (no extraction) of:
  - `rogii_handoff_bundle.zip` (repo root)
  - Top candidate zips from Downloads: `archive.zip` (2.3 GB, 2026-05-31), `results.zip`, `kaggle-template.zip`, `rogii-wellbore-geology-prediction.zip` (competition data), `kaggle-ROGII-Wellbore-Geology-Prediction-main.zip`, and others matching size/name filters.
- Targeted `Select-String` inside known ROGII notebooks in Downloads (`rogii-rolling.ipynb`, `rogii.ipynb`, the 9-251 DWT notebook).
- Python cell source extraction on the local drift notebook copy for hidden dataset references.

**Results**:
- **Zero** matches for the critical drift-specific files (`feature_cols.json`, `train_gt.parquet`, any `*formation*knn.joblib`, `dense_imputer.joblib`, `*_oof_v4.npy`, the exact fold model filenames in the required formats, or the special `utils.py`).
- Only noise: hundreds of unrelated `utils.py` from venvs/site-packages.
- All inspected zips contained either:
  - v1/DWT-style artifacts (LGB/CatBoost `models.pkl` + `oof_preds.pkl` in `models/{lightgbm,catboost}-*` layout, plus occasional `data/`), or
  - Competition data, or
  - Repo copies / unrelated content.
- `archive.zip` (largest recent export, 2.3 GB): Confirmed v1 structure (`models/lightgbm-*/models.pkl + oof_preds.pkl`, catboost equivalents). No drift package.
- Content scans in Downloads notebooks: no references to the required drift artifacts or "rogii-wellbore-models" package (those notebooks are v1/DWT lineage).

**Local conclusion**: No complete (or partial) copy of the required drift/NCC/tree artifact package exists in the scanned locations. Prior 2026-05-25 recovery only surfaced the v1 artifacts.

---

## Kaggle Searches Performed (Section 2 of plan)

**CLI available**: Kaggle CLI 2.1.2 (confirmed via `kaggle --version`).

**Commands executed** (readonly; no `download`):
- `kaggle datasets list --search "rogii wellbore" --sort votes`
- `kaggle datasets list --search "rogii-wellbore-models"`
- `kaggle datasets list -u iathar`
- `kaggle datasets list --search "mitchgansemer"`
- `kaggle datasets list --search "feature_cols"`
- `kaggle datasets list --search "formation_plane"`
- `kaggle datasets files iathar/rogii-wellbore-models` (critical)
- `kaggle datasets metadata iathar/rogii-wellbore-models`
- `kaggle datasets files thbdh5765/rogii-v11-fresh-artifacts`
- `kaggle datasets files chesnikovleonid/rogii-v50-dwt-phaseb-modelonly`
- Additional broad/author searches for other surfaced slugs (thbdh5765 variants, etc.).

**Key datasets surfaced**:
- `iathar/rogii-wellbore-models` (the one explicitly referenced in docs and notebook setup note)
- Multiple thbdh5765/rogii-* (v10/v11 fresh artifacts, large train caches)
- chesnikovleonid/rogii-v50-dwt-phaseb-modelonly
- Others (alfaxadeyembe/rogii-lgbm-model-artifacts, thermostatic/rogii-tabicl, etc.)
- No datasets published by `mitchgansemer`

---

## Completeness Verification (Section 3 of plan)

### Candidate 1: `iathar/rogii-wellbore-models` (via `kaggle datasets files`)
**Files present** (10 total, ~2.1 MB):
- lgbm_fold1.pkl … lgbm_fold5.pkl
- xgb_fold1.pkl … xgb_fold5.pkl

**Required files present**: 0 / ~26+
**Missing (all critical ones)**:
- `feature_cols.json`
- `utils.py`
- `train_gt.parquet`
- All 4 KNN joblibs (`formation_plane_knn.joblib`, `formation_knn.joblib`, `row_knn.joblib`, `dense_imputer.joblib`)
- All 3 OOF arrays (`*_oof_v4.npy`)
- `blend_weights.json`
- All 15 fold models in the exact required formats (`xgb_fold*.json`, `cb_fold*.cbm`, `hgb_fold*.joblib`)
- Any best_params.json referenced in the notebook

**Verdict**: Incomplete. Contains a small set of .pkl tree folds (different format/family from the notebook's XGB JSON + CB .cbm + HGB .joblib + HGB usage). Does not satisfy the notebook's MODEL_DIR scan or import requirements. Matches the "likely incomplete" note in prior docs.

### Candidate 2: `thbdh5765/rogii-v11-fresh-artifacts` (291 MB, via `files`)
**Files present**: manifest.json, features.json, inference_config.json, scores.json, climber_history.csv, `models/catboost-1..3/models.pkl + oof_preds.pkl`, `models/lightgbm-1..3/models.pkl + oof_preds.pkl`.

**Required drift files present**: 0
**Verdict**: This is a v1/DWT/hill-climbing style artifact package (matches the structure of our recovered `ravaghi/wellbore-geology-prediction-artifacts` and local `kaggle_artifacts_upload/`). Not the drift/NCC/tree package.

### Candidate 3: Other thbdh5765 / chesnikovleonid / alfaxadeyembe sets
All inspected via search results or partial files listings are either:
- Large train feature caches, or
- DWT/PhaseB model-only (CatBoost + LightGBM pkl), or
- Small LGBM-only artifacts.

None contain `feature_cols.json` + the specific drift KNNs + the exact fold model formats required by the target notebook.

### Local zips / folders (via Python zipfile + recursive name search)
All major candidates (archive.zip 2.3 GB, kaggle-template.zip, rogii competition zip, results.zip, handoff bundle, etc.) → only v1 artifacts or noise. No drift package.

### Notebook cell extraction
Confirmed the exact loading pattern (`MODEL_DIR / 'feature_cols.json'`, `train_gt.parquet`, the 4 KNN joblibs, fold models, `blend_weights.json`, import of the special `utils.py`) but surfaced no additional hidden dataset slug or owner beyond the already-known "rogii-wellbore-models" reference.

---

## Overall Conclusion

**No complete real drift/NCC/tree artifact package was located locally or on Kaggle after exhaustive readonly discovery.**

- The only dataset explicitly named in the notebook and prior docs (`iathar/rogii-wellbore-models`) is incomplete (only 10 small .pkl folds; missing every required file listed above).
- All other ROGII "artifacts" datasets that appear in searches are the known v1/DWT family (LGB/CB pkl models + oofs, manifests) that were already recovered in the 2026-05-25 effort.
- The notebook author (`mitchgansemer`) has no published datasets.
- No dataset anywhere matched the unique combination of files required by the drift notebook's inference path.
- Local exhaustive scans (files + every relevant zip) returned only v1 artifacts and generic Python package `utils.py` files.

**Status remains blocked** for artifact-only smoke or reproduction of `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` and its companion notebook.

**Files that would be needed for a future complete package** are exactly the list at the top of this document.

---

## Commands & Evidence Summary (for auditability)

**Local**:
- PowerShell `Get-ChildItem` recursive patterns (full output captured in session logs)
- Python `zipfile` listings on 6+ major zips (including archive.zip 2.3 GB and handoff bundle)
- Targeted Select-String + Python cell extraction on notebooks

**Kaggle** (exact calls with captured output):
- Multiple `kaggle datasets list --search ...`
- `kaggle datasets files iathar/rogii-wellbore-models` (showed only the 10 .pkl files)
- `kaggle datasets files` on thbdh5765/..., chesnikovleonid/..., etc.
- Metadata pulls where relevant

All work was strictly discovery/verification. No large datasets were downloaded.

---

*This is the dedicated discovery log per the approved execution constraints. Broader strategy/audit/ledger docs were left untouched.*