# Public Artifact Baseline Audit

Last updated: 2026-05-31.

## Scope

This audit pivots from local v1.5 tuning to source-linked public artifact baseline replication. No Azure job, Kaggle submission, full training, v1 code modification, or v2 continuation was performed.

Inputs inspected:

- `docs/SUBMISSION_LEDGER.md`
- `public_kaggle_code/*/kernel-metadata.json`
- `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb`
- generated source mirror `9_251_rogii_wellbore_geology_prediction_dwt_based.py`
- `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb`
- `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb`
- local artifact/search paths under this repository

## Chosen First Baseline

Chosen candidate: `public_dwt_based_artifact_baseline`.

Reason:

- It is priority 1 in the current strategy.
- The public notebook metadata explicitly names its artifact dataset:
  `ravaghi/wellbore-geology-prediction-artifacts`.
- The notebook is source-linked and has an inference route that loads saved model artifacts when available.
- It is methodologically close to v1: PF, beam/path features, DTW/DWT, spatial/formation features, LightGBM/CatBoost, hill-climbing blend, Optuna postprocess, and smoothing.

Not chosen first:

- `drift_ncc_tree`: higher claimed LB (`8.905`) but the pulled notebook states that `rogii-wellbore-models` must be attached, while its metadata does not cleanly expose the dataset slug. The artifact lineage is less complete at this point.
- `pf_beam_tabicl`: potentially high upside, but requires `thbdh5765/rogii-v10-fresh-artifacts` and `needless090/rogii-tabicl-mirror`, expects GPU/TabICL paths, and has higher runtime/dependency risk.

## DWT Baseline Lineage

| Field | Value |
|---|---|
| Ledger ID | `public_dwt_based_artifact_baseline` |
| Public notebook | `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb` |
| Kaggle notebook id | `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based` |
| Title | `9.251 ROGII-Wellbore Geology Prediction: DWT-based` |
| Competition source | `rogii-wellbore-geology-prediction` |
| Dataset source | `ravaghi/wellbore-geology-prediction-artifacts` |
| Kernel/package source | `packagemanager/pm-119017611-at-05-13-2026-06-30-43` |
| GPU required by metadata | No |
| Expected output | `submission.csv` |

## Required DWT Artifact Inputs

The notebook sets:

```python
CFG.dataset_path = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
CFG.artifacts_path = Path("/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts")
```

Confirmed required or expected public artifact files:

- optional cached feature table:
  - `data/train.csv`
- LightGBM artifacts:
  - `models/lightgbm-1/models.pkl`
  - `models/lightgbm-1/oof_preds.pkl`
  - `models/lightgbm-2/models.pkl`
  - `models/lightgbm-2/oof_preds.pkl`
  - `models/lightgbm-3/models.pkl`
  - `models/lightgbm-3/oof_preds.pkl`
- CatBoost artifacts:
  - `models/catboost-1/models.pkl`
  - `models/catboost-1/oof_preds.pkl`
  - `models/catboost-2/models.pkl`
  - `models/catboost-2/oof_preds.pkl`
  - `models/catboost-3/models.pkl`
  - `models/catboost-3/oof_preds.pkl`
- Python dependency supplied by the kernel/package source:
  - `hill_climbing.Climber`

If model folders are absent, the notebook falls back to training LightGBM/CatBoost for 5 folds with 8000 estimators. That violates the current "do not train" rule and is not allowed for this phase.

## Local Availability Check

Confirmed locally:

- Public source notebook exists.
- Generated Python source mirror exists.
- Competition-style local project structure exists.
- Our own v1/v1.5 artifacts exist under `output/` and `outputs/`.

Not found locally:

- `ravaghi/wellbore-geology-prediction-artifacts`
- the DWT public artifact layout at `data/train.csv`
- `models/lightgbm-{1,2,3}/models.pkl` from the public DWT artifact dataset
- `models/lightgbm-{1,2,3}/oof_preds.pkl` from the public DWT artifact dataset
- `models/catboost-{1,2,3}/models.pkl` from the public DWT artifact dataset
- `models/catboost-{1,2,3}/oof_preds.pkl` from the public DWT artifact dataset
- local `hill_climbing` package/source tied to the Kaggle package-manager source

Important distinction: local files such as `outputs/v1_5_stack_smoke_50w*/models/...` and `output/kaggle_artifacts_upload/models/lightgbm-*` are our artifacts, not the public DWT artifact dataset. They must not be treated as source-linked public DWT artifacts.

## Drift/NCC Tree Baseline Audit

| Field | Value |
|---|---|
| Public notebook | `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb` |
| Kaggle notebook id | `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` |
| Public claim in notebook | best LB `8.905` |
| Required artifact note | notebook states `rogii-wellbore-models` dataset must be attached |
| Required files observed | `feature_cols.json`, `utils.py`, `formation_plane_knn.joblib`, `formation_knn.joblib`, `row_knn.joblib`, `dense_imputer.joblib`, `train_gt.parquet`, `xgb_fold{i}.json`, `cb_fold{i}.cbm`, `hgb_fold{i}.joblib` |
| Status | high value, blocked until exact model dataset slug/files are located |

This method is conceptually closest to the next serious local implementation direction, but as a public artifact baseline it currently has weaker artifact lineage than DWT because the pulled metadata does not clearly list the model dataset slug.

## PF/Beam/TabICL Baseline Audit

| Field | Value |
|---|---|
| Public notebook | `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb` |
| Kaggle notebook id | `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl` |
| Dataset sources | `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror` |
| Method | inference-only public artifact stack with PF, beam, formation/dense ANCC, LightGBM, CatBoost, TabICL, saved linear stack, postprocess |
| Runtime risk | high; metadata indicates T4 GPU and notebook run lasted about 93 minutes before failure in the captured papermill metadata |
| Status | not first candidate under current credit constraints |

## Reproduction Path For DWT Candidate

Kaggle notebook route:

1. Open a Kaggle notebook for `rogii-wellbore-geology-prediction`.
2. Add competition input: `rogii-wellbore-geology-prediction`.
3. Add dataset input: `ravaghi/wellbore-geology-prediction-artifacts`.
4. Ensure the public notebook/package source can resolve `hill_climbing.Climber`.
5. Run the DWT notebook only in artifact-load mode. If it starts training missing models, stop the run.
6. Generate `submission.csv`.
7. Run format checks before any submission approval.

Kaggle CLI download route, if local replication is desired after dataset access is configured:

```powershell
kaggle datasets download -d ravaghi/wellbore-geology-prediction-artifacts -p public_artifacts\ravaghi --unzip
```

Expected local layout after download should include:

```text
public_artifacts/ravaghi/data/train.csv
public_artifacts/ravaghi/models/lightgbm-1/models.pkl
public_artifacts/ravaghi/models/lightgbm-1/oof_preds.pkl
public_artifacts/ravaghi/models/lightgbm-2/models.pkl
public_artifacts/ravaghi/models/lightgbm-2/oof_preds.pkl
public_artifacts/ravaghi/models/lightgbm-3/models.pkl
public_artifacts/ravaghi/models/lightgbm-3/oof_preds.pkl
public_artifacts/ravaghi/models/catboost-1/models.pkl
public_artifacts/ravaghi/models/catboost-1/oof_preds.pkl
public_artifacts/ravaghi/models/catboost-2/models.pkl
public_artifacts/ravaghi/models/catboost-2/oof_preds.pkl
public_artifacts/ravaghi/models/catboost-3/models.pkl
public_artifacts/ravaghi/models/catboost-3/oof_preds.pkl
```

## Required Format Checks

Before requesting Kaggle submission approval, record:

- row count equals `sample_submission.csv`
- columns exactly `id,tvt`
- no null `tvt`
- no duplicate `id`
- prediction min, mean, max, std
- first 5 rows
- generating notebook/source path
- attached dataset/artifact slugs

## Current Decision

The DWT public artifact baseline is the highest-value next source-linked baseline, but it is blocked locally because the required `ravaghi/wellbore-geology-prediction-artifacts` dataset is not present.

No candidate CSV was generated in this audit. Kaggle submission is not ready.

## Exact Next Action

Download or attach `ravaghi/wellbore-geology-prediction-artifacts`, then verify that the expected model folders exist before running any notebook. If those artifacts are present, run the DWT notebook in artifact-load mode and format-check the generated `submission.csv`.
