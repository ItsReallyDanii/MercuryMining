# Public DWT Baseline Run Report

Last updated: 2026-05-31.

## Scope

Goal: load and verify the source-linked public DWT/PF/beam/tree artifact baseline.

Hard rules followed:

- No Azure run.
- No training.
- No v1 code modification.
- No v2 continuation.
- No Kaggle submission.
- No blind public `submission.csv` use.
- No inference run after the source-linked dependency check failed.

## Source Lineage

| Field | Value |
|---|---|
| Ledger ID | `public_dwt_based_artifact_baseline` |
| Source notebook | `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb` |
| Source mirror inspected | `9_251_rogii_wellbore_geology_prediction_dwt_based.py` |
| Kaggle notebook id | `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based` |
| Artifact dataset | `ravaghi/wellbore-geology-prediction-artifacts` |
| Local artifact root | `public_artifacts/ravaghi` |
| Competition data root | `input/rogii-wellbore-geology-prediction` |

## Artifact Inventory

Confirmed present:

| Artifact | Status |
|---|---|
| `public_artifacts/ravaghi/data/train.csv` | present, 7,392,492,161 bytes |
| `models/lightgbm-1/models.pkl` | present |
| `models/lightgbm-1/oof_preds.pkl` | present |
| `models/lightgbm-2/models.pkl` | present |
| `models/lightgbm-2/oof_preds.pkl` | present |
| `models/lightgbm-3/models.pkl` | present |
| `models/lightgbm-3/oof_preds.pkl` | present |
| `models/lightgbm-4/models.pkl` | present, extra unused by inspected DWT source |
| `models/lightgbm-4/oof_preds.pkl` | present, extra unused by inspected DWT source |
| `models/catboost-1/models.pkl` | present |
| `models/catboost-1/oof_preds.pkl` | present |
| `models/catboost-2/models.pkl` | present |
| `models/catboost-2/oof_preds.pkl` | present |
| `models/catboost-3/models.pkl` | present |
| `models/catboost-3/oof_preds.pkl` | present |
| `input/rogii-wellbore-geology-prediction/sample_submission.csv` | present, 14,151 rows |

Confirmed missing:

| Artifact/dependency | Status |
|---|---|
| `hill_climbing` Python module | missing from active `.venv` |
| `hill_climbing.py` source | not found in `public_artifacts/ravaghi` or pulled public notebook folders |
| wheel/zip for `hill_climbing` | not found in `public_artifacts/ravaghi` |

## Exact Artifact-Load Path In Source

The DWT source sets hardcoded Kaggle paths:

```python
CFG.dataset_path = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
CFG.artifacts_path = Path("/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts")
```

Feature cache load:

```python
if (CFG.artifacts_path / "data" / "train.csv").exists():
    train_df = pd.read_csv(CFG.artifacts_path / "data" / "train.csv", low_memory=False)
else:
    train_df = build_dataset(hw_paths, is_train=True, label="train")
    train_df.to_csv("train.csv", index=False)
```

Model load guard:

```python
if (CFG.artifacts_path / "models" / name).exists():
    path = CFG.artifacts_path / "models" / name
    models = joblib.load(path / "models.pkl")
    oof_preds = joblib.load(path / "oof_preds.pkl")
```

Training fallback exists immediately after the model-load guard. Running the notebook/source without all expected files and dependencies can silently become a training run. That is disallowed for this phase.

## Inference Safety Decision

Inference-only execution was not run.

Reason: the model artifacts are present, but the source-linked blend dependency `hill_climbing.Climber` is missing locally. Replacing it with a local optimizer would not be an exact source-linked public artifact baseline under the current ledger rules.

Additional local execution issue: the source hardcodes `/kaggle/input/...` paths. A local run would need a path-adapted copy or a Kaggle-like mount. That path adaptation is straightforward, but it does not solve the missing `hill_climbing` package.

## Candidate CSV

No candidate CSV was generated.

No format checks were run because no candidate CSV exists.

## Format Check Requirements Once Unblocked

When the missing dependency is resolved and a candidate is generated, run:

- row count equals `sample_submission.csv` (`14,151`)
- columns exactly `id,tvt`
- no null `tvt`
- no duplicate `id`
- prediction min, mean, max, std
- first 5 rows
- source notebook and artifact root recorded in `docs/SUBMISSION_LEDGER.md`

## Current Status

Status: blocked for local inference-only execution due to missing `hill_climbing` module/source.

Submission readiness: not ready.

## Exact Next Action

Preferred: run this public DWT notebook in Kaggle with both inputs attached:

- competition: `rogii-wellbore-geology-prediction`
- dataset: `ravaghi/wellbore-geology-prediction-artifacts`
- package/kernel source: `packagemanager/pm-119017611-at-05-13-2026-06-30-43`

If local execution is still preferred, first obtain the exact `hill_climbing` package/source used by the public notebook. After that, create a path-adapted local run copy that points:

- `CFG.dataset_path` to `input/rogii-wellbore-geology-prediction`
- `CFG.artifacts_path` to `public_artifacts/ravaghi`

Then run only if the load guards hit the artifact branches and no model training begins.
