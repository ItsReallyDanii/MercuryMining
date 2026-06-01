# Kaggle Add Data Setup (Stable Baseline)

## Required attachments
1. Official competition dataset:
- `rogii-wellbore-geology-prediction`
- Expected path in notebook runtime:
  - `/kaggle/input/rogii-wellbore-geology-prediction`

2. Artifact dataset uploaded from `kaggle_artifacts_upload.zip`:
- Kaggle assigns a dataset slug path such as:
  - `/kaggle/input/<your-artifact-dataset-slug>`
- Do not include competition train/test files in this artifact dataset.

## Recommended setup in notebook
1. Open `inference/rogii-rolling_inference_only.ipynb`.
2. Add both datasets in Kaggle Notebook `Add data`.
3. Run the first cell and confirm printed input tree contains:
- competition dataset path with `train` and `test`
- artifact dataset path containing `feature_list.txt`
4. If multiple artifact datasets are attached, set explicit root:
```python
import os
os.environ["ROGII_ARTIFACT_ROOT"] = "/kaggle/input/<your-artifact-dataset-slug>"
```

## Required artifact files
- `feature_list.txt`
- `blend_weights.json`
- `model_params.json`
- `optuna_params.json`
- model weights in either accepted layout:
  - preferred: `models/lightgbm-*/models.pkl`
  - fallback: `models.pkl`, `models (1).pkl`, `models (2).pkl`

## Expected outputs
- `/kaggle/working/submission.csv` (required)
- `/kaggle/working/inference_diagnostics.json` (produced by pipeline)
- `test_predictions.csv` is not emitted by this recovered inference notebook.
