# Recovered Inference Artifact Loading Notes

## Verified behavior (2026-05-25)
- The recovered inference pipeline executed end-to-end from `inference/rogii-rolling_inference_only.py` with local Kaggle-like inputs.
- Run 1 used auto-detection and selected artifact root `input/rogii-artifacts-upload`.
- Run 2 validated fallback model file loading with:
  - `models.pkl`
  - `models (1).pkl`
  - `models (2).pkl`
- Both runs produced `submission.csv` and `inference_diagnostics.json`.

## Loader behavior summary
1. Competition dataset detection:
- Preferred: `/kaggle/input/rogii-wellbore-geology-prediction`
- Fallback scan: any directory containing `train/`, `test/`, and `sample_submission.csv`

2. Artifact dataset detection:
- If `ROGII_ARTIFACT_ROOT` is set, that path is used directly.
- Otherwise, all `/kaggle/input/**/feature_list.txt` roots are scanned.
- A candidate is valid only if it has:
  - `blend_weights.json`
  - `models/lightgbm-*/models.pkl`

3. Model file resolution:
- Preferred structure:
  - `models/lightgbm-1/models.pkl`
  - `models/lightgbm-2/models.pkl`
  - `models/lightgbm-3/models.pkl`
- Fallback structure also supported:
  - `models.pkl`
  - `models (1).pkl`
  - `models (2).pkl`
- Fallback assignment uses learning-rate matching from `model_params.json` when possible.

## Important edge case
- If multiple artifact datasets are attached and all look valid, auto-detection can pick a different dataset than expected.
- Stable behavior in that case: set `ROGII_ARTIFACT_ROOT` explicitly.

## Non-negotiable separation
- Competition data must remain in the official competition dataset attachment.
- Artifact dataset must contain only recovered model artifacts and metadata.
