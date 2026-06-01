# Repro Verification Record (2026-05-25)

## Run A: structured artifact layout, auto-detected
- Input root: `input`
- Competition root resolved to: `input/rogii-wellbore-geology-prediction`
- Artifact root resolved to: `input/rogii-artifacts-upload`
- Model files used:
  - `input/rogii-artifacts-upload/models/lightgbm-1/models.pkl`
  - `input/rogii-artifacts-upload/models/lightgbm-2/models.pkl`
  - `input/rogii-artifacts-upload/models/lightgbm-3/models.pkl`
- Output:
  - `output/repro_check_run1/submission.csv`
  - `output/repro_check_run1/inference_diagnostics.json`
- Submission shape: `(14151, 2)`

## Run B: flat filename fallback, explicit root
- Environment override:
  - `ROGII_ARTIFACT_ROOT=<repo>/input/kaggle-flat-artifacts-models-spaces`
- Competition root resolved to: `input/rogii-wellbore-geology-prediction`
- Model files used:
  - `.../models.pkl`
  - `.../models (1).pkl`
  - `.../models (2).pkl`
- Output:
  - `output/repro_check_run2_flat_names/submission.csv`
  - `output/repro_check_run2_flat_names/inference_diagnostics.json`
- Submission shape: `(14151, 2)`

## Notes
- This verifies artifact path/name handling and output generation.
- Local execution cannot verify public leaderboard score; that requires Kaggle submission.
- Repeated local runs with identical artifacts were not bitwise-stable:
  - `run1` vs `run3` (same artifacts): mean abs delta `1.8162`, max abs delta `12.2910`
  - `run4` vs `run5` (same artifacts, `n_jobs=1`): mean abs delta `1.6938`, max abs delta `14.1830`
- Interpretation: recovered inference path is operational, but stochastic feature components still introduce run-to-run variance.
