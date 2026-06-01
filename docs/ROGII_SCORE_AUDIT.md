# ROGII Score Audit Harness

## Scope
This document audits the public reference implementation at:
- `references/9_251_rogii_wellbore_geology_prediction_dwt_based.py`

The harness implementation is:
- `experiments/rogii_score_audit/run.py`
- `experiments/rogii_score_audit/config.yaml`
- `experiments/rogii_score_audit/exp/*.yaml`

The objective is auditability and controlled comparison, not leaderboard optimization.

## What The Current Baseline Is Doing

### Data and CV
- Loads train/test horizontal wells and corresponding typewell files.
- Builds row-level prediction targets only for unknown TVT segment (`TVT_input` missing region).
- Uses `GroupKFold(n_splits=5)` with `well` as group key.
- Target is modeled as `delta_tvt = TVT - last_known_tvt`.

### Feature Families
- Particle-filter features:
  - `pf_ancc`, `pf_z`, uncertainty terms, and offsets.
- Beam-search alignment features:
  - multi-parameter beam paths and summary stats.
- Multi-scale NCC features:
  - windowed GR alignment (`sc8/sc15/sc25`) and confidence scores.
- DTW features:
  - constrained multi-radius DTW, stochastic DTW mean/std/cv, path slopes, costs.
- Formation plane KNN features:
  - per-formation geometric imputation and residual diagnostics.
- Dense ANCC neighbor features:
  - dense spatial imputation, uncertainty, and residual stats.
- Signal/trajectory/context features:
  - GR rolling stats, derivatives, lag/lead, geometric derivatives, distance features.

### Models
- 3 LightGBM models with fixed seeds/learning rates.
- 3 CatBoost models with fixed seeds/learning rates.
- OOF/test predictions from all models are blended via hill-climbing (non-negative weights).
- If `hill_climbing` package is unavailable, harness falls back to a local non-negative blend.

### Postprocessing and Smoothing
- Optuna tunes scalar postprocess parameters:
  - `alpha`, `tau`, `w_pf` where prediction delta is mixed with PF delta.
- Optional grouped postprocess tuning by `eval_len` or `known_len`.
- Savitzky-Golay smoothing applied per well to final predictions.

### Submission
- Produces final `submission.csv` merged onto sample submission IDs.
- Missing IDs are filled with train-mean fallback (same baseline pattern).

## Exact Score Hooks
- Feature-family inclusion toggles:
  - PF, DTW, dense ANCC families.
- Ensemble size/seed controls:
  - LGB/CB seed lists and learning-rate lists.
- Blend layer:
  - hill-climbing vs local non-negative fallback.
- Postprocess layer:
  - enabled/disabled, grouped/non-grouped, PF blend fixed or tuned.
- Smoothing layer:
  - enabled/disabled, baseline fixed or CV-tuned window/order.
- Hardware mode:
  - GPU or CPU for LGB/CB.

## Score-Sensitive Components (Likely High Impact)
- DTW feature block (large/high-variance family).
- Dense ANCC and formation-derived feature blocks.
- Blend weights across six base models.
- Postprocess (`alpha`, `tau`, `w_pf`) and smoothing (window/polyorder).

## Overfit Risk Areas
- Optuna postprocess tuned on full OOF residual distribution (not fold-nested).
- Optional grouped postprocess (`eval_len` / `known_len`) increases parameterization.
- CV-tuned smoothing can overfit sequence shape if not validated with external split.
- Dense/high-dimensional feature families increase leakage-like fit risk to CV quirks.

## Safe Ablations
- `no_dtw_features`: isolates DTW dependence.
- `no_dense_features`: isolates dense ANCC block dependence.
- `no_pf_blend`: isolates PF effect in postprocessing only.
- `no_smoothing`: isolates smoothing contribution.

These preserve model/training scaffold and keep results comparable.

## Postprocessing Steps Not Fully CV-Audited
- Optuna postprocess and smoothing are applied/tuned after model OOF generation on full training OOF vectors.
- They are not fold-nested (no inner-CV for postprocess fit within each outer fold).
- Therefore postprocess gains should be treated as potentially optimistic until nested validation or holdout replay is added.

## Audit Outputs Written Per Run
All outputs are under:
- `output/rogii_score_audit/<experiment_name>/`

Generated artifacts:
- `oof_predictions.csv`
- `test_predictions.csv`
- `fold_rmse.csv`
- `overall_rmse.csv`
- `per_well_rmse.csv`
- `feature_list.txt`
- `blend_weights.json`
- `optuna_params.json`
- `model_params.json`
- `run_metrics.json`
- `submission.csv`

`run_metrics.json` includes:
- final OOF RMSE
- worst-well RMSE
- blend method
- final submission path

## Decision Rule For Future Score Claims
A change should be considered submit-safe only if:
1. OOF RMSE improves vs `baseline_exact`, and
2. worst-well RMSE does not materially worsen.

No leaderboard claim should be made from this harness alone.
