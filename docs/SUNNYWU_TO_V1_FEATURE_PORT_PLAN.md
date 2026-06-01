# SunnyWu To V1 Feature Port Plan

Last updated: 2026-06-01.

Scope: planning only. Do not train, do not full-run SunnyWu, do not submit, do not modify v1 inference, and do not generate a candidate submission from this plan.

## Decision

SunnyWu is method-validated, not score-validated.

The local smoke proved that the source-only physical/PF code can run without training or model loads, but it did not validate true hidden-only leaderboard behavior because the local test set has no hidden-only wells. The value is the method logic, not copied predictions.

Port direction: add SunnyWu-derived physical/PF outputs as v1/v1.5 feature families and priors, then validate with honest GroupKFold by well. Do not use SunnyWu output as a submission component unless a future hidden-only smoke/full run is separately approved.

## Source Logic To Port

Useful donor logic:

- latent state: `latent = TVT + Z`
- anchor: last known pre-Prediction-Start `TVT_input` and `Z`
- motion prior: tail rate from recent pre-PS `dTVT + dZ` over `dMD`
- observation model: match horizontal `GR` to typewell `GR` at candidate TVT
- GR missingness handling: interpolate horizontal GR before PF
- multi-seed likelihood weighting: run multiple PF seeds, weight paths by sequence likelihood
- beam diagnostics: run constrained typewell-GR beam search as a secondary path prior

Do not port:

- direct visible-well train-label physical formula as a production shortcut
- any use of true post-PS `TVT`
- any public output CSV
- any full-source SunnyWu submission behavior without separate hidden-only validation

## Feature Families

### TVT+Z Latent PF Features

Row-aligned features derived from a no-label PF path:

- `sunny_pf_tvt`
- `sunny_pf_latent_tvt_plus_z`
- `sunny_pf_delta_from_anchor`
- `sunny_pf_delta_from_anchor_per_md`
- `sunny_pf_tvt_minus_anchor_constant`
- `sunny_pf_tvt_minus_tvt_input_preps_only`
- `sunny_pf_path_slope`
- `sunny_pf_path_curvature`
- `sunny_pf_path_slope_abs`
- `sunny_pf_path_curvature_abs`
- `sunny_pf_anchor_latent`
- `sunny_pf_tail_rate_init`
- `sunny_pf_tail_rate_init_abs`

Well-level or row-broadcast diagnostics:

- `sunny_pf_last_known_tvt`
- `sunny_pf_last_known_z`
- `sunny_pf_last_known_md`
- `sunny_pf_known_rows`
- `sunny_pf_post_rows`
- `sunny_pf_known_fraction`

Implementation constraints:

- Use `TVT_input` only where non-null before Prediction Start.
- Do not use true `TVT` except as a validation label.
- Keep deterministic seed lists.
- Cache per-well PF outputs to avoid recomputing in model-family sweeps.

### GR Interpolation Features

SunnyWu interpolates horizontal GR before PF. Treat this as both a preprocessing option and a feature source.

Candidate features:

- `gr_interp`
- `gr_interp_is_filled`
- `gr_interp_gap_distance_left`
- `gr_interp_gap_distance_right`
- `gr_interp_gap_length`
- `gr_interp_minus_raw`
- `gr_interp_rolling_mean_11`
- `gr_interp_rolling_std_11`
- `gr_interp_rolling_mean_51`
- `gr_interp_rolling_std_51`
- `gr_interp_diff1`
- `gr_interp_diff5`

Risk:

- GR is observed post-PS and expected to be legal, but preprocessing choices can overfit local public wells. Validate by fold, not only mean CV.

### Multi-Seed Likelihood Weighting Features

Instead of only using weighted-mean PF path, expose confidence and diversity.

Candidate features:

- `sunny_pf_weighted_mean_tvt`
- `sunny_pf_unweighted_mean_tvt`
- `sunny_pf_median_tvt`
- `sunny_pf_p10_tvt`
- `sunny_pf_p90_tvt`
- `sunny_pf_path_std`
- `sunny_pf_path_iqr`
- `sunny_pf_seed_disagreement`
- `sunny_pf_best_seed_tvt`
- `sunny_pf_best_seed_loglik`
- `sunny_pf_loglik_mean`
- `sunny_pf_loglik_std`
- `sunny_pf_loglik_gap_best_second`
- `sunny_pf_effective_seed_count`
- `sunny_pf_weight_entropy`
- `sunny_pf_top_seed_weight`

Notes:

- These are inference-safe if computed only from test-time GR/typewell/trajectory and pre-PS `TVT_input`.
- Use likelihoods only as model features; do not select labels or tune weights on test labels.

### Beam Diagnostic Features

The public source computes beam but does not use it for hidden-well final prediction. That makes it valuable as a disagreement diagnostic.

Candidate features:

- `sunny_beam_tvt_mean`
- `sunny_beam_tvt_config_00` through `sunny_beam_tvt_config_13`
- `sunny_beam_tvt_std`
- `sunny_beam_tvt_min`
- `sunny_beam_tvt_max`
- `sunny_beam_tvt_range`
- `sunny_beam_delta_from_anchor`
- `sunny_beam_path_slope`
- `sunny_beam_path_curvature`
- `sunny_beam_best_cost` if instrumented
- `sunny_beam_cost_gap` if instrumented

Implementation detail:

- First pass can expose only mean/std/range/path slope from the existing 14 configs.
- Add cost/gap later only if the beam code is refactored to return them cleanly.

### PF-Vs-Beam Disagreement Features

Candidate features:

- `sunny_pf_minus_beam`
- `sunny_pf_minus_beam_abs`
- `sunny_pf_beam_disagreement_rolling_mean_21`
- `sunny_pf_beam_disagreement_rolling_max_51`
- `sunny_pf_beam_same_direction_flag`
- `sunny_pf_beam_slope_diff`
- `sunny_pf_beam_curvature_diff`
- `sunny_pf_beam_anchor_delta_diff`

Interpretation:

- Low disagreement suggests stable GR alignment.
- High disagreement suggests ambiguous geology/path and should help the tree model learn when to downweight path priors.

### Slope And Drift Features Derived From PF Path

Candidate features:

- `sunny_pf_dtvt_dmd`
- `sunny_pf_dlatent_dmd`
- `sunny_pf_dtvt_dmd_rolling_mean_21`
- `sunny_pf_dtvt_dmd_rolling_std_51`
- `sunny_pf_drift_from_tail_linear`
- `sunny_pf_drift_from_anchor_constant`
- `sunny_pf_drift_from_z_physics`
- `sunny_pf_drift_sign`
- `sunny_pf_drift_abs`
- `sunny_pf_drift_percentile_within_well`

Use:

- These should be features for LightGBM/CatBoost/HGB, not hard postprocessing unless validated separately.

### Confidence And Likelihood Features

Candidate row-level or row-broadcast features:

- `sunny_pf_loglik_best`
- `sunny_pf_loglik_weighted`
- `sunny_pf_loglik_per_post_row`
- `sunny_pf_particle_weight_entropy_last`
- `sunny_pf_particle_ess_last`
- `sunny_pf_resample_count`
- `sunny_pf_nan_gr_fraction_post`
- `sunny_pf_gr_residual_weighted_mean`
- `sunny_pf_gr_residual_weighted_abs_mean`
- `sunny_pf_gr_residual_weighted_std`

First-pass simplification:

- Implement per-well likelihood summary and row-wise path spread first.
- Only instrument particle-level ESS/resample counters if the first pass improves CV.

## Leakage And Distribution Risks

### Post-PS Z

SunnyWu's strongest structural idea is `TVT + Z`. This necessarily uses post-PS `Z` for post-PS rows.

Risk:

- Competition discussion suggested post-Prediction-Start trajectory, especially Y/Z/spatial columns, may be causally downstream of formation steering.
- If post-PS `Z` encodes driller response to the target, it may improve public CV/LB while being unstable or leakage-like.

Required ablations:

- `postps_z_keep`: use post-PS `Z` normally.
- `postps_z_freeze`: freeze `Z` at the Prediction Start anchor for PF/beam features.
- `postps_z_linear`: extrapolate `Z` from last pre-PS slope only.
- `postps_z_drop`: remove PF/beam features requiring post-PS `Z`; keep GR-only and anchor-relative features.

Decision rules:

- If `postps_z_keep` improves but `postps_z_freeze/drop` collapses, the gain is trajectory-driven and risky.
- If `postps_z_freeze` still improves, the method likely adds real GR/typewell alignment signal.

### Train-Overlap Physical Formula

SunnyWu's physical-contact formula uses train `TVT` for wells that overlap train and test.

Rule:

- Do not use this as a generic inference shortcut in v1/v1.5 training.
- It may be audited separately as a competition-specific overlap exploit only if all IDs and scoring rows are proven legal, but that is outside this port plan.

### Public-Output Copying

Rule:

- Do not use SunnyWu `submission.csv` or full-source predictions as a blend component without a ledgered source run and explicit approval.
- This plan ports mechanisms into owned feature code.

## Ablation Plan

Use the same row subset and folds for every ablation.

### A0: Baseline V1 Features Only

Purpose:

- Establish same-subset reference using current v1/v1.5 feature build.

Required metrics:

- mean RMSE
- fold RMSE
- per-well RMSE
- worst-fold RMSE
- worst-well RMSE

### A1: + PF Path Features

Add:

- `sunny_pf_tvt`
- PF anchor deltas
- PF slope/curvature
- PF path spread/likelihood summaries

Do not add beam features yet.

### A2: + Beam Diagnostic Features

Add:

- beam mean/std/range
- beam slope/curvature
- beam anchor delta

### A3: + PF/Beam Disagreement

Add:

- PF-minus-beam features
- disagreement rolling summaries
- slope/curvature differences

### A4: Post-PS Z Ablation

Run at least:

- A3 with `postps_z_keep`
- A3 with `postps_z_freeze`
- A3 with `postps_z_linear`
- A3 with `postps_z_drop`

This is mandatory before any Azure/Kaggle work.

## Validation Gates

Use GroupKFold by well.

Hard gates:

- Mean RMSE must improve over same-subset baseline.
- Improvement must appear in at least `4/5` folds.
- Worst fold must not worsen materially.
- Worst-well RMSE must not regress materially.
- The method must not depend on negative-weight blending.
- All features must be computable on test rows without true `TVT`.
- No post-PS `TVT_input` leakage.
- No train-only geology/formation columns as direct inputs unless transformed into test-computable features.

Decision thresholds:

- `<0.05` RMSE improvement: noise.
- `>=0.25` RMSE improvement on 50-well smoke and `>=4/5` fold wins: worth 100-well local validation.
- `>=0.3` RMSE improvement over v1 on broader local validation: worth considering Azure medium.
- If only `postps_z_keep` wins and all masked Z modes fail, do not escalate without a leakage review.

## Recommended First Coding Task

Implement a small, isolated feature generator:

```text
Create rogii_pipeline/sunny_pf_features.py and a local-only train_v1_5_sunny_pf_smoke.py mode/script that computes SunnyWu-derived PF/beam features for a bounded 25-50 well GroupKFold smoke.

Requirements:
- preserve v1 train.py and v1 inference unchanged
- compute features only from train/test-safe columns
- support post-PS Z modes: keep, freeze, linear, drop
- cache per-well PF/beam outputs
- compare A0 baseline vs A1 PF features vs A2 beam features vs A3 PF/beam disagreement
- write fold metrics, per-well metrics, and a decision report
- do not run Azure or submit Kaggle
```

First-pass feature set should be deliberately small:

- `sunny_pf_tvt`
- `sunny_pf_delta_from_anchor`
- `sunny_pf_path_slope`
- `sunny_pf_path_curvature`
- `sunny_pf_path_std`
- `sunny_pf_loglik_best`
- `sunny_beam_tvt_mean`
- `sunny_beam_tvt_std`
- `sunny_pf_minus_beam`
- `sunny_pf_minus_beam_abs`
- `sunny_pf_nan_gr_fraction_post`

Do not start with particle-level ESS/resampling instrumentation unless the simple feature family passes the local gate.
