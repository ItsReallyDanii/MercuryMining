# V2 Ablation And Path Plan

## Verified Data Surface

Inspection date: 2026-05-29.

Train files:
- 773 horizontal well CSVs.
- 773 typewell CSVs.

Test files:
- 3 horizontal well CSVs.
- 3 typewell CSVs.

Horizontal train columns, confirmed in all train horizontal CSVs:
- `MD`
- `X`
- `Y`
- `Z`
- `ANCC`
- `ASTNU`
- `ASTNL`
- `EGFDU`
- `EGFDL`
- `BUDA`
- `TVT`
- `GR`
- `TVT_input`

Horizontal test columns, confirmed in all test horizontal CSVs:
- `MD`
- `X`
- `Y`
- `Z`
- `GR`
- `TVT_input`

Typewell train columns, confirmed in all train typewell CSVs:
- `TVT`
- `GR`
- `Geology`

Typewell test columns, confirmed in all test typewell CSVs:
- `TVT`
- `GR`

Columns available in both train and test horizontal wells:
- `MD`
- `X`
- `Y`
- `Z`
- `GR`
- `TVT_input`

Columns available in both train and test typewells:
- `TVT`
- `GR`

Training-only columns:
- Horizontal: `ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA`, `TVT`
- Typewell: `Geology`

Columns confirmed absent from current CSVs:
- Inclination
- Azimuth
- Survey-angle columns
- WOB
- ROP
- Torque
- RPM
- Drilling-mechanics columns

## Prediction Start Representation

Prediction Start is represented by `TVT_input` becoming null. Rows with non-null
`TVT_input` are the known section. Rows with null `TVT_input` are the target
prediction interval. The sample submission IDs match post-Prediction-Start row
indices, for example `000d7d20_1442`.

Post-Prediction-Start `MD`, `X`, `Y`, and `Z` are present and non-null in test.
Post-Prediction-Start `GR` is present in test but can be missing.

## Leakage And Downstream-Feature Risk

The competition-discussion signal is plausible under the inspected schema:
post-Prediction-Start `X`, `Y`, and `Z` are available in test, and these can
encode steering decisions made after the driller observed formation behavior.
That makes them potentially causally downstream of the target geology and
unstable as leaderboard features.

This is not proven leakage from file structure alone. It is a modeling risk that
must be tested with explicit trajectory ablations:
- `keep`: use trajectory/spatial features as provided.
- `freeze_at_ps`: replace post-PS trajectory/spatial values with the last known
  pre-PS value.
- `relative_from_ps`: convert post-PS trajectory/spatial values to deltas from
  the PS anchor.
- `drop`: remove trajectory/spatial feature columns.

No v2 feature should use true post-PS `TVT`, and raw post-PS `TVT_input` must
remain unavailable because it is null by definition.

## Sequence NN Baseline Plan

The NN baseline is intended to test the discussion signal that a single sequence
model can reach CV near 8.5 with fast inference.

Initial scope:
- GroupKFold by well.
- Per-well sequence batches with padding and masks.
- Inputs limited to train/test-safe columns: `MD`, `X`, `Y`, `Z`, `GR`, and
  computable PS-relative flags or path features.
- Target is absolute `TVT` on train post-PS rows or residual from an anchor/path.
- Smoke mode runs tiny epochs only if PyTorch is installed.
- No hidden label features, no train-only formation tops as direct test-time
  inputs, and no raw post-PS `TVT_input`.

Initial architecture:
- Small 1D CNN / TCN over per-well sequence.
- Masked output loss on post-PS rows.
- Optional residual target after path-only predictions if smoke results justify
  it.

## Path Solver Plan

The first-pass path solver is a lightweight GR-to-typewell alignment model:
- Use only known pre-PS section for per-well GR calibration.
- Use a candidate TVT grid around the last known `TVT_input`; default radius is
  +/- 25 ft with 0.5 ft step.
- Anchor the path at the last known `TVT_input`.
- Emission cost compares calibrated horizontal GR to interpolated typewell GR.
- Optional derivative mismatch penalizes local GR shape disagreement.
- Transition cost applies a `dTVT/dMD` bound plus smoothness penalty.
- Missing horizontal GR rows get neutral emission cost rather than label-derived
  imputation.
- Top-K candidate paths are produced from the Viterbi dynamic-programming table.
- Memory policy: use an `N_depth x N_states` DP table and one reusable
  `N_states x N_states` transition matrix. Do not allocate
  `N_depth x N_states x N_states` tensors.

Path features:
- `path_tvt_best`
- `path_tvt_k1` through `path_tvt_k5`
- `path_score_best`
- `path_score_gap`
- `path_spread`
- `emission_cost_best`
- `transition_cost_best`
- `path_local_slope`
- `path_local_curvature`
- `gr_match_score`
- `delta_from_anchor`
- `candidate_disagreement`

## Validation Method

Primary validation:
- GroupKFold by well.
- RMSE on absolute `TVT`.
- Per-well RMSE diagnostics.
- Worst-well diagnostics to detect whether path methods improve hard wells.
- Train/test feature safety checks before model training.

Smoke validation:
- Load a small well subset.
- Audit actual columns.
- Run all trajectory modes.
- Run path solver per selected train well.
- Compute path-only RMSE where train labels are available.
- Assert no row-count drift, no NaN explosion, no post-PS `TVT_input` leakage,
  no unavailable test feature usage, finite path predictions, and path-only RMSE
  below 50 where labels exist.

## Success Gates

- Less than 0.05 RMSE improvement is noise.
- At least 0.3 CV RMSE improvement over v1 is worth a Kaggle submission.
- Trajectory-masked CV improves but LB worsens: likely over-regularized or
  train/test distribution mismatch.
- Trajectory-included CV improves but masked CV collapses: post-PS trajectory is
  carrying major signal.
- NN CV <= 8.8 on honest GroupKFold: prioritize NN.
- Path-only improves worst wells: prioritize path solver and residual modeling.
- Do not run full Azure jobs until smoke/medium results justify it.

## Azure ML Run Policy

- Do not launch Azure ML full jobs during Phase 1 implementation.
- Do not run `sweep.yml`.
- Keep v1 artifact training intact.
- Use Azure job patterns only as scaffolding for future v2 job definitions.
- Full v2 training remains intentionally blocked until smoke and medium local
  results show value.
