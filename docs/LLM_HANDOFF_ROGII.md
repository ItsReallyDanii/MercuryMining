# ROGII Wellbore Kaggle Handoff

Last updated: 2026-05-29.

Purpose: bring a new LLM/coding agent up to speed on the current repository, experiments, evidence, failures, and next recommended actions without relying on prior chat context.

## Current Decision State

**Do not continue v2 experiments right now.**

Current best direction is the working v1/public-artifact-style pipeline:
- preserve v1
- use the completed Azure LightGBM artifact run
- download/check the produced `kaggle_artifacts` output
- run local or Kaggle-notebook inference self-check only
- no Azure retrain unless a small local patch first beats v1 consistently

Blocked:
- Azure retraining is blocked unless new local evidence justifies it.
- Kaggle submission is blocked until the artifact package is downloaded and inference self-check passes.
- v2 candidate ranker, sequence CNN, and anchored DTW branches all failed their gates.

## Competition / Data Facts

Competition:
- ROGII Wellbore Geology Prediction
- Target: `tvt`
- Metric: RMSE
- Public LB around current baseline context: current local reference around `9.6` public LB was mentioned by user; top public leaderboard roughly `7-8`.

Confirmed dataset schema:

Train horizontal well CSVs:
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

Test horizontal well CSVs:
- `MD`
- `X`
- `Y`
- `Z`
- `GR`
- `TVT_input`

Train typewell CSVs:
- `TVT`
- `GR`
- `Geology`

Test typewell CSVs:
- `TVT`
- `GR`

Confirmed shared train/test horizontal columns:
- `MD`, `X`, `Y`, `Z`, `GR`, `TVT_input`

Training-only horizontal columns:
- `ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA`, `TVT`

Training-only typewell columns:
- `Geology`

Prediction Start representation:
- post-Prediction-Start rows are where `TVT_input` is null.
- pre-Prediction-Start rows have known `TVT_input`.

Confirmed absent:
- inclination
- azimuth
- survey-angle columns
- WOB
- ROP
- torque
- RPM
- drilling-mechanics columns

Risk:
- Post-PS `X/Y/Z` are available in test and may be causally downstream of target because driller steering can react to formation. Treat as a leaderboard stability/leakage risk. Do not assume trajectory features are safe without ablations.

## Repository Areas

Core v1 files:
- `train.py`
- `job.yml`
- `environment.yml`
- `artifacts/baseline_feature_list.txt`
- `rogii_pipeline/features.py`
- `rogii_pipeline/training.py`
- `rogii_pipeline/validation.py`
- `rogii_pipeline/artifacts.py`
- `inference/rogii-rolling_inference_only.py`

v2/debug files created during exploration:
- `docs/V2_ABLATION_AND_PATH_PLAN.md`
- `docs/PUBLIC_NOTEBOOK_AUDIT.md`
- `docs/NEXT_EXPERIMENT_DECISION.md`
- `rogii_pipeline/trajectory_ablation.py`
- `rogii_pipeline/path_solver.py`
- `rogii_pipeline/path_features.py`
- `rogii_pipeline/path_validation.py`
- `rogii_pipeline/ncc_drift.py`
- `rogii_pipeline/ncc_features.py`
- `rogii_pipeline/simple_baselines.py`
- `rogii_pipeline/candidate_ranker.py`
- `rogii_pipeline/sequence_nn.py`
- `rogii_pipeline/anchored_dtw.py`
- `train_v2_ablation.py`
- `inference/rogii_v2_path_solver_inference.py`

Important: v2 files are diagnostic/scaffolding. Do not merge them into v1 without fresh evidence.

## v1 Pipeline Summary

v1 is a reproducible public-artifact-style pipeline.

Training entrypoint:
- `train.py`

Azure job:
- `job.yml`

Inference:
- `inference/rogii-rolling_inference_only.py`

Feature construction:
- `rogii_pipeline/features.py` imports and wraps the recovered inference script, preserving Kaggle-compatible feature semantics.

Training:
- `rogii_pipeline/training.py`
- LightGBM only
- 3 model families by default
- GroupKFold by well
- target is delta from last known TVT / absolute scoring after reconstruction
- postprocessing sweep over alpha/tau/w_pf
- optional Savitzky-Golay smoothing

Artifact packaging:
- `rogii_pipeline/artifacts.py`
- writes:
  - `feature_list.txt`
  - `blend_weights.json`
  - `model_params.json`
  - `optuna_params.json`
  - `run_metrics.json`
  - `inference_diagnostics.json`
  - `feature_config.json`
  - `models/lightgbm-*/models.pkl`
  - `artifact_manifest.json`
  - `kaggle_artifacts_upload.zip`

Anti-leakage:
- validates GroupKFold by well
- validates target columns forbidden from features
- source check scans recovered inference feature builder for obvious target leakage in eval rows

## v1 Feature Families

`artifacts/baseline_feature_list.txt` has 222 features.

Major included families:
- anchor/known-section:
  - `last_known_tvt`
  - `known_len`
  - `eval_len`
  - `md_since`
  - `frac`, `frac2`, `sqrt_frac`
- PF:
  - `pf_ancc`
  - `pf_ancc_std`
  - `pf_ancc_delta`
  - `pf_z`
  - `pf_z_delta`
  - `pf_vs_z`
  - `tdpf*`
- beam:
  - `beam_cons_d`
  - `beam_loose_d`
  - `beam_vcons_d`
  - `beam_sm5_d`
  - `beam_vloose_d`
  - `beam_mid_d`
  - `beam_stiff_d`
  - `beam_mean_d`
  - `beam_std_d`
  - `beam_med_d`
  - `tdbc*`
- self-correlation / NCC-like:
  - `sc8_d`, `sc8_sc`
  - `sc15_d`, `sc15_sc`
  - `sc25_d`, `sc25_sc`
  - `sc_cons_d`
  - `sc_ens_d`
  - `sc_trust`
  - `tdsc*`
- DTW:
  - `dtw_ens_d`
  - `dtw_stoch_mean_d`
  - `dtw_stoch_std`
  - `dtw_stoch_cv`
  - `dtw_slope_mean`
  - `dtw_r20_d`
  - `dtw_r50_d`
  - `dtw_r100_d`
  - `dtw_r200_d`
  - `dtw_slope_r20`
  - `dtw_slope_r50`
  - `dtw_slope_r100`
  - `dtw_slope_r200`
  - `dtw_cost_min`
  - `dtw_cost_range`
  - `dtw_vs_beam`
  - `dtw_vs_pf`
  - `dtw_vs_sc`
  - `tddtw*`
- formation/spatial/dense:
  - `tvtF_*`
  - `tvtFw_*`
  - `tvtF50_*`
  - `bw_*`
  - `bww_*`
  - `bw50_*`
  - `frm_rmse_*`
  - `form_mean_d`
  - `form_std_d`
  - `form_rng_d`
  - `spatial_ancc_d`
  - `spatial_knn_dist`
  - `dense_ancc`
  - `dense_std`
  - `dense_dist`
  - `tvt_dense_d`
  - `tvt_densew_d`
  - `tvt_dense50_d`
  - `dense_rmse`
  - `dense_bias`
  - `dense_nb_std`
- trajectory:
  - `z`
  - `dx`, `dy`, `dz`, `dxy`
  - `dzdmd`, `dxdmd`, `dydmd`
- GR:
  - `gr`
  - `gr_d1`, `gr_d2`
  - `gr_env`, `gr_nrg`
  - rolling means/stds
  - lag/lead features
  - GR vs typewell offset features

## Completed Azure v1 Run

Azure job:
- name: `jolly_frame_b1srycy9mg`
- display: `rogii-lgbm-training`
- status: completed
- duration: about `8h 26m`
- compute: CPU
- data asset: `rogii-kaggle-data:1`

Command from portal:
- `python train.py`
- dataset root from Azure input
- output root training output
- artifact output root kaggle artifacts
- feature list source `artifacts/baseline_feature_list.txt`
- `n_splits=5`
- `n_jobs=4`
- PF/DTW/dense enabled
- `dtw_radii=20,50,100,200`
- learning rates `0.025,0.020,0.030`
- seeds `42,7,123`
- `n_estimators=8000`
- `early_stopping_rounds=300`
- CPU
- postprocess and smoothing tuned

Run metrics from downloaded `std_log.txt`:
- `overall_abs_rmse`: `10.570300535320952`
- `best_sweep_abs_rmse`: `10.570300535320952`
- `feature_count`: `222`
- `n_rows`: `3,783,989`
- `n_wells`: `773`
- `fold_count`: `5`
- `worst_well_rmse`: `59.06548669004338`

Family delta RMSE:
- `lightgbm-1`: `10.653198092667742`
- `lightgbm-2`: `10.605390794298698`
- `lightgbm-3`: `10.581696375488136`

Blend weights:
- `lightgbm-1`: `0.3320863553928635`
- `lightgbm-2`: `0.3335833442152924`
- `lightgbm-3`: `0.334330300391844`

Postprocess:
- `alpha`: `1.01`
- `tau`: `0.0`
- `w_pf`: `0.0`

Smoothing:
- `window`: `21`
- `polyorder`: `3`

Feature selection:
- requested `222`
- selected `222`
- missing `0`
- PF/DTW/dense all enabled

Anti-leakage:
- `group_kfold_by_well`: true
- `target_columns_forbidden_in_features`: true
- source module checked: `inference/rogii-rolling_inference_only.py`
- folds had no overlapping wells

Artifact contract:
- `drop_in_for_existing_notebook`: true
- required files are present in manifest:
  - `feature_list.txt`
  - `blend_weights.json`
  - `model_params.json`
  - `optuna_params.json`
  - `run_metrics.json`
  - `models/lightgbm-*/models.pkl`

Model artifact sizes from manifest:
- `models/lightgbm-1/models.pkl`: `156,699,590` bytes
- `models/lightgbm-2/models.pkl`: `250,335,276` bytes
- `models/lightgbm-3/models.pkl`: `75,854,941` bytes

Package:
- `kaggle_artifacts_upload.zip`
- size: `188,196,127` bytes
- sha256: `c9e1da570839e52ae40b6f69670d75f0512433df7215a177cb7ff95795bfdc26`

Downloaded local files user mentioned:
- `C:\Users\slyki\Downloads\std_log.txt`
- `C:\Users\slyki\Downloads\Job_rogii-lgbm-training_OutputsAndLogs (1).zip`

Important caveat:
- `Job_rogii-lgbm-training_OutputsAndLogs (1).zip` is logs only. It includes `user_logs/std_log.txt` and system logs. It does not contain the actual large Kaggle artifact output. The user still needs the `kaggle_artifacts` output asset / `kaggle_artifacts_upload.zip`.

Current quality assessment:
- The pipeline/artifact run looks structurally valid.
- CV `10.57` is respectable but not obviously enough to beat the existing public LB context around `9.6`.
- Worst-well RMSE is high, with large biased wells. This is the main model weakness.

## Public Notebook Audit Summary

Pulled public source under `public_kaggle_code/`.

Audited folders:
- `drift_ncc_tree`
- `anchored_seq_cnn`
- `gr_outlier`
- `dwt_based`
- `h_blend_v1`
- `pf_beam_tabicl`
- `hill_climbing`
- `ultra_sub9`

Audit docs:
- `docs/PUBLIC_NOTEBOOK_AUDIT.md`
- `docs/NEXT_EXPERIMENT_DECISION.md`

Main findings:
- Public high-scoring notebooks mostly use public artifact/inference stacks, not clean from-scratch local training.
- Serious methods use GroupKFold by well.
- High-performing public families combine many geosteering estimates as features:
  - PF
  - beam
  - DTW/stochastic DTW
  - NCC/self-correlation
  - spatial/dense/formation imputers
  - tree ensembles
  - postprocessing/smoothing
  - sometimes TabICL
  - sometimes exact coordinate-overlap blending
- v1 is methodologically closer to the public strong DWT/PF/beam/tree family than v2.
- Exact coordinate-overlap blending appears in public notebooks, but is high leakage-risk and should not be added to honest CV without isolation.

What v1 has compared to public notebooks:
- PF: yes
- beam: yes
- DTW/stochastic DTW: yes
- NCC/self-correlation: yes
- spatial/dense/formation: yes
- LightGBM tree ensemble: yes
- postprocess/smoothing: yes
- artifact packaging: yes

What v1 lacks compared to some public notebooks:
- CatBoost/XGBoost model families
- TabICL
- exact public artifact/model packages
- exact hill-climbing/Optuna coefficients from public artifact stacks
- exact coordinate-overlap blend, intentionally risky
- robust GR outlier/reliability gate

Current recommendation after audit:
- No broad v1 rewrite.
- No v2 continuation.
- Do not add public artifact logic blindly.
- First priority is checking/downloading/running the completed v1 artifact.

## v2 Experiments And Results

v2 was intentionally separate from v1. It reused repo scaffolding but did not modify v1.

### Smoke

Command:

```powershell
python train_v2_ablation.py --mode smoke --output-dir outputs/v2_ablation --n-smoke-wells 10 --model all_smoke
```

Result:
- passed
- path-only smoke RMSE: `17.0163`
- v1 probe built `9,850` rows from `2` wells
- LightGBM residual probe skipped under global Python because sklearn missing

### Medium / Debug

5-well bounded medium:
- v1 reference RMSE: `12.395`
- `path_only`: `30.783955`
- `ncc_only`: `108.211139`
- `path_ncc_blend`: `58.585964`
- `path_ncc_lgbm_residual`: `34.627052`
- best trajectory LGBM mode: `freeze_at_ps` at `109.232448`

Debug diagnostics:
- `anchor_constant`: `14.1618`
- `path_only`: `30.7840`
- `ncc_path_level`: `72.6755`
- `ncc_rowwise`: `108.2111`
- mean true TVT outside path grid: `0.0%`
- oracle grid RMSE: `0.292`
- oracle NCC candidate RMSE: `0.864`

Interpretation:
- Candidate generation was not bottleneck.
- Scoring/ranking/selection was bottleneck.
- Path grid was wide enough for local debug.

### Candidate Ranker

25-well `rank_debug`:
- learned candidate selector RMSE: `13.648248`
- anchor_constant RMSE: `12.548308`
- current raw selector RMSE: `26.883328`
- oracle candidate RMSE: `8.749300`
- oracle best source counts: NCC `17`, path_solver `8`
- NCC best_per_well_mean_rmse: `9.3783`
- path_solver best_per_well_mean_rmse: `12.8557`

Interpretation:
- Candidate generation has signal.
- Learned ranker failed to beat simple anchor.

25-well `rank_fix`:
- anchor_constant RMSE: `12.548308`
- current_raw_selector RMSE: `26.883328`
- oracle_candidate RMSE: `8.749300`
- regressor RMSE: `13.565846`
- classifier RMSE: `15.048872`
- anchor_gate RMSE: `12.628144`
- ranknorm_regressor RMSE: `14.416097`
- fallback RMSE: `14.297614`
- blend RMSE: `13.613796`
- best strategy: `anchor_gate` at `12.628144`

Decision:
- failed to beat anchor.
- do not scale ranker.

### Sequence CNN

50-well `seq_debug`:
- anchor_constant RMSE: `12.494727`
- seq_absolute RMSE: `288.100975`
- seq_residual_anchor RMSE: `14.058711`
- seq_residual_candidate RMSE: `48.995309`
- path_ncc_blend RMSE: `47.589363`

Decision:
- failed all gates.
- do not continue sequence CNN.

### Anchored DTW

25-well `anchored_dtw_debug`:
- anchor_constant RMSE: `12.548308`
- z_physics RMSE: `99.380791`
- anchored_dtw_sad RMSE: `189.174276`

Decision:
- failed badly.
- stop this v2 line.

## Important Lessons From v2

1. Candidate generation can contain near-oracle paths, but candidate selection was not solved.
2. High correlation/NCC scores can match the wrong TVT/path.
3. Sequence CNN was not automatically strong; local implementation failed the anchor baseline.
4. Direct anchored DTW/SAD from public notebook audit did not transfer locally.
5. v2 should not consume more credit/time without a new, very specific hypothesis.
6. v1 remains the stronger branch.

## Current Recommended Next Steps

### Immediate

1. Download the Azure `kaggle_artifacts` output asset, not just logs.
2. Confirm it contains:
   - `kaggle_artifacts_upload.zip`
   - or unpacked artifact root with:
     - `feature_list.txt`
     - `blend_weights.json`
     - `model_params.json`
     - `optuna_params.json`
     - `run_metrics.json`
     - `models/lightgbm-*/models.pkl`
3. Run local artifact integrity checks if the artifact is on disk.
4. Run inference self-check using the existing inference script in a local/Kaggle-compatible layout.
5. Only after inference self-check passes, consider one Kaggle submission if user approves.

### Do Not Do

- Do not run Azure retraining now.
- Do not continue v2 experiments.
- Do not patch sequence CNN.
- Do not patch ranker.
- Do not add exact coordinate-overlap leakage logic.
- Do not rewrite v1.
- Do not add CatBoost/XGBoost/TabICL unless user explicitly decides to spend time/credit.

## Suggested Artifact Integrity Checklist

Once the actual `kaggle_artifacts_upload.zip` is available locally:

- unzip or list contents
- verify required files exist
- compare `feature_list.txt` length is 222
- confirm `blend_weights.json` sums to 1
- confirm model dirs:
  - `models/lightgbm-1/models.pkl`
  - `models/lightgbm-2/models.pkl`
  - `models/lightgbm-3/models.pkl`
- confirm `run_metrics.json` has:
  - `overall_abs_rmse`
  - `feature_count`
  - `anti_leakage`
  - `compatibility.drop_in_for_existing_notebook == true`
- confirm zip does not include competition data files:
  - `*__horizontal_well.csv`
  - `*__typewell.csv`
  - `sample_submission.csv`

## Likely Next Command After Artifact Download

This depends on where the downloaded artifact is placed. Do not run until the actual artifact path is known.

Possible local inspection command:

```powershell
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = "C:\path\to\kaggle_artifacts_upload.zip"
[IO.Compression.ZipFile]::OpenRead($zip).Entries | Select-Object FullName,Length | Sort-Object FullName | Format-Table -AutoSize
```

Possible inference self-check requires a Kaggle-like `/kaggle/input` layout or a small adaptation/wrapper. Do not modify the production inference script unless necessary; prefer staging the artifact in the expected layout.

## Current Best Answer To "Does It Look Solid?"

Yes structurally:
- completed Azure run
- full data
- correct 222 features
- no missing feature-list entries
- GroupKFold by well
- anti-leakage checks
- artifact manifest
- package zip
- drop-in inference compatibility

But model strength is moderate:
- CV `10.57`
- worst well `59.07`
- not clearly enough to beat a `~9.6` public LB baseline

So the artifact is worth inference self-checking, but not worth another retrain without a specific local improvement.

## Final Operating Rule

Default branch now:

**v1 artifact validation and inference packaging.**

Everything else stays blocked unless the user explicitly reopens it.
