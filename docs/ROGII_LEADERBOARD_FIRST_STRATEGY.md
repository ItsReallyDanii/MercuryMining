# ROGII Leaderboard-First Strategy

Last updated: 2026-05-30.

Purpose: lock the post-v2 strategy before any more code, training, Azure runs, or Kaggle submissions.

## Current State

The known-good mainline is the v1 public-artifact-style pipeline.

Confirmed anchors:

- Full Azure v1 CV RMSE: `10.5703`.
- Kaggle public LB from the current v1 artifact submission: about `10.392`.
- Full Azure v1 run used `773` train wells, `3,783,989` rows, `222` features, and `3` LightGBM families.
- The current v1 artifact is drop-in compatible with `inference/rogii-rolling_inference_only.py`.
- v2 candidate ranker, sequence CNN, anchored DTW, path solver, and NCC branches failed their gates and are closed.

Strategic interpretation:

- v1 is not a winning solution yet, but it is a valid, reproducible, leaderboard-tested artifact line.
- v2 did not produce a local improvement over anchor or v1 and should not be expanded.
- Public notebooks and repos provide a method map, not one clean template.
- The highest-upside direction is v1.5: keep the v1 feature/inference base, add public-method model stacking and tightly scoped source-linked feature deltas.

## Locked Decisions

1. Preserve v1 as the known-good mainline.
   - Do not rewrite `train.py`.
   - Do not rewrite `inference/rogii-rolling_inference_only.py`.
   - Do not change the existing Azure v1 artifact or its feature list in place.

2. Close v2 as an experiment branch.
   - Do not continue candidate ranking.
   - Do not continue sequence CNN.
   - Do not continue anchored DTW.
   - Do not continue standalone path/NCC solvers unless a public method explicitly justifies a tiny extracted feature.

3. Treat v1 as already containing the core physics formula family.
   - Public strategy notes emphasize `tvt_formula = -Z + ANCC + b_well`.
   - Direct `ANCC` is train-only, so the inference-safe form must use imputed/spatial/dense formation proxies.
   - v1 already computes this family through `tvtF_*`, `tvtFw_*`, `tvtF50_*`, `tvt_dense_d`, `tvt_densew_d`, and `tvt_dense50_d`.
   - Evidence: `inference/rogii-rolling_inference_only.py` builds `-z_ev + form_ev + b_*` and `-z_ev + dense_ancc + b_*`; `artifacts/baseline_feature_list.txt` includes those features.

4. Optimize for leaderboard performance with traceability.
   - The objective is best possible Kaggle public/private LB score.
   - The method must remain reproducible enough to rerun, debug, compare, and defend.
   - Public notebooks and artifacts may be used as competition-legal baselines or method references.
   - Blind public CSV copying is not allowed.

5. Every submission must be traceable.
   - Required chain: source method -> code/artifact -> `submission.csv` -> LB score.
   - The chain must include source URL/ref, exact local files, artifact inputs, expected CV/local behavior, Kaggle result, and rollback condition.

## Source Ledger

Local repo sources:

- `train.py`
- `inference/rogii-rolling_inference_only.py`
- `rogii_pipeline/features.py`
- `rogii_pipeline/training.py`
- `rogii_pipeline/artifacts.py`
- `artifacts/baseline_feature_list.txt`
- `docs/PUBLIC_NOTEBOOK_AUDIT.md`
- `docs/LLM_HANDOFF_ROGII.md`

Local Azure artifact evidence:

- `C:\Users\slyki\OneDrive\Desktop\azure\downloaded_kaggle_artifacts\run_metrics.json`
- `C:\Users\slyki\OneDrive\Desktop\azure\downloaded_kaggle_artifacts\artifact_manifest.json`
- `C:\Users\slyki\OneDrive\Desktop\azure\downloaded_kaggle_artifacts\feature_list.txt`

Local public notebook sources:

- `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb`
- `public_kaggle_code/gr_outlier/gr-features-outlier-detection-rogii-wellbore.ipynb`
- `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb`
- `public_kaggle_code/hill_climbing/wellbore-geology-prediction-hill-climbing.ipynb`
- `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb`
- `public_kaggle_code/h_blend_v1/rogii-h-blend-v1.ipynb`
- `public_kaggle_code/anchored_seq_cnn/rogii-v13-anchored-seq-cnn-inference.ipynb`
- `public_kaggle_code/ultra_sub9/rogii-ultra-sub-9-rmse.ipynb`

External method references:

- `https://github.com/vamseeachanta/kaggle-rogii-2026`
- `https://github.com/vamseeachanta/kaggle-rogii-2026/blob/main/docs/plans/WAY-FORWARD.md`
- `https://github.com/vamseeachanta/kaggle-rogii-2026/blob/main/docs/decisions.md`
- `https://github.com/ykaya-jp/ROGII/blob/a959b29ac0479805ec1c19c01962e20978e6b39d/docs/strategy/winning-strategy.dense.md`
- Local translated copy: `C:\Users\slyki\Downloads\converted (51).html`

## Public Method Read

The strongest public-family pattern is not a new standalone solver. It is a tree/ensemble stack over many geosteering signals:

- residual target from anchor
- formation-plane / dense formation proxies
- PF and beam path estimates
- multi-scale NCC / self-correlation
- DTW / stochastic DTW / DWT GR features
- anchor-zone slope and trajectory context
- LightGBM, CatBoost, XGBoost, HistGradientBoosting
- NNLS, Ridge, median, or hill-climbed OOF blending
- postprocessing and smoothing in TVT space

This means v1 is directionally close to the high-scoring public stack. The missing pieces are mainly:

- model-family diversity beyond LightGBM
- stronger OOF blend optimization
- a small set of public v4 feature deltas
- reproducible public-artifact leaderboard baselines

## Next Scoring Direction

The next line is v1.5, not v2.

v1.5 should:

- preserve v1 feature semantics and artifact discipline
- add CatBoost, XGBoost, and possibly HistGradientBoosting model families
- add OOF blending methods: inverse-RMSE baseline, NNLS/Ridge, stochastic hill-climb, median/simple average diagnostics
- add only source-linked features that are inference-safe and public-method justified
- produce Kaggle-ready artifacts with manifest metadata for sources, model families, blend method, and dependency versions

Public artifact baselines should run in parallel as benchmark submissions only when source-linked and competition-legal.

## Blocked Work

Blocked until explicitly unblocked:

- Azure training
- Kaggle submissions
- full all-well local training
- v2 implementation work
- sequence CNN work
- new model-stack flags or v1.5 code
- public CSV copying without source/artifact lineage

## Unblock Criteria

Kaggle submission can be unblocked only when:

- `docs/SUBMISSION_LEDGER.md` has an entry for the candidate
- the artifact/code path is documented
- the generated `submission.csv` passes format checks
- the rollback condition is clear

Azure can be unblocked only when:

- local v1.5 evidence beats v1 by at least `0.3` RMSE on a meaningful validation slice, or
- a public source-linked artifact baseline scores below `9.5` LB and the Azure run is explicitly a replica/extension of that method

