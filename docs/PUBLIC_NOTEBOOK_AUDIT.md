# Public Notebook Audit

Inspection date: 2026-05-29.

Scope: local source under `public_kaggle_code/`. This audit did not execute notebooks, train models, run Azure, or submit to Kaggle. Findings are based on checked-in notebook JSON and `kernel-metadata.json`.

## Current Local Context

- v1/reference is still stronger than all current v2 experiments.
- v2 candidate generation has useful oracle signal, but learned candidate selection failed to beat `anchor_constant`.
- local `seq_debug` failed: best sequence variant was worse than anchor.
- `rank_fix` failed to beat anchor: best `anchor_gate` RMSE was `12.628144` vs `anchor_constant` `12.548308`.
- Azure and Kaggle remain blocked.

## Files Inspected

- `public_kaggle_code/kernels_score_ascending.csv`
- `public_kaggle_code/kernels_score_ascending_50.csv`
- `public_kaggle_code/anchored_seq_cnn/kernel-metadata.json`
- `public_kaggle_code/anchored_seq_cnn/rogii-v13-anchored-seq-cnn-inference.ipynb`
- `public_kaggle_code/drift_ncc_tree/kernel-metadata.json`
- `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb`
- `public_kaggle_code/dwt_based/kernel-metadata.json`
- `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb`
- `public_kaggle_code/gr_outlier/kernel-metadata.json`
- `public_kaggle_code/gr_outlier/gr-features-outlier-detection-rogii-wellbore.ipynb`
- `public_kaggle_code/h_blend_v1/kernel-metadata.json`
- `public_kaggle_code/h_blend_v1/rogii-h-blend-v1.ipynb`
- `public_kaggle_code/hill_climbing/kernel-metadata.json`
- `public_kaggle_code/hill_climbing/wellbore-geology-prediction-hill-climbing.ipynb`
- `public_kaggle_code/pf_beam_tabicl/kernel-metadata.json`
- `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb`
- `public_kaggle_code/ultra_sub9/kernel-metadata.json`
- `public_kaggle_code/ultra_sub9/rogii-ultra-sub-9-rmse.ipynb`
- Local comparison files: `artifacts/baseline_feature_list.txt`, `docs/V2_ABLATION_AND_PATH_PLAN.md`, `outputs/v2_ablation/rank_fix_decision_report.md`, `outputs/v2_ablation/seq_decision_report.md`

## Summary Matrix

| Folder | Public title/ref | Core method | Validation observed | External artifacts |
|---|---|---|---|---|
| `anchored_seq_cnn` | `scottweeden/rogii-v13-anchored-seq-cnn-inference` | Artifact-backed anchored 1D CNN residual inference plus simple Z-physics and DTW inversion alternates. Final code writes DTW as primary submission. | Notebook markdown reports 5-fold well-grouped RMSE `12.69` on full 404-well table. No training code present. | `scottweeden/rogii-tvt-anchored-seq-cnn/PyTorch/default/1` model source, `model.pkl`, pre-engineered test table. |
| `drift_ncc_tree` | `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` | Writeup/inference for drift-from-anchor tree model with NCC, KNN formation features, anchor-zone features, sequence estimators, DWT, HGB/XGB/CatBoost/NNLS. | Explicit `GroupKFold(n_splits=5)` and OOF methodology. Uses saved `hgb_fold*.joblib` in inference. | Notebook expects local `models`/utils structure or embedded package manager state; metadata has no public model source. |
| `gr_outlier` | `mitchgansemer/gr-features-outlier-detection-rogii-wellbore` | Same broad drift/NCC/tree stack, framed around GR feature engineering and per-well outlier analysis. | Explicit `GroupKFold(n_splits=5)` and OOF methodology. | Same model/util dependency pattern as `drift_ncc_tree`; metadata has no public model source. |
| `dwt_based` | `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based` | Artifact-backed DWT/PF/beam/DTW feature stack with LightGBM, CatBoost, hill climbing, Optuna postprocessing. | `GroupKFold`; uses saved `models.pkl` and `oof_preds.pkl`. | `ravaghi/wellbore-geology-prediction-artifacts`; package manager kernel source. |
| `hill_climbing` | `ravaghi/wellbore-geology-prediction-hill-climbing` | Similar artifact-backed PF/beam/tree stack, emphasizing hill-climbing blend and postprocessing. | `GroupKFold`; uses saved model and OOF artifacts. | `ravaghi/wellbore-geology-prediction-artifacts`; package manager kernel source. |
| `h_blend_v1` | `nina2025/rogii-h-blend-v1` | Meta-blend of multiple public notebooks/submissions, including v10 artifacts, TabICL mirror, PF/beam stacks, and exact coordinate-overlap blend. | Mixed; embedded source sections include `GroupKFold`, but final notebook is primarily inference/blending. | `nina2025/rogii-03`, `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror`. |
| `pf_beam_tabicl` | `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl` | Artifact-backed inference stack with PF, beam, dense/formation imputers, TabICL, optional exact coordinate overlap blend. | No model training CV in the inspected inference notebook. | `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror`; GPU/T4 recommended by metadata. |
| `ultra_sub9` | `raunakdey07/rogii-ultra-sub-9-rmse` | Full-looking DTW/PF/beam/NCC/KNN/tree ensemble with LightGBM/CatBoost/XGBoost, hill climbing, Optuna. | `GroupKFold`; notebook runtime metadata shows completed local Kaggle run. | `ravaghi/wellbore-geology-prediction-artifacts`. |

## Per-Notebook Details

### anchored_seq_cnn

Title/ref:
- `Rogii v13 anchored seq-CNN inference`
- `scottweeden/rogii-v13-anchored-seq-cnn-inference`

Core method:
- Loads a pretrained `model.pkl` and pre-engineered `test_table_for_regressionLearner.csv`.
- Defines a small 4-layer 1D ConvNet: Conv1d 64, Conv1d 64, Conv1d 32, Conv1d 1.
- Predicts residual over an anchor: `TVT = tvt_anchor + shrink * pred_resid`.
- Also computes two non-NN alternatives:
  - Z-physics: `anchor + (z_at_anchor - z_now)`.
  - DTW-style typewell inversion: per-row windowed GR template matched against typewell GR within +/-300 ft of anchor using windowed SAD.
- The final cell writes `submission.csv = DTW prediction`, with `alt_seq.csv` and `alt_zphysics.csv` alternatives.

Feature families:
- Moving anchor from forward-filled `TVT_input`.
- Position-from-anchor: rows and MD since anchor, cumulative lateral distance.
- GR imputation, rolling GR means, GR derivatives.
- Z trajectory derivatives and anchor-relative Z.
- Typewell GR/slope at anchor; GR delta from typewell at anchor; inferred TVT delta from GR/slope.
- DTW/windowed GR match to typewell around anchor.

Validation:
- Notebook markdown reports 5-fold well-grouped mean RMSE `12.69` on full 404-well train table.
- The pulled source is inference-only; training split code is not present.

Inference/submission:
- Finds competition data and `model.pkl` under Kaggle inputs.
- Loads pre-engineered test table from model artifact.
- Builds features, runs CNN residual inference, computes Z-physics and DTW alternatives.
- Writes `submission.csv` as DTW inversion in the inspected source.

Artifacts:
- Model source: `scottweeden/rogii-tvt-anchored-seq-cnn/PyTorch/default/1`.
- Requires `model.pkl` and `test_table_for_regressionLearner.csv`.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes, residual from moving anchor.
- NCC/correlation: no explicit NCC; uses SAD window matching.
- DWT/wavelet: no.
- Anchored sequence model: yes.
- PF/beam/path logic: no PF/beam; simple DTW-style local inversion.
- TabICL: no.
- Hill climbing/blending: informal median/alternative strategy comments, but final writes DTW.
- Post-PS X/Y/Z trajectory: uses `Z` and anchor-relative Z.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: alternatives exist; final primary is not a trained ensemble.

Comparison to our repo:
- Our `seq_debug` tried to train a small sequence model locally, but did not reproduce the exact artifact training table or v13 feature set.
- Our v2 path/NCC work generated candidates and then tried to learn candidate selection. The public low-cost DTW method does not learn a ranker; it directly does local windowed GR matching around anchor and falls back to anchor.
- Our v2 did not test this exact simple anchored windowed-SAD DTW baseline.

What we are missing:
- Exact v13 feature engineering table and pretrained artifact.
- A local, no-training, per-row anchored DTW/SAD baseline with +/-300 ft search and typewell window length 25.

Did our v2 diverge:
- Yes. We overcomplicated the selection problem with path/NCC candidates and learned ranking before testing the simple direct anchored DTW inversion baseline.

### drift_ncc_tree

Title/ref:
- `Drift Targeting + NCC: Tree-based ROGII Wellbore`
- `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore`

Core method:
- Predicts drift from last known TVT, not absolute TVT directly.
- Uses GR cross-correlation/NCC around seed TVT, formation KNN, anchor-zone features, physics-informed sequence estimates, DWT features, and tree models.
- Inference loads saved fold models such as `hgb_fold{fold_i}.joblib`.

Feature families:
- Anchor and drift features.
- NCC match around seed TVT.
- Formation/KNN spatial features from training formation columns.
- Tail slope and anchor-zone summaries.
- PF/beam-like sequence estimators via imported utilities.
- DWT/wavelet features.
- Postprocessing with smoothing.

Validation:
- Explicit `GroupKFold(n_splits=5)`.
- Notebook warns that row-wise KFold leaks per-well patterns and that GroupKFold OOF is the stopping criterion.

Inference/submission:
- Builds train/test features through `build_features`.
- Loads saved models.
- Smooths drift per well and writes `submission.csv`.

Artifacts:
- Metadata has no explicit model source; code expects local `models`/utils/package state.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes.
- NCC/correlation: yes.
- DWT/wavelet: yes.
- Anchored sequence model: no.
- PF/beam/path logic: yes, through utilities/features.
- TabICL: no.
- Hill climbing/blending: NNLS blend.
- Post-PS X/Y/Z trajectory: likely yes via spatial/KNN/physics features.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- v1 already resembles this family more than v2: PF, beam, dense/spatial, DWT-like, tree model, artifact pack.
- Our v2 NCC implemented candidate generation but not the broader drift-feature tree stack.

What we are missing:
- The exact public utility package/model artifacts for this notebook.
- Potentially the explicit "predict drift, not TVT" framing in every tree objective, if v1 is not already doing it consistently.

Did our v2 diverge:
- Partly. Our NCC tried to select full paths, while this public method appears to turn NCC/path outputs into drift features for tree models.

### gr_outlier

Title/ref:
- `GR Features / Outlier Detection - ROGII Wellbore`
- `mitchgansemer/gr-features-outlier-detection-rogii-wellbore`

Core method:
- Same broad architecture as `drift_ncc_tree`, with emphasis on GR feature engineering and per-well outlier analysis.
- Uses NCC, formation KNN, anchor/slope features, physics sequence estimators, DWT, tree ensembles, NNLS, postprocessing.

Feature families:
- GR barcode/NCC features.
- Outlier/per-well diagnostics.
- Anchor drift and tail slopes.
- Spatial formation KNN.
- DWT/wavelet and sequence estimator features.

Validation:
- Explicit `GroupKFold(n_splits=5)`.
- OOF/per-well outlier analysis.

Inference/submission:
- Similar to `drift_ncc_tree`: build features, load saved models, smooth, write submission.

Artifacts:
- Same issue: code expects model/util state not provided as a clean public model source in metadata.

Method flags:
- GR outlier detection: yes.
- Drift targeting: yes.
- NCC/correlation: yes.
- DWT/wavelet: yes.
- Anchored sequence model: no.
- PF/beam/path logic: yes.
- TabICL: no.
- Hill climbing/blending: NNLS.
- Post-PS X/Y/Z trajectory: likely yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- Our repo has per-well diagnostics, but not a targeted GR-outlier triage path deciding when GR-derived alignments should be downweighted.

What we are missing:
- A cheap GR outlier/failure detector that can gate candidate/path methods before they hurt anchor.

Did our v2 diverge:
- Yes. `rank_fix` learned broad candidate selection, but the public framing suggests simpler per-well GR reliability/outlier detection may be the right gate.

### dwt_based

Title/ref:
- `9.251 ROGII-Wellbore Geology Prediction: DWT-based`
- `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based`

Core method:
- Artifact-backed feature/training notebook using PF, ANCC/PF trackers, beam search, multi-radius DTW, stochastic DTW, DWT/wavelet features, LightGBM, CatBoost, hill climbing, Optuna postprocessing.

Feature families:
- Formation tops and formation plane/dense imputers.
- Beam search path estimates.
- Particle filters.
- DTW multi-radius and stochastic DTW.
- DWT/wavelet transforms.
- Spatial KNN features.
- GR rolling/lag/lead features.
- Postprocessing fade-in/smoothing.

Validation:
- `GroupKFold`.
- Uses saved `models.pkl` and `oof_preds.pkl`.

Inference/submission:
- Loads artifact data under `ravaghi/wellbore-geology-prediction-artifacts`.
- Runs model inference and postprocessing.
- Writes `submission.csv`.

Artifacts:
- Dataset source: `ravaghi/wellbore-geology-prediction-artifacts`.
- Kernel source: package manager snapshot.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes, through delta features.
- NCC/correlation: some self-correlation/sequence matching.
- DWT/wavelet: yes.
- Anchored sequence model: no.
- PF/beam/path logic: yes.
- TabICL: no.
- Hill climbing/blending: yes.
- Post-PS X/Y/Z trajectory: yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- This is very close to v1. Our `artifacts/baseline_feature_list.txt` includes PF, beam, self-correlation, dense/spatial, DTW, DWT-like lag/lead/GR features, and LightGBM artifact training.

What we are missing:
- Exact public artifacts and postprocessing/hill-climbing recipe, not the concept.

Did our v2 diverge:
- v2 was intentionally separate; this public method validates that v1-style artifact trees are the stronger local branch.

### hill_climbing

Title/ref:
- `Wellbore Geology Prediction | Hill Climbing`
- `ravaghi/wellbore-geology-prediction-hill-climbing`

Core method:
- Similar PF/beam/tree artifact pipeline, with explicit hill-climbing blend and Optuna-style postprocessing.

Feature families:
- PF, ANCC, beam, formation/dense/spatial features.
- LightGBM and CatBoost model predictions.
- Postprocessed drift deltas.

Validation:
- `GroupKFold`.
- Uses saved model/OOF artifacts.

Inference/submission:
- Loads artifact train/test tables and models.
- Applies postprocessing and writes `submission.csv`.

Artifacts:
- `ravaghi/wellbore-geology-prediction-artifacts`.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes.
- NCC/correlation: likely through sequence features.
- DWT/wavelet: not as explicit as `dwt_based`.
- Anchored sequence model: no.
- PF/beam/path logic: yes.
- TabICL: no.
- Hill climbing/blending: yes.
- Post-PS X/Y/Z trajectory: yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- Again closer to v1 than v2. v1 should be preserved.

What we are missing:
- The exact hill-climbing/postprocessing coefficients and artifact lineage.

Did our v2 diverge:
- Yes; v2 did not focus on model-output blending/postprocessing.

### h_blend_v1

Title/ref:
- `ROGII | h-blend v1`
- `nina2025/rogii-h-blend-v1`

Core method:
- Meta-notebook that combines multiple public kernels/submissions/models:
  - v10 fresh artifact infer.
  - imitation LGB/XGB.
  - Roman Tamrazov solutions.
  - triple-signal beam/PF LightGBM.
  - EDA/leakage-risk discussion.
- Includes visualization/blend utilities and writes final `submission.csv`.

Feature families:
- Depends on embedded models. Includes PF/beam, TabICL mirror, spatial features, exact coordinate-overlap blend.

Validation:
- Mixed. Some embedded model sections use `GroupKFold`, but the notebook is mainly blending/inference.

Inference/submission:
- Reads predictions/artifacts from attached datasets and writes a blended submission.

Artifacts:
- `nina2025/rogii-03`
- `thbdh5765/rogii-v10-fresh-artifacts`
- `needless090/rogii-tabicl-mirror`

Method flags:
- GR outlier detection: possibly via components, not primary.
- Drift targeting: yes via components.
- NCC/correlation: likely via components.
- DWT/wavelet: likely via components.
- Anchored sequence model: no direct primary.
- PF/beam/path logic: yes.
- TabICL: yes.
- Hill climbing/blending: yes.
- Post-PS X/Y/Z trajectory: yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes, primary.

Comparison to our repo:
- This is not a clean methodology to implement locally; it is a public-submission/model blend.
- It also uses exact coordinate-overlap logic, which is high leakage-risk and should not be folded into our honest CV unless explicitly isolated.

What we are missing:
- External artifacts and model packages.
- A controlled, non-leaky blend harness of our own predictions.

Did our v2 diverge:
- Not directly comparable. This is ensemble plumbing, not a base method.

### pf_beam_tabicl

Title/ref:
- `ROGII: Inference Stack with PF, Beam and TabICL`
- `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl`

Core method:
- Artifact-backed inference stack with:
  - PF and beam features.
  - Formation-plane and dense ANCC imputers.
  - Multi-scale self-correlation.
  - TabICL inference.
  - Optional exact train-coordinate overlap blend.

Feature families:
- PF trackers.
- Beam search.
- Multi-scale self-correlation.
- Spatial KNN/formation plane.
- Dense ANCC imputation.
- TabICL predictions.
- Exact coordinate-overlap postprocess.

Validation:
- The inspected source is inference-focused; no local CV training loop was identified.

Inference/submission:
- Discovers attached artifact dirs, builds test feature table, loads config/artifact stack, runs TabICL/model stack, applies postprocessing and exact-overlap blend, writes `submission.csv`.

Artifacts:
- `thbdh5765/rogii-v10-fresh-artifacts`
- `needless090/rogii-tabicl-mirror`
- GPU/T4 execution path recommended by notebook notes.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes.
- NCC/correlation: yes, self-correlation.
- DWT/wavelet: not primary.
- Anchored sequence model: no.
- PF/beam/path logic: yes.
- TabICL: yes.
- Hill climbing/blending: artifact stack/blending.
- Post-PS X/Y/Z trajectory: yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- v1 already has PF/beam-style features, but not TabICL.
- TabICL requires external artifacts/mirror and GPU-oriented inference. Not credit-safe right now.

What we are missing:
- TabICL artifacts and exact model-stack config.

Did our v2 diverge:
- v2 did not address TabICL. This is not the right next local patch under the current constraints.

### ultra_sub9

Title/ref:
- `ROGII Ultra || Sub-9 RMSE`
- `raunakdey07/rogii-ultra-sub-9-rmse`

Core method:
- Full advanced stack claiming/subtitling sub-9.5 style method:
  - Sakoe-Chiba constrained DTW.
  - Stochastic DTW with Gumbel noise.
  - Beam search and particle filters.
  - Multi-scale NCC and spatial KNN.
  - LightGBM/CatBoost/XGBoost.
  - Hill climbing.
  - Optuna postprocessing.

Feature families:
- PF/beam/path features.
- DTW multi-radius/stochastic features.
- NCC/self-correlation.
- Spatial KNN.
- GR rolling/lag/lead.
- Formation features.
- Model ensemble and postprocessing.

Validation:
- `GroupKFold(n_splits=5)`.
- Notebook metadata shows a completed Kaggle runtime of about 579 seconds.

Inference/submission:
- Loads competition data and artifact dataset.
- Builds features, trains/loads model components, postprocesses, writes submission.

Artifacts:
- `ravaghi/wellbore-geology-prediction-artifacts`.

Method flags:
- GR outlier detection: not primary.
- Drift targeting: yes.
- NCC/correlation: yes.
- DWT/wavelet: no explicit DWT in title, but shares advanced sequence features with DWT family.
- Anchored sequence model: no.
- PF/beam/path logic: yes.
- TabICL: no.
- Hill climbing/blending: yes.
- Post-PS X/Y/Z trajectory: yes.
- TVT_input anchor: yes.
- Typewell GR/TVT: yes.
- Ensembling: yes.

Comparison to our repo:
- This is closest to our v1 feature universe and broader than our v2. The v1 baseline feature list already includes PF, beam, self-correlation, dense/spatial, DTW, GR windows/lags, and drift features.

What we are missing:
- Exact artifact-precomputed train table and postprocessing/ensemble recipe.
- Possibly stochastic DTW feature variance if v1 does not match it exactly.

Did our v2 diverge:
- Yes. v2 isolated path/NCC candidate selection, while the public high-scoring family treats path/DTW/PF outputs as many features in a tree ensemble and postprocesses deltas.

## Cross-Notebook Conclusions

Supported by inspected source:
- Standard `GroupKFold` by well is widely used in serious public notebooks.
- Strong public notebooks are mostly not pure path solvers. They combine many weak geosteering estimates as tree/ensemble features.
- v1 is methodologically closer to the public high-scoring DWT/PF/beam/tree family than the current v2 branches.
- The public anchored sequence notebook's reported CV (`12.69`) is not strong enough to justify continuing our failed local sequence branch.
- The public `anchored_seq_cnn` notebook contains a simple no-training DTW typewell inversion baseline that we have not tested exactly.
- Artifact-backed public notebooks are not directly reproducible locally without attached datasets/models.
- Exact coordinate-overlap blending appears in `h_blend_v1` and `pf_beam_tabicl`; it is high leakage-risk and should stay isolated from honest CV.

Plausible but not demonstrated:
- A simple anchored windowed-SAD DTW baseline may beat our current v2 path/NCC selector because it avoids learned candidate ranking.
- A GR outlier/reliability gate may be more useful than a broad candidate ranker.
- v1 could benefit from one small additional feature family if it is missing exact anchored DTW/SAD inversion features.

Speculative:
- Public artifact scores will transfer to our local validation if copied partially. The inspected notebooks often depend on model artifacts and postprocessing that are not fully present locally.

## What We Are Missing

Highest-confidence gaps:
- A local exact replica of the simple anchored DTW/windowed-SAD typewell inversion from `anchored_seq_cnn`.
- A GR reliability/outlier gate for deciding when GR/path estimates should be ignored.
- Public model artifacts for `anchored_seq_cnn`, `dwt_based`, `hill_climbing`, `h_blend_v1`, `pf_beam_tabicl`, and `ultra_sub9`.
- Clean separation of high leakage-risk exact coordinate-overlap logic from honest GroupKFold validation.

Lower-confidence gaps:
- Exact hill-climbing/postprocessing coefficients from public artifact stacks.
- TabICL inference stack and mirror artifacts.
- Exact stochastic DTW feature implementation and model blending if v1 does not already match it.

## Did v2 Misunderstand the Public Methods?

Yes, in two ways:

1. Candidate selection was overemphasized. Public high-scoring families generally do not ask one learned ranker to choose the one correct path. They expose many path/PF/DTW/NCC estimates as features to a tree/ensemble and postprocess drift.

2. The simplest anchored alignment baseline was skipped. The `anchored_seq_cnn` notebook's local DTW/SAD inversion is much simpler than our v2 path/NCC/ranker stack: window GR around each row, search typewell GR within +/-300 ft of anchor, choose minimum SAD, fall back to anchor.

## Audit Recommendation

Do not continue sequence CNN training.

Do not continue candidate-ranker v2 as currently designed.

Do not run Azure or Kaggle.

The only high-value local patch identified by this audit is a clean, no-training, honest GroupKFold diagnostic replica of the `anchored_seq_cnn` DTW/SAD typewell inversion baseline. It should be implemented separately from v1 first. If it beats anchor and/or improves worst wells under 25-50 well local validation, then consider adding its predictions/features to v1 as a small patch.
