# ROGII Submission Ledger

<<<<<<< Updated upstream
Last updated: 2026-06-01.
=======
Last updated: 2026-05-31.
>>>>>>> Stashed changes

Purpose: every Kaggle submission must be traceable from source method to code/artifact to `submission.csv` to LB result. This file is mandatory before any further Kaggle submission.

## Submission Rules

No blind public CSV copying.

Allowed:

- submitting our own generated artifact output
- submitting a public notebook/artifact baseline if the notebook, dataset/model artifacts, and local execution path are documented
- submitting a blend only if every component prediction has a source ledger entry

Not allowed:

- downloading a public `submission.csv` and submitting it without runnable source/artifact lineage
- submitting a file when the model/artifact source is unknown
- submitting an edited CSV without the generating command or notebook
- submitting variants that differ only by undocumented manual changes

Required trace:

`source method -> local code/notebook -> artifact inputs -> submission.csv -> Kaggle LB score -> decision`

## Current Baseline Entry

| Field | Value |
|---|---|
| Ledger ID | `v1_azure_jolly_frame_b1srycy9mg` |
| Status | submitted / baseline-valid |
| Source method | local v1 public-artifact-style LightGBM stack |
| Source files | `train.py`, `inference/rogii-rolling_inference_only.py`, `rogii_pipeline/features.py`, `rogii_pipeline/training.py`, `rogii_pipeline/artifacts.py`, `artifacts/baseline_feature_list.txt` |
| Artifact path | `C:\Users\slyki\OneDrive\Desktop\azure\downloaded_kaggle_artifacts` |
| Artifact run | Azure job `jolly_frame_b1srycy9mg`, display `rogii-lgbm-training` |
| Training CV | `10.5703` RMSE, GroupKFold by well, 773 wells, 3,783,989 rows |
| Feature count | `222` |
| Model families | `lightgbm-1`, `lightgbm-2`, `lightgbm-3` |
| Blend | inverse-RMSE-like weights from family CV |
| Postprocess | alpha `1.01`, tau `0.0`, w_pf `0.0`, Savitzky-Golay window `21`, polyorder `3` |
| Inference path | Kaggle notebook using uploaded `downloaded-kaggle-artifacts` dataset and `inference/rogii-rolling_inference_only.py` |
| Submission file | user-downloaded `submission (5).csv` |
| Format check | passed: 14,151 rows, columns `id,tvt`, no nulls, no duplicate ids |
| Public LB | about `10.392` |
| Decision | Valid baseline, not competitive enough for top LB |
| Rollback | Keep as known-good mainline artifact |

## Candidate Ledger Template

Copy this block for every new candidate before submission.

```text
Ledger ID:
Status: planned | generated | submitted | rejected | archived

Source method:
Source URL/ref:
Local source files:
Public notebook folder, if any:
Artifact inputs:
Artifact hashes or manifest:
Dependency changes:

Training/CV:
Validation method:
Local CV/result:
Known caveats:
Leakage/distribution risk:

Generation command or Kaggle notebook:
Submission path:
Format checks:
Prediction stats:

Kaggle public LB:
Kaggle private LB:
Decision:
Rollback condition:
Notes:
```

## Planned Candidate Queue

### Candidate 1: public DWT/PF/beam/tree artifact baseline

| Field | Value |
|---|---|
| Ledger ID | `public_dwt_based_artifact_baseline` |
<<<<<<< Updated upstream
| Status | artifact-found / blocked-pending-source-linked-DWT-smoke |
=======
| Status | artifact-found / blocked-missing-hill-climbing-package |
>>>>>>> Stashed changes
| Source method | public DWT/PF/beam/tree ensemble with CatBoost and hill-climb/postprocess |
| Source ref | `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb` |
| Kaggle notebook id | `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based` |
| Public artifact source | `ravaghi/wellbore-geology-prediction-artifacts` |
| Kernel/package source | `packagemanager/pm-119017611-at-05-13-2026-06-30-43` |
| Required public artifacts | `data/train.csv` optional cache; `models/lightgbm-{1,2,3}/models.pkl`; `models/lightgbm-{1,2,3}/oof_preds.pkl`; `models/catboost-{1,2,3}/models.pkl`; `models/catboost-{1,2,3}/oof_preds.pkl` |
| Local source files | source notebook present; generated source mirror `9_251_rogii_wellbore_geology_prediction_dwt_based.py` present |
| Local artifact status | required `ravaghi/wellbore-geology-prediction-artifacts` files found locally under `public_artifacts/ravaghi`; includes `data/train.csv`, `lightgbm-{1,2,3,4}`, and `catboost-{1,2,3}` model/OOF folders |
<<<<<<< Updated upstream
| Current blocker | `hill-climbing==0.1.8` was installed earlier and `from hill_climbing import Climber` passed; blocker is no exact source-linked DWT smoke/full inference verification yet |
=======
| Current blocker | `hill_climbing.Climber` dependency is imported by source but missing from active `.venv` and not found in `public_artifacts/ravaghi`; no exact source-linked local inference run performed |
>>>>>>> Stashed changes
| Expected generation path | Kaggle notebook with competition input plus `ravaghi/wellbore-geology-prediction-artifacts`; or local run after `kaggle datasets download -d ravaghi/wellbore-geology-prediction-artifacts -p public_artifacts\ravaghi --unzip` |
| Expected output | `submission.csv` |
| Required format checks | row count equals sample submission; columns exactly `id,tvt`; no nulls; no duplicate ids; prediction min/mean/max/std; first 5 rows |
| Purpose | Benchmark a source-linked public stack near the 9.x LB family |
| Expected value | High LB calibration value; potential v1.5 template |
| Risk | If public model folders are missing, notebook falls back to full LightGBM/CatBoost training, which is currently disallowed |
| Submit condition | Notebook runs from attached sources and generated CSV passes format checks |
| Rollback | If artifact cannot be verified, output path is opaque, or notebook attempts full training, do not submit |
| Latest run report | `docs/PUBLIC_DWT_BASELINE_RUN_REPORT.md` |

### Candidate 2: public drift/NCC/tree method baseline

| Field | Value |
|---|---|
| Ledger ID | `public_drift_ncc_tree_baseline` |
<<<<<<< Updated upstream
| Status | artifact-search-negative / idea-only / not smokeable |
=======
| Status | planned |
>>>>>>> Stashed changes
| Source method | drift target, NCC, formation KNN, beam/PF, DWT, XGB/CatBoost/HGB, NNLS blend |
| Source ref | `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb` |
| Public claim | writeup reports best LB `8.905` |
| Purpose | Identify exact deltas from v1 and, if artifacts exist, benchmark LB |
| Expected value | Very high if reproducible |
<<<<<<< Updated upstream
| Risk | Required model/util artifacts were not found after local + Kaggle discovery |
| Proof | `docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md` |
| Submit condition | blocked unless a new complete source-linked artifact package appears |
=======
| Risk | Requires model/util artifacts not clearly bundled in pulled source |
| Submit condition | Required model directory and feature columns are located and documented |
>>>>>>> Stashed changes
| Rollback | If artifact lineage is missing, use method only, no submission |

### Candidate 2A: public hill-climbing output reference

| Field | Value |
|---|---|
| Ledger ID | `public_hill_climbing_output_reference` |
| Status | generated/reference only, not submitted |
| Source method | public DWT/PF/beam/tree ensemble with hill-climbing blend/postprocess |
| Source ref | `ravaghi/wellbore-geology-prediction-hill-climbing` |
| Artifact source | `ravaghi/wellbore-geology-prediction-artifacts` |
| Output source | downloaded Kaggle `results.zip` |
| Local zip path | `C:\Users\slyki\Downloads\results.zip` |
| Extracted folder | `output/public_hill_climbing_reference/` |
| Reference submission path | `output/public_hill_climbing_reference/submission.csv` |
| Format check | passed: 14,151 rows; columns exactly `id,tvt`; 0 null `tvt`; 0 duplicate `id`; ID order matches sample |
| Prediction stats | min `11589.856935499174`; mean `11904.505503930752`; max `12237.23077470723`; std `279.51161721132746` |
| Extracted artifacts | `models/lightgbm-1..3`, `models/catboost-1..3`, OOF files, `catboost_info`, one result image |
| Missing from results.zip | `data/train.csv`; `hill_climbing` source/package |
| Local rerun attempt | installed `hill-climbing==0.1.8`; import passed; path-adapted copy created at `output/public_hill_climbing_reference/local_rerun/run_dwt_local.py`; command timed out after 15 minutes; no local rerun CSV generated |
| Comparison to rerun | not performed because local rerun did not produce `submission.csv` |
| Submission condition | explicit user approval only; do not submit as blindly copied CSV; prefer Kaggle source rerun match first |
| Run report | `docs/PUBLIC_HILL_CLIMBING_REFERENCE_MANIFEST.md` |
| Rollback | If source rerun cannot reproduce or lineage is considered insufficient, keep as reference only |

### Candidate 3: v1.5 public-stack local artifact

| Field | Value |
|---|---|
| Ledger ID | `v1_5_public_tree_stack` |
| Status | planned |
| Source method | our v1 features plus public tree-stack/model-blend deltas |
| Source refs | v1 repo, public `dwt_based`, public `drift_ncc_tree`, public `ultra_sub9` |
| Planned changes | CatBoost/XGBoost/HGB families, OOF stack/hill-climb blend, DWT GR, estimator divergence, short-slope features |
| Expected value | Highest reproducible path if local CV improves |
| Risk | Runtime and artifact compatibility |
| Local gate | beat v1 by at least `0.25` RMSE on 50/100-well local validation, then target `>=0.3` full-CV improvement before Azure |
| Submit condition | Generated artifact manifest includes source refs and model-family metadata |
| Rollback | If local validation does not beat v1, archive and keep v1 mainline |

<<<<<<< Updated upstream
### Candidate 4: drift/NCC/tree artifact smoke

| Field | Value |
|---|---|
| Ledger ID | `public_drift_ncc_tree_artifact_smoke` |
| Status | artifact-search-negative / idea-only / not smokeable |
| Source method | drift target, multi-scale NCC, GR xcorr, formation-plane/dense ANCC analogs, PF/beam priors, DWT GR features, XGB/CatBoost/HGB weighted blend |
| Source ref | `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb` |
| Kaggle notebook id | `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` |
| Public claim | best LB `8.905` ft RMSE in notebook markdown |
| Required artifacts | `utils.py`, `feature_cols.json`, `train_gt.parquet`, KNN joblibs, OOF arrays, XGB/CB/HGB fold models, `blend_weights.json` |
| Current blocker | exhaustive discovery found no complete package; `iathar/rogii-wellbore-models` contains only small `.pkl` folds and lacks required files |
| Proof | `docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md` |
| Planned smoke | blocked; do not re-search or smoke unless a new source appears |
| Submit condition | blocked unless full artifact lineage is found, then 1-2 well smoke passes under 20-minute cap and full source rerun produces format-valid CSV |
| Rollback | If required model artifacts remain opaque, treat as idea-only and do not submit |

### Candidate 5: PF/Beam/TabICL inference stack

| Field | Value |
|---|---|
| Ledger ID | `public_pf_beam_tabicl_inference_stack` |
| Status | planned / idea-only-pending-artifacts |
| Source method | PF/beam/geology feature stack with LightGBM, CatBoost, TabICL contexts, saved linear stack |
| Source ref | `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb` |
| Kaggle notebook id | `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl` |
| Required artifacts | `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror`, artifact manifest, feature cols, TabICL wheel/checkpoint/context packs |
| Current blocker | required public datasets are not available locally; TabICL/context packs are opaque until inspected |
| Planned smoke | only after manifest and TabICL files are present; artifact-only inference with training disabled |
| Submit condition | every component artifact and stack coefficient has ledger lineage |
| Rollback | If TabICL/context artifacts are opaque or missing, keep idea-only |

### Candidate 5A: SunnyWu physical/PF model smoke

| Field | Value |
|---|---|
| Ledger ID | `public_sunnywu_physical_pf_smoke` |
| Status | local-smoke-passed / overlap-only / hidden-unvalidated / no-submission |
| Source method | source-only physical-contact model for train-overlap wells plus hidden-well likelihood-weighted particle filter in `TVT + Z` latent coordinate; beam ensemble diagnostic computed but not used for hidden final prediction |
| Source ref | `public_kaggle_code/sunnywu_physical_model/rogii-wellbore-tvt-physical-model.py` |
| Kaggle notebook id | `sunnywu27/rogii-wellbore-tvt-physical-model` |
| Required artifacts | none beyond competition train/test CSVs |
| Smoke script | `output/sunnywu_physical_model_smoke/run_sunnywu_physical_smoke.py` |
| Smoke CSV | `output/sunnywu_physical_model_smoke/smoke_submission.csv` |
| Smoke report | `output/sunnywu_physical_model_smoke/smoke_report.json` |
| Runtime | `100.4s` wall / `87.10s` script |
| Rows | `9,850` |
| Selected wells | `000d7d20` -> train-overlap / visible / physical path; `00bbac68` -> train-overlap / visible / forced PF diagnostic path |
| Format checks | columns `id,tvt`; null `tvt` count `0`; duplicate `id` count `0` |
| Training/model-load check | no training/model-load path detected |
| Current blocker | no true hidden-only local test well existed; PF hidden-only leaderboard behavior remains unvalidated |
| Planned smoke | complete locally; next smoke would need a real hidden-only test environment, likely Kaggle-side, and separate approval |
| Audit doc | `docs/SUNNYWU_PHYSICAL_MODEL_AUDIT.md` |
| Submit condition | not submission-ready; do not submit or full-run until hidden-only behavior is validated and separately approved |
| Rollback | If hidden-only smoke fails, exceeds cap, or depends on train labels, do not pursue as submission lane |

### Candidate 6: anchored seq-CNN public artifact

| Field | Value |
|---|---|
| Ledger ID | `public_anchored_seq_cnn_artifact` |
| Status | planned / blocked-missing-model-source |
| Source method | anchored sequence CNN plus DTW/z-physics alternates |
| Source ref | `public_kaggle_code/anchored_seq_cnn/rogii-v13-anchored-seq-cnn-inference.ipynb` |
| Kaggle notebook id | `scottweeden/rogii-v13-anchored-seq-cnn-inference` |
| Required artifacts | model source `scottweeden/rogii-tvt-anchored-seq-cnn/PyTorch/default/1`, `model.pkl`, `test_table_for_regressionLearner.csv` |
| Current blocker | model artifact not present locally |
| Planned smoke | artifact-only if `model.pkl` and pre-engineered test table are obtained |
| Submit condition | source artifact lineage and format checks pass |
| Rollback | If model artifact remains unavailable, do not pursue |

### Candidate 7: h-blend public ensemble

| Field | Value |
|---|---|
| Ledger ID | `public_h_blend_v1_component_ensemble` |
| Status | planned / blocked-component-ledger |
| Source method | heuristic/weighted blend of multiple public component submissions/models |
| Source ref | `public_kaggle_code/h_blend_v1/rogii-h-blend-v1.ipynb` |
| Kaggle notebook id | `nina2025/rogii-h-blend-v1` |
| Required artifacts | `nina2025/rogii-03`, `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror`, component outputs |
| Current blocker | component predictions are not individually ledgered; blending public outputs is disallowed until every component has source lineage |
| Submit condition | every component has ledger entry and independent format/source validation |
| Rollback | Skip if component lineage remains opaque |

### Candidate 8: source missing public references

| Field | Value |
|---|---|
| Ledger ID | `public_missing_source_references` |
| Status | planned / blocked-source-not-pulled |
| Source refs | `ravaghi/wellbore-geology-prediction-lightgbm`; `romantamrazov/rogii-super-solution-lb-top-3` |
| Current blocker | source notebooks are not present under `public_kaggle_code/`; exact paths, artifacts, fit/load cells, and submission writes cannot be audited |
| Submit condition | none until sources are pulled and audited |
| Rollback | Do not use claims or CSVs without pulled source and ledger |

=======
>>>>>>> Stashed changes
## Blocked Until Ledger Entry Exists

- any Kaggle submission
- any blend of public predictions
- any public artifact baseline submission
- any v1.5 artifact submission

## Minimum Format Check For Any Submission

Before submission, record:

- row count equals sample submission
- columns exactly `id,tvt`
- no null `tvt`
- no duplicate `id`
- prediction min/mean/max/std
- first 5 rows
- generating code/notebook path
