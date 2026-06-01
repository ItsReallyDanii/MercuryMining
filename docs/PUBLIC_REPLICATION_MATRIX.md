# Public Replication Matrix

Last updated: 2026-06-01.

Scope: static audit only. No training, no full notebook run, no Kaggle submission, no v1 modification, and no public-output blending.

Strategic context:

- Hill-climbing public artifact lane is smoke-validated as an artifact-load reference lane.
- Mitch drift/NCC/tree artifact discovery is now negative: `docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md` found no complete required package locally or on Kaggle.
- The public solution family is alignment/path/artifact-heavy, not generic booster-heavy.
- Recurring motifs: GroupKFold by well, DWT/wavelet GR features, NCC/GR alignment, drift/residual targeting, beam/PF TVT priors, formation-plane/dense ANCC analogs, constrained blending.
- Every candidate must pass a 1-2 well artifact-only smoke before any full rerun.

## Summary Ranking

| Role | Candidate | Decision |
|---|---|---|
| Best next smoke candidate | `sunnywu27/rogii-wellbore-tvt-physical-model` | Source-only physical/PF script, no external artifacts, no `.fit`; smokeable on 1-2 wells. |
| Best full-rerun candidate | `ravaghi/wellbore-geology-prediction-hill-climbing` | Artifact lane is validated; one full Kaggle source rerun is defensible for provenance. |
| Best idea-only candidate | `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` | Highest-upside audited method, but artifact-search-negative / idea-only / not smokeable. |
| Skip/block for now | missing `romantamrazov/rogii-super-solution-lb-top-3`, missing `ravaghi/wellbore-geology-prediction-lightgbm` | Source not pulled locally, cannot audit line-level behavior. |

## Matrix

### 1. `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based`

| Field | Finding |
|---|---|
| Name / slug | `nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based` |
| Notebook source path | `public_kaggle_code/dwt_based/9-251-rogii-wellbore-geology-prediction-dwt-based.ipynb` |
| Public score claim | title claims `9.251`; notebook emits artifact/load CV values when run |
| Metric label | RMSE on `tvt`, reported as ft RMSE / OOF RMSE |
| Required datasets | `ravaghi/wellbore-geology-prediction-artifacts`; competition `rogii-wellbore-geology-prediction`; kernel package `packagemanager/pm-119017611-at-05-13-2026-06-30-43` |
| License status | unclear-pending-review |
| Kaggle mount paths | `/kaggle/input/competitions/rogii-wellbore-geology-prediction`; `/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts` |
| Expected artifact paths | `data/train.csv`; `models/lightgbm-{1,2,3}/models.pkl`; `models/lightgbm-{1,2,3}/oof_preds.pkl`; `models/catboost-{1,2,3}/models.pkl`; `models/catboost-{1,2,3}/oof_preds.pkl` |
| Artifact paths present locally | yes under `public_artifacts/ravaghi`; `hill-climbing==0.1.8` now installed locally |
| Hidden intermediates required | package source for `hill_climbing`; otherwise mostly explicit artifacts |
| Artifact bloat risk | high: `data/train.csv` is about 7.4 GB |
| Training fallback paths | cell 10 line 21 calls `lgb.train(...)` after missing model folder; cell 12 line 21 calls `m.fit(...)` for CatBoost fallback; cell 5 lines 1-3 load `data/train.csv`, else builds full train features |
| Full-train-cache dependency | yes; narrowable for smoke to target/postprocess columns, but full inference needs feature column list and OOF target alignment |
| Runtime estimate | smoke likely similar to hill-climbing lane, about 15-20 min if full train cache read is needed; full Kaggle runtime unknown but lower than TabICL |
| Submission write | cell 21 line 9: `sub[['id', 'tvt']].to_csv("submission.csv", index=False)` |
| CV split | `GroupKFold(n_splits=5)` in cell 2 |
| Blend type | `hill_climbing.Climber` plus Optuna postprocess |
| Blend constraints | `allow_negative_weights=False` in cell 15 |
| Reproducibility risk | medium: artifacts present, but full path still depends on public package/source compatibility |
| Expected upside | medium-high: title score 9.251; overlaps hill-climbing family and v1 feature family |
| Next action | smoke if needed after hill-climbing provenance; otherwise use as method reference |

Evidence snippets:

```text
cell 2 lines 2-3: dataset_path = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
cell 2 line 6: cv = GroupKFold(n_splits=n_splits)
cell 10 lines 2-5: joblib.load(path / "models.pkl"); joblib.load(path / "oof_preds.pkl")
cell 15 lines 1-9: Climber(... allow_negative_weights=False ...).fit(oof_preds, y)
cell 18 line 16: study.optimize(objective, n_trials=500, n_jobs=-1)
```

### 2. `ravaghi/wellbore-geology-prediction-hill-climbing`

| Field | Finding |
|---|---|
| Name / slug | `ravaghi/wellbore-geology-prediction-hill-climbing` |
| Notebook source path | `public_kaggle_code/hill_climbing/wellbore-geology-prediction-hill-climbing.ipynb` |
| Public score claim | user-observed public score around `9.430`; reference `results.zip` validated |
| Metric label | RMSE on `tvt`, ft RMSE / OOF RMSE |
| Required datasets | `ravaghi/wellbore-geology-prediction-artifacts`; competition; kernel package `packagemanager/pm-118770072-at-05-11-2026-11-59-04` |
| License status | unclear-pending-review |
| Kaggle mount paths | `/kaggle/input/competitions/rogii-wellbore-geology-prediction`; `/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts` |
| Expected artifact paths | same as DWT/hill artifact family: `data/train.csv`, `models/lightgbm-1..3`, `models/catboost-1..3`, OOF files |
| Artifact paths present locally | yes under `public_artifacts/ravaghi` and extracted `output/public_hill_climbing_reference/models` |
| Hidden intermediates required | public `hill-climbing==0.1.8`; installed and import passes |
| Artifact bloat risk | high due to 7.4 GB train feature cache |
| Training fallback paths | cell 11 line 47 `lgb.train(...)`; cell 14 lines 39-40 `CatBoostRegressor(...); m.fit(...)`; cell 6 lines 1-5 train cache fallback builds full features |
| Full-train-cache dependency | yes; smoke narrowed to target/postprocess columns and one test well |
| Runtime estimate | one-well smoke `16m21s`; full Kaggle shown about `2h20` on T4 x2 |
| Submission write | cell 25 line 9: `sub[['id','tvt']].to_csv("submission.csv", index=False)` |
| CV split | `GroupKFold(n_splits=5)` |
| Blend type | `hill_climbing.Climber` plus Optuna postprocess |
| Blend constraints | `allow_negative_weights=True` in cell 18 |
| Reproducibility risk | low-medium: smoke validated artifact load/predict/Climber/postprocess; full local rerun timed out |
| Expected upside | medium: known reference public output, but not top-tier versus drift/NCC/tree claims |
| Next action | full-rerun only if provenance for reference CSV is needed; otherwise stop optimizing locally |

Evidence snippets:

```text
cell 11 lines 2-6: if model folder exists, load models.pkl and oof_preds.pkl
cell 14 lines 39-40: m = CatBoostRegressor(**params); m.fit(...)
cell 18 lines 1-9: Climber(... allow_negative_weights=True ...).fit(oof_preds, y)
cell 22 line 17: study.optimize(objective, n_trials=500, n_jobs=-1)
```

### 3. `ravaghi/wellbore-geology-prediction-lightgbm`

| Field | Finding |
|---|---|
| Name / slug | `ravaghi/wellbore-geology-prediction-lightgbm` |
| Notebook source path | not present in `public_kaggle_code/` |
| Public score claim | not verified locally |
| Metric label | expected RMSE on `tvt`; not verified |
| Required datasets | unknown |
| License status | unclear-pending-review |
| Kaggle mount paths | unknown |
| Artifact paths expected | unknown |
| Artifact paths present locally | no source-linked path identified |
| Hidden intermediates required | unknown |
| Artifact bloat risk | unknown |
| Training fallback paths | cannot inspect; source missing |
| Full-train-cache dependency | unknown |
| Runtime estimate | unknown |
| Submission write | unknown |
| CV split | unknown |
| Blend type | unknown |
| Blend constraints | unknown |
| Reproducibility risk | high due to missing source |
| Expected upside | low until source is pulled |
| Next action | blocked; pull source before audit |

### 4. `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore`

| Field | Finding |
|---|---|
| Name / slug | `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore` |
| Notebook source path | `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb` |
| Public score claim | markdown claims best LB `8.905 ft RMSE` |
| Metric label | RMSE on `tvt`, ft RMSE; notebook reports OOF TVT RMSE and LB |
| Required datasets | competition plus `rogii-wellbore-models` per markdown setup note; metadata does not expose clean slug |
| License status | unclear-pending-review |
| Kaggle mount paths | scans `/kaggle/input` for a folder containing `feature_cols.json`; sets competition path to `/kaggle/input/competitions/rogii-wellbore-geology-prediction` |
| Expected artifact paths | `feature_cols.json`, `utils.py`, `train_gt.parquet`, KNN joblibs, OOF arrays, XGB/CB/HGB fold models, blend weights |
| Artifact paths present locally | no; exhaustive local + Kaggle discovery found no complete package; proof: `docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md` |
| Hidden intermediates required | yes: `utils.py`, precomputed KNNs, `train_gt.parquet`, fold models, OOF arrays |
| Artifact bloat risk | medium-high |
| Training fallback paths | cell 18 documents training pattern only, not executed in inference; real training happens offline in `scripts/save_v4_fold_models.py` |
| Full-train-cache dependency | not in same 7.4 GB CSV form; requires `train_gt.parquet` and model artifact package |
| Runtime estimate | smoke should be under 20 min if artifacts exist; full training claimed about 3 hours offline; full inference likely moderate |
| Submission write | cell 33 line 14: `submission.to_csv('submission.csv', index=False)` |
| CV split | `GroupKFold(n_splits=5)`, explicit no-overlap check |
| Blend type | fixed saved weighted blend from `blend_weights.json`; markdown calls NNLS for R6/R11 |
| Blend constraints | likely non-negative from NNLS/writeup, but exact optimizer not in inference cell |
| Reproducibility risk | high; artifact-search-negative after local + Kaggle discovery |
| Expected upside | high: claimed LB 8.905 and method deltas are aligned with public winning-family motifs |
| Next action | idea-only; do not re-search artifacts unless a new source appears |

Evidence snippets:

```text
cell 0 line 3: **Best LB: 8.905 ft RMSE**
cell 0 line 13: Drift target (`TVT − last_anchor_tvt`) + GR xcorr + formation KNN
cell 1 lines 21-26: scan /kaggle/input for feature_cols.json and set MODEL_DIR
cell 1 lines 75-78: joblib.load formation_plane_knn, formation_knn, row_knn, dense_imputer
cell 18 lines 17-24: documented XGB/CatBoost/HGB training loop pattern
cell 31 lines 7,12,16: load xgb_fold{i}.json, cb_fold{i}.cbm, hgb_fold{i}.joblib
```

Discovery status:

```text
docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md: iathar/rogii-wellbore-models is incomplete; required files remain missing, including feature_cols.json, utils.py, train_gt.parquet, KNN joblibs, OOF arrays, blend_weights.json, and XGB/CB/HGB fold models.
```

### 5. `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl`

| Field | Finding |
|---|---|
| Name / slug | `kojimar/rogii-inference-stack-with-pf-beam-and-tabicl` |
| Notebook source path | `public_kaggle_code/pf_beam_tabicl/rogii-inference-stack-with-pf-beam-and-tabicl.ipynb` |
| Public score claim | not explicit in local static audit |
| Metric label | expected RMSE on `tvt`; inference notebook |
| Required datasets | `thbdh5765/rogii-v10-fresh-artifacts`; `needless090/rogii-tabicl-mirror`; competition |
| License status | unclear-pending-review |
| Kaggle mount paths | auto-discovers `/kaggle/input/**/sample_submission.csv`; scans `/kaggle/input` for artifact `manifest.json`, TabICL wheel/checkpoint |
| Expected artifact paths | artifact `manifest.json`, `feature_cols.json`, LGB/CatBoost entries, TabICL contexts/checkpoints/wheel |
| Artifact paths present locally | no explicit local copy of required public datasets found |
| Hidden intermediates required | yes: TabICL contexts, wheel, checkpoint, saved stack config |
| Artifact bloat risk | high |
| Training fallback paths | intended inference-only; artifact route raises if manifest or TabICL assets missing; other code can build train/test caches if not in inference-only mode |
| Full-train-cache dependency | not necessarily if artifact inference route is complete; feature construction still builds test features |
| Runtime estimate | metadata/papermill showed about 93 minutes and failed in captured run; GPU T4 expected |
| Submission write | cell 28 writes `sub[["id", "tvt"]].to_csv(OUT, index=False)` |
| CV split | artifact manifest/fold entries; training CV not fully inspectable from inference notebook |
| Blend type | saved linear stack plus optional exact coordinate-overlap blend |
| Blend constraints | stack coefficients loaded from config; constraints unknown |
| Reproducibility risk | high due to opaque TabICL/context packs and GPU/runtime fragility |
| Expected upside | high as an idea lane, but not a first smoke lane |
| Next action | idea-only until required datasets are explicit locally |

### 6. `romantamrazov/rogii-super-solution-lb-top-3`

| Field | Finding |
|---|---|
| Name / slug | `romantamrazov/rogii-super-solution-lb-top-3` |
| Notebook source path | not present in `public_kaggle_code/` |
| Public score claim | not verified locally |
| Metric label | expected RMSE on `tvt`; not verified |
| Required datasets | unknown |
| License status | unclear-pending-review |
| Kaggle mount paths | unknown |
| Artifact paths expected | unknown |
| Artifact paths present locally | no |
| Hidden intermediates required | unknown |
| Artifact bloat risk | unknown |
| Training fallback paths | cannot inspect |
| Full-train-cache dependency | unknown |
| Runtime estimate | unknown |
| Submission write | unknown |
| CV split | unknown |
| Blend type | unknown |
| Blend constraints | unknown |
| Reproducibility risk | high until source is pulled |
| Expected upside | high if claim/source exists, but currently un-auditable |
| Next action | blocked; pull notebook source before planning |

### 7. `raunakdey07/rogii-ultra-sub-9-rmse`

| Field | Finding |
|---|---|
| Name / slug | `raunakdey07/rogii-ultra-sub-9-rmse` |
| Notebook source path | `public_kaggle_code/ultra_sub9/rogii-ultra-sub-9-rmse.ipynb` |
| Public score claim | title claims sub-9 RMSE; local metadata has dataset source `ravaghi/wellbore-geology-prediction-artifacts` |
| Metric label | RMSE on `tvt`; notebook OOF/postprocess RMSE |
| Required datasets | `ravaghi/wellbore-geology-prediction-artifacts`; competition |
| License status | unclear-pending-review |
| Kaggle mount paths | `/kaggle/input/competitions/rogii-wellbore-geology-prediction`; `/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts` |
| Expected artifact paths | same train cache path; code trains LGB/Cat/XGB rather than artifact-loading models |
| Artifact paths present locally | train cache available, but notebook is training-oriented |
| Hidden intermediates required | none obvious beyond dataset, but full model training required |
| Artifact bloat risk | high |
| Training fallback paths | cell 8 trains LGB, CatBoost, and XGBoost via `.fit`/`lgb.train`; cell 10 Optuna postprocess |
| Full-train-cache dependency | yes |
| Runtime estimate | not suitable for smoke under no-training rule |
| Submission write | cell 10 writes `sub[['id','tvt']].to_csv(OUT, index=False)` |
| CV split | GroupKFold |
| Blend type | custom stochastic hill climbing |
| Blend constraints | weights clipped to `[0,1]` and renormalized |
| Reproducibility risk | high under current rules because it trains |
| Expected upside | high claim, but not artifact-only |
| Next action | skip for now; use as method reference only |

### 8. `scottweeden/rogii-v13-anchored-seq-cnn-inference`

| Field | Finding |
|---|---|
| Name / slug | `scottweeden/rogii-v13-anchored-seq-cnn-inference` |
| Notebook source path | `public_kaggle_code/anchored_seq_cnn/rogii-v13-anchored-seq-cnn-inference.ipynb` |
| Public score claim | not visible in static audit |
| Metric label | expected RMSE on `tvt` |
| Required datasets/models | model source `scottweeden/rogii-tvt-anchored-seq-cnn/PyTorch/default/1`; competition |
| License status | unclear-pending-review |
| Kaggle mount paths | scans `/kaggle/input/**/sample_submission.csv` and `/kaggle/input/**/model.pkl` |
| Expected artifact paths | `model.pkl`; `test_table_for_regressionLearner.csv` |
| Artifact paths present locally | no source-linked model artifact found |
| Hidden intermediates required | yes: pre-engineered test table and model pickle |
| Artifact bloat risk | medium |
| Training fallback paths | inference notebook, no obvious training path in static markers |
| Full-train-cache dependency | no, uses pre-engineered test table if artifact present |
| Runtime estimate | low if model artifact present; GPU metadata enabled |
| Submission write | cell 12 writes `submission.csv`, plus alternates `alt_seq.csv`, `alt_zphysics.csv`, `alt_blend.csv` |
| CV split | not in inference notebook |
| Blend type | median alternate of DTW/seq/z-physics; primary says DTW typewell inversion |
| Blend constraints | median alternate; primary not blended |
| Reproducibility risk | medium-high due to missing model artifact locally |
| Expected upside | medium; local seq CNN branch failed, but public artifact may differ |
| Next action | blocked until model source artifact is downloaded |

### 9. `mitchgansemer/gr-features-outlier-detection-rogii-wellbore`

| Field | Finding |
|---|---|
| Name / slug | `mitchgansemer/gr-features-outlier-detection-rogii-wellbore` |
| Notebook source path | `public_kaggle_code/gr_outlier/gr-features-outlier-detection-rogii-wellbore.ipynb` |
| Public score claim | none; appears companion/diagnostic to drift/NCC/tree |
| Metric label | not primarily a submission notebook |
| Required datasets | same model artifact style as drift/NCC tree if executed |
| License status | unclear-pending-review |
| Kaggle mount paths | scans `/kaggle/input` for `feature_cols.json`; competition path set under `/kaggle/input/competitions/...` |
| Expected artifact paths | same as drift/NCC tree |
| Artifact paths present locally | no |
| Hidden intermediates required | yes |
| Artifact bloat risk | medium |
| Training fallback paths | same documented offline training snippets as drift/NCC tree |
| Full-train-cache dependency | no 7.4 GB CSV, but requires `train_gt.parquet`/artifacts |
| Runtime estimate | audit-only |
| Submission write | not primary |
| CV split | GroupKFold in companion cells |
| Blend type | diagnostic, not primary |
| Blend constraints | not applicable |
| Reproducibility risk | high until model artifacts found |
| Expected upside | medium as diagnostics for drift/NCC/tree |
| Next action | audit-only after drift/NCC artifact acquisition |

### 10. `nina2025/rogii-h-blend-v1`

| Field | Finding |
|---|---|
| Name / slug | `nina2025/rogii-h-blend-v1` |
| Notebook source path | `public_kaggle_code/h_blend_v1/rogii-h-blend-v1.ipynb` |
| Public score claim | not explicit in static audit |
| Metric label | expected RMSE on `tvt`; blend/submission notebook |
| Required datasets | `nina2025/rogii-03`, `thbdh5765/rogii-v10-fresh-artifacts`, `needless090/rogii-tabicl-mirror`, competition |
| License status | unclear-pending-review |
| Kaggle mount paths | `/kaggle/input/datasets/nina2025/rogii-03/`; `/kaggle/working/`; multiple embedded model branches discover `/kaggle/input/...` |
| Expected artifact paths | multiple component submissions/models from attached datasets |
| Artifact paths present locally | no explicit local full set |
| Hidden intermediates required | yes, multiple component outputs |
| Artifact bloat risk | high |
| Training fallback paths | embedded model cells include fit/training-like code; blend cells combine outputs |
| Full-train-cache dependency | branch-dependent |
| Runtime estimate | high/unclear |
| Submission write | cell 23: `df.to_csv('submission.csv',index=False)` |
| CV split | mixed embedded branches; not a clean single CV path |
| Blend type | hand-weighted/heuristic `h_blend` across component submissions |
| Blend constraints | component weights; exact constraints branch-specific |
| Reproducibility risk | high due to component opacity and multiple datasets |
| Expected upside | medium-high as ensemble idea, but not acceptable until every component has ledger lineage |
| Next action | skip until component predictions are individually ledgered |

### 11. `sunnywu27/rogii-wellbore-tvt-physical-model`

| Field | Finding |
|---|---|
| Name / slug | `sunnywu27/rogii-wellbore-tvt-physical-model` |
| Notebook source path | `public_kaggle_code/sunnywu_physical_model/rogii-wellbore-tvt-physical-model.py` |
| Public score claim | not visible in pulled metadata/source; source comments claim local hidden-test-style average `4.71 ft`, but this is not a verified Kaggle LB claim |
| Metric label | expected RMSE on `tvt` |
| Required datasets | competition only |
| License status | unclear-pending-review |
| Kaggle mount paths | `/kaggle/input/rogii-wellbore-geology-prediction`; `/kaggle/input/competitions/rogii-wellbore-geology-prediction`; fallback search for `/kaggle/input/**/sample_submission.csv` |
| Expected artifact paths | none |
| Artifact paths present locally | not applicable; no external model artifacts required |
| Hidden intermediates required | no |
| Artifact bloat risk | low |
| Training fallback paths | none found; no `.fit`, joblib/pickle/torch/model-load path in source |
| Full-train-cache dependency | no |
| Runtime estimate | 1-2 well smoke likely minutes but PF uses 128 seeds x 500 particles; cap at 20 min, kill at 25; full runtime unverified |
| Submission write | script lines 335-336: `submission = pd.DataFrame(rows)` and `submission.to_csv('submission.csv', index=False)` |
| CV split | none; public script is inference/physical-model only |
| Blend type | no learned blend; final hidden-well output uses PF-only despite also computing a beam ensemble |
| Blend constraints | not applicable |
| Reproducibility risk | medium: source-only and artifact-free, but quality claim is not independently verified and method uses post-PS `Z` |
| Expected upside | medium-high as executable PF/physical baseline; more directly useful now than artifact-blocked Mitch |
| Next action | run 1-2 well no-training smoke copy |

## Current Execution Policy

- Do not run any full notebook.
- Do not train.
- Do not submit.
- Do not blend public outputs unless each component has a ledger entry.
- Drift/NCC/tree is idea-only until a new complete artifact source appears.
- SunnyWu physical/PF is the next executable smoke lane.
