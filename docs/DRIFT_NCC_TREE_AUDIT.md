# Drift/NCC/Tree Audit

Last updated: 2026-06-01.

Candidate: `mitchgansemer/drift-targeting-ncc-tree-based-rogii-wellbore`

Source: `public_kaggle_code/drift_ncc_tree/drift-targeting-ncc-tree-based-rogii-wellbore.ipynb`

Scope: static audit only. No training, no full run, no submission.

## Status

Conclusion: artifact-search-negative / idea-only / not smokeable.

The notebook is a writeup plus artifact-backed inference path. It claims best LB `8.905 ft RMSE` and describes offline training/tuning notebooks, but the local pulled source does not include the required `rogii-wellbore-models` artifact package.

State update: `docs/DRIFT_NCC_TREE_ARTIFACT_DISCOVERY.md` is the proof record for the artifact search. Exhaustive local + Kaggle discovery found no complete package. `iathar/rogii-wellbore-models` is incomplete and lacks the required `feature_cols.json`, `utils.py`, `train_gt.parquet`, KNN joblibs, OOF arrays, blend weights, and XGB/CB/HGB fold artifacts.

## Source Claim And Method Progression

The opening markdown claims:

```text
Best LB: 8.905 ft RMSE
Baseline: Predict last_anchor_tvt unchanged -> OOF 15.91
R3: Drift target (TVT - last_anchor_tvt) + GR xcorr + formation KNN -> OOF 14.99
R6: 163 features, multi-scale NCC, formation plane-fit KNN, beam/PF variants, Optuna tuning, NNLS blend -> OOF 10.01, LB 9.410
R11: + HistGradientBoosting, NNLS XGB+CB+HGB blend -> OOF 9.85, LB 8.905
```

Setup note:

```text
the rogii-wellbore-models dataset must be attached
```

This is the central local blocker.

## Target Formulation

Target is drift/residual from anchor, not absolute TVT.

Evidence:

```text
cell 5 lines 3-6:
gt = pd.read_parquet(MODEL_DIR / 'train_gt.parquet')
y_tvt = gt['TVT'].values.astype(np.float32)
last_anchor_tvt = gt['last_anchor_tvt'].values.astype(np.float32)
drift = y_tvt - last_anchor_tvt
```

Inference converts drift back to TVT:

```text
cell 32 lines 17-18:
final_drift = sg_smooth_wells(blend_drift, test_df)
final_tvt = final_drift + test_df['last_anchor_tvt'].values.astype(np.float32)
```

Assessment: this is a major methodological delta versus absolute TVT tree modeling and is likely one reason the method is stronger than current v1.

## NCC / GR Alignment Logic

Setup constants:

```text
cell 1 lines 54-61:
XCORR_WINDOW = 100
XCORR_RADIUS = 50.0
XCORR_STEP = 1.0
XCORR_STRIDE = 10
ANCHOR_TAIL = 200
NCC_RADIUS = 150.0
NCC_HALFWIDTHS = (8, 15, 25)
NCC_TEMP = 10.0
```

Demo NCC function:

```text
cell 7 lines 1-13:
def ncc_match(hw_window, tw_gr, tw_tvt, seed_tvt, radius=150.0):
    mask = (tw_tvt >= seed_tvt - radius) & (tw_tvt <= seed_tvt + radius)
    ...
    corrs = [Pearson-style normalized dot product]
    return best typewell TVT at correlation peak
```

Feature-building calls:

```text
cell 28 line 199: xcorr_tvt, xcorr_conf = gr_xcorr_batch(...)
cell 28 lines 216-220: ncc_tvt, ncc_conf = multi_scale_ncc(... search_radius=NCC_RADIUS, half_widths=NCC_HALFWIDTHS, temperature=NCC_TEMP)
cell 28 lines 225-229: ncc_anchor_tvt, ncc_anchor_conf = multi_scale_ncc_anchor(... half_widths=NCC_HALFWIDTHS)
```

Feature families include:

```text
cell 14 line 8: GR xcorr + NCC family
cell 28 lines 458-459: ncc_form_blend, ncc_form_delta
```

Assessment: unlike our failed v2 NCC ranking, this method does not rely on NCC alone. NCC is one feature family inside a drift-targeted tree stack with formation/PF/beam/divergence features.

## DWT / Wavelet Features

DWT is present as v4 feature engineering.

Evidence:

```text
cell 29 lines 27-40:
def _compute_dwt(gr, wavelet='db4', n_levels=5):
    coeffs = pywt.wavedec(gr_c, wavelet, mode='periodization', level=n_levels)
    approx = pywt.waverec(...)
    detail = rolling RMS detail energy
```

Outputs:

```text
cell 29 lines 48-50:
gr_dwt_approx5
gr_dwt_detail_energy
gr_dwt_residual
```

Assessment: DWT is a signal descriptor, not the primary path selector.

## PF / Beam / Path Logic

Utilities are imported from the required artifact package:

```text
cell 1 lines 37-42:
gr_xcorr_batch, multi_scale_ncc, multi_scale_ncc_anchor,
FormationKNN, FormationPlaneKNN, RowKNN, DenseANCCImputer,
visible_gr_shift_fit, viterbi_tvt, particle_filter_tvt, particle_filter_ancc,
learn_z_beta, BEAM_VARIANTS, PF_VARIANTS
```

Feature builder calls:

```text
cell 28 lines 257-258:
for name, emit_s, move_s in BEAM_VARIANTS:
    path = viterbi_tvt(...)

cell 28 lines 271-272:
for name, mom, gr_s, jit_s in PF_VARIANTS:
    est = particle_filter_tvt(...)

cell 28 line 281:
pf_ancc_tvt, pf_ancc_std = particle_filter_ancc(...)
```

Assessment: PF/beam are not final raw predictions. They become drift/path priors and disagreement features consumed by the tree model.

## Formation-Plane / Dense ANCC / Analog Features

KNN artifacts loaded at startup:

```text
cell 1 lines 75-78:
formation_plane_knn = joblib.load(MODEL_DIR / 'formation_plane_knn.joblib')
formation_knn = joblib.load(MODEL_DIR / 'formation_knn.joblib')
row_knn = joblib.load(MODEL_DIR / 'row_knn.joblib')
dense_imputer = joblib.load(MODEL_DIR / 'dense_imputer.joblib')
```

Feature groups:

```text
cell 14 lines 5-7:
Formation KNN (TVT physics)
b_well offsets
Row/Dense ANCC KNN
```

Formation physics demo:

```text
cell 9 lines 13-19:
b_well = median(anchor['TVT'] + anchor['Z'] - ancc_anchor)
tvt_phys = -evzone['Z'] + ancc_eval + b_well
```

Assessment: this is a key difference from our failed path/NCC branches. The method anchors structural physics with analog formation surfaces.

## Model Families

Inference-loaded model families:

```text
cell 31:
xgb_fold{i}.json
cb_fold{i}.cbm
hgb_fold{i}.joblib
```

Offline training pattern is documented, not executed in final inference:

```text
cell 18 lines 17-24:
m = xgb.XGBRegressor(...).fit(...)
hgb = HistGradientBoostingRegressor(...)
hgb.fit(...)
joblib.dump(hgb, f'models/hgb_fold{fold_i}.joblib')
```

Best params are loaded from artifacts:

```text
cell 18 lines 2-3:
xgb_drift_best_params.json
cb_drift_best_params.json
```

Assessment: artifact-only smoke is possible only if the model package exists. Training is explicitly offline and should not be triggered locally.

## Blend Method

Saved weights:

```text
cell 22 lines 1-7:
with open(MODEL_DIR / 'blend_weights.json') as f:
    BLEND_WEIGHTS = json.load(f)
blend_oof = sum(BLEND_WEIGHTS.get(k, 0.0) * oof_drift[k] for k in ['xgb', 'cb', 'hgb'])
```

Inference:

```text
cell 32 lines 2-4:
drift_preds = {'xgb': xgb_test_drift, 'cb': cb_test_drift, 'hgb': hgb_test_drift}
blend_drift = sum(BLEND_WEIGHTS.get(k, 0.0) * v for k, v in drift_preds.items())
```

Constraints: markdown calls the R6/R11 blend NNLS, implying non-negative least squares, but the exact optimizer is not included in the inference cells. Treat constraints as likely non-negative but not fully proven from the pulled source.

## CV Split

GroupKFold by well is explicit:

```text
cell 16 lines 1-11:
groups_arr = gt['well_id'].values
gkf = GroupKFold(n_splits=5)
...
Overlap = 0 in every fold: no well leaks between train and val.
```

Assessment: this matches public discussion signals that standard GroupKFold by well correlates with LB.

## Artifact Requirements

Required local/Kaggle artifact package must contain:

- `utils.py`
- `feature_cols.json`
- `train_gt.parquet`
- `formation_plane_knn.joblib`
- `formation_knn.joblib`
- `row_knn.joblib`
- `dense_imputer.joblib`
- `xgb_drift_best_params.json`
- `cb_drift_best_params.json`
- `xgb_oof_v4.npy`
- `cb_oof_v4.npy`
- `hgb_oof_v4.npy`
- `blend_weights.json`
- `xgb_fold0.json` through `xgb_fold4.json`
- `cb_fold0.cbm` through `cb_fold4.cbm`
- `hgb_fold0.joblib` through `hgb_fold4.joblib`

Current local search did not find these source-linked artifacts under `public_artifacts/` or the repo, except unrelated local/v1 artifacts and Python package files.

## Exact Mount Paths

Model artifact discovery:

```text
cell 1 lines 21-27:
MODEL_DIR = Path('models')
if _ON_KAGGLE:
    for _root, _dirs, _files in os.walk('/kaggle/input'):
        if 'feature_cols.json' in _files:
            MODEL_DIR = Path(_root)
            break
```

Competition data:

```text
cell 1 lines 48-51:
utils.DATA_DIR = Path('/kaggle/input/competitions/rogii-wellbore-geology-prediction')
utils.TRAIN_DIR = utils.DATA_DIR / 'train'
utils.TEST_DIR = utils.DATA_DIR / 'test'
```

## Submission Write

```text
cell 33 lines 1-14:
submission = test_df[['well_id', 'row_index']].copy()
submission['id'] = well_id + '_' + row_index
submission['tvt'] = final_tvt.astype(np.float32)
submission.to_csv('submission.csv', index=False)
```

Potential issue: sample submission check reads `rogii-wellbore-geology-prediction/sample_submission.csv`, not the `utils.DATA_DIR` path. In a local smoke, we should enforce our own sample-format check.

## 1-2 Well Smoke Feasibility

Feasible only after artifacts are located.

Smoke design:

1. Locate artifact folder containing `feature_cols.json`.
2. Import artifact `utils.py`.
3. Load KNN joblibs and feature columns.
4. Select one or two test wells.
5. Run `build_features` for those wells.
6. Apply `add_v4_features`.
7. Load five XGB, five CB, and five HGB fold artifacts.
8. Predict drift for the subset.
9. Apply saved `blend_weights.json`.
10. Apply Savitzky-Golay smoothing.
11. Write subset smoke CSV and report row stats.

Smoke cap: 20 minutes, kill at 25 minutes.

Training guard:

- Monkey-patch/guard `.fit`, `xgb.XGBRegressor.fit`, `HistGradientBoostingRegressor.fit`, and any training script import.
- Do not execute cell 18 training comments as code.

## Smoke Blockers

Current blockers:

- `rogii-wellbore-models` dataset/source not present locally.
- `utils.py` missing.
- `feature_cols.json` missing.
- KNN artifacts missing.
- fold models missing.
- OOF arrays and `train_gt.parquet` missing.

This is not runnable locally yet.

## Hidden Intermediate Blockers

High:

- `utils.py` is not just a helper; it defines loaders, feature functions, KNN classes, PF/beam implementations, constants, and geometry helpers.
- `train_gt.parquet` and OOF arrays are required for CV evidence and blend verification.
- Model artifacts are required for no-training inference.

## Reproducibility Classification

Current classification: artifact-search-negative / idea-only / not smokeable.

Reason:

- Source is present and detailed.
- Inference path is clear and artifact-backed.
- CV is honest GroupKFold by well.
- Artifact package is not present locally or on Kaggle after the documented discovery pass.
- `iathar/rogii-wellbore-models` is incomplete and cannot satisfy the notebook's inference path.

## Execution Recommendation

Do not execute drift/NCC/tree next. Do not re-search artifacts unless a new source appears.

Keep the audit as a method blueprint for drift target, NCC/ANCC, DWT, formation-plane/dense analogs, and PF/beam priors. It is not a runnable candidate under current constraints.
