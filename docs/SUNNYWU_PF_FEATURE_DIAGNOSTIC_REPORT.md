# SunnyWu PF Feature Diagnostic Report

Last updated: 2026-06-01.

Scope: bounded 25-well diagnostic only. LightGBM only. No Azure, no Kaggle submission, no full-dataset training, no v1 inference modification, no candidate submission CSV, no public-output blending.

## Inputs Read

- `docs/SUNNYWU_PF_FEATURE_SMOKE_REPORT.md`
- `docs/SUNNYWU_TO_V1_FEATURE_PORT_PLAN.md`
- `train_v1_5_sunny_pf_smoke.py`
- `rogii_pipeline/sunny_pf_features.py`

## Code Changes For Diagnostic

Created/updated diagnostic support only:

- `train_v1_5_sunny_pf_smoke.py`
  - added `--ablations`
  - added `--report-path`
  - added `A3_pruned_pf_disagreement_mag`
- `rogii_pipeline/sunny_pf_features.py`
  - added `DISAGREEMENT_MAG_ONLY_FEATURES`
  - fixed cached Sunny feature reads to preserve `id` and `well` as strings

Cache bug found:

- First freeze rerun failed because cached Sunny feature CSVs were read without string dtypes.
- Leading-zero well IDs such as `05948241` could be misread, causing merge misses.
- Patch: `pd.read_csv(csv_path, dtype={"id": str, "well": str})`.
- This was a feature-cache alignment bug, not a model result.

## Commands Run

Initial freeze diagnostic command failed before training due the cache dtype bug:

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_z_ablation_freeze_25w --cache-dir output\sunny_pf_feature_cache --max-train-wells 25 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pf_beam_disagreement,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_z_ablation_freeze_25w\report.md
```

Successful freeze rerun after cache dtype patch:

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_z_ablation_freeze_25w --cache-dir output\sunny_pf_feature_cache --max-train-wells 25 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pf_beam_disagreement,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_z_ablation_freeze_25w\report.md
```

Linear Z-mode run:

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_z_ablation_linear_25w --cache-dir output\sunny_pf_feature_cache --max-train-wells 25 --n-splits 5 --postps-z-mode linear --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pf_beam_disagreement,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_z_ablation_linear_25w\report.md
```

Drop Z-mode run:

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_z_ablation_drop_25w --cache-dir output\sunny_pf_feature_cache --max-train-wells 25 --n-splits 5 --postps-z-mode drop --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pf_beam_disagreement,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_z_ablation_drop_25w\report.md
```

## Fold Composition

Same 25 wells/folds were used for every run.

| Fold | Validation wells |
|---:|---|
| 0 | `000d7d20`, `01982c1d`, `0390d174`, `060ab2b8`, `09441b8d` |
| 1 | `02e7fe5a`, `052d64df`, `05948241`, `059c8f24`, `0955cd6c` |
| 2 | `015fe0d2`, `028d7b28`, `03a935ae`, `05a0ee4d`, `0849b4e2` |
| 3 | `00bbac68`, `00e12e8b`, `01869cd4`, `044af7d1`, `071d7b45` |
| 4 | `0498acab`, `06df5958`, `084d66f9`, `08fecf00`, `09053135` |

Original full A3 lost folds 1 and 4.

## Z-Mode Metrics

| Z mode | Ablation | Mean RMSE | Worst fold RMSE | Worst well RMSE | Fold wins vs A0 | Pass |
|---|---|---:|---:|---:|---:|---|
| freeze | A1 PF | 9.4426 | 13.7961 | 25.8741 | 4/5 | fail: worst-well regression |
| freeze | A3 full PF+beam+disagreement | 9.2339 | 12.4046 | 22.3869 | 3/5 | fail: fold stability |
| freeze | A3 pruned PF+disagreement magnitude | 9.2266 | 13.0405 | 24.4161 | 4/5 | pass |
| linear | A1 PF | 10.1363 | 15.2818 | 26.5568 | 2/5 | fail |
| linear | A3 full PF+beam+disagreement | 10.2413 | 15.1446 | 25.7235 | 1/5 | fail |
| linear | A3 pruned PF+disagreement magnitude | 9.8711 | 14.2941 | 24.6118 | 2/5 | fail |
| drop | A1 PF | 9.4426 | 13.7961 | 25.8741 | 4/5 | fail: worst-well regression |
| drop | A3 full PF+beam+disagreement | 9.2316 | 12.4605 | 22.4724 | 3/5 | fail: fold stability |
| drop | A3 pruned PF+disagreement magnitude | 9.2266 | 13.0405 | 24.4161 | 4/5 | pass |

Note: `drop` currently behaves like `freeze` in the implemented feature generator: post-PS `Z` is not used dynamically, but GR/typewell/anchor-derived PF features are still retained. This is useful as a masked-Z feature mode, but it is not a full feature-family drop.

## Fold Deltas Vs A0

### Freeze

| Ablation | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| A1 PF | -1.0942 | -0.1494 | -1.5174 | -0.4027 | +0.5124 |
| A3 full | -0.4063 | +0.0830 | -2.9089 | -0.1437 | +0.4971 |
| A3 pruned | -0.8860 | -0.5379 | -2.2730 | -0.2354 | +0.3640 |

### Linear

| Ablation | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| A1 PF | -0.1026 | +0.9592 | -0.0317 | -0.3790 | +0.4872 |
| A3 full | +0.5895 | +0.6435 | -0.1689 | +0.0211 | +0.4514 |
| A3 pruned | +0.0229 | +0.7032 | -1.0194 | -0.1291 | +0.3835 |

### Drop

| Ablation | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|---:|
| A1 PF | -1.0942 | -0.1494 | -1.5174 | -0.4027 | +0.5124 |
| A3 full | -0.4888 | +0.0370 | -2.8530 | -0.1434 | +0.4971 |
| A3 pruned | -0.8860 | -0.5379 | -2.2730 | -0.2354 | +0.3640 |

## Per-Well Findings

Worst wells in freeze run:

| Ablation | Worst well | RMSE |
|---|---|---:|
| A0 baseline | `03a935ae` | 24.5151 |
| A1 PF | `03a935ae` | 25.8741 |
| A3 full | `03a935ae` | 22.3869 |
| A3 pruned | `03a935ae` | 24.4161 |

Top A3 full improvements vs A0:

| Well | A3 RMSE | A0 RMSE | Delta |
|---|---:|---:|---:|
| `05a0ee4d` | 13.1562 | 20.8391 | -7.6829 |
| `0849b4e2` | 8.9068 | 11.2414 | -2.3347 |
| `0390d174` | 3.7656 | 5.9672 | -2.2016 |
| `071d7b45` | 10.2206 | 12.3846 | -2.1640 |
| `03a935ae` | 22.3869 | 24.5151 | -2.1281 |
| `09441b8d` | 9.0092 | 11.0611 | -2.0519 |
| `015fe0d2` | 11.1762 | 12.9408 | -1.7647 |
| `01869cd4` | 5.1032 | 6.8420 | -1.7388 |
| `044af7d1` | 5.7194 | 7.2070 | -1.4876 |
| `05948241` | 2.6815 | 4.1297 | -1.4482 |

Top A3 full harms vs A0:

| Well | A3 RMSE | A0 RMSE | Delta |
|---|---:|---:|---:|
| `060ab2b8` | 8.1952 | 6.0582 | +2.1370 |
| `00e12e8b` | 9.1190 | 7.6604 | +1.4586 |
| `059c8f24` | 7.2142 | 5.9387 | +1.2755 |
| `09053135` | 14.2251 | 13.1298 | +1.0953 |
| `00bbac68` | 17.2863 | 16.3978 | +0.8885 |
| `0955cd6c` | 4.5816 | 3.8157 | +0.7658 |
| `06df5958` | 2.8951 | 2.5654 | +0.3297 |
| `0498acab` | 6.0236 | 5.7027 | +0.3210 |
| `084d66f9` | 10.5458 | 10.3986 | +0.1471 |
| `000d7d20` | 5.7694 | 5.7704 | -0.0010 |

## Harm Pattern Diagnostics

Signals among A3-harmed wells:

- High GR missingness is common but not sufficient:
  - `060ab2b8`: 57.5%
  - `059c8f24`: 43.5%
  - `0955cd6c`: 64.5%
  - `084d66f9`: 64.6%
  - counterexample `00e12e8b`: 9.7%
- High PF/beam disagreement is a stronger warning:
  - `00e12e8b`: mean abs disagreement 10.48 ft, max 21.55 ft
  - `059c8f24`: mean 11.60 ft, max 23.14 ft
  - `09053135`: mean 12.30 ft, max 21.50 ft
  - `00bbac68`: mean 9.87 ft, max 17.27 ft
- PF path std is mixed:
  - high on `0498acab` and `084d66f9`
  - low on `09053135` and `0955cd6c`
- Curvature extremes are split-specific:
  - `00bbac68` max curvature 1.14
  - `09053135` max curvature 0.85
  - `060ab2b8` max curvature 0.44
- Short pre-PS anchor length is not the main driver:
  - harmed wells generally have 1,530 to 2,083 pre-PS rows, not unusually short for this subset.
- Extreme Z behavior is present but not decisive:
  - harmed wells include both positive and negative post-anchor Z deltas; `059c8f24` and `09053135` have large negative deltas.
- Low best iteration is a real fold-level warning:
  - fold 4 best iteration is 1-2 across A1/A3/pruned variants.
  - fold 4 stays the only losing fold for freeze/drop pruned A3.

## Feature-Block Diagnosis

Likely causes:

1. Raw beam features are harmful.
   - A2 beam-only worsened mean RMSE and worst fold in the original smoke.
   - Full A3 lost folds 1 and 4.
   - Pruned A3 removes raw beam mean/std and keeps PF plus disagreement magnitude only; it recovers fold 1 and passes 4/5 folds.

2. Signed PF/beam disagreement is less stable than magnitude-only disagreement.
   - Pruned A3 uses `sunny_pf_minus_beam_abs` without raw beam mean/std or signed disagreement.
   - This is the best freeze/drop configuration.

3. Fold 4 appears split-specific.
   - It loses for A1, full A3, and pruned A3.
   - Validation wells are `0498acab`, `06df5958`, `084d66f9`, `08fecf00`, `09053135`.
   - Best iterations are extremely low, suggesting the feature block is rejected or overfits early for that split.

4. `postps_z_mode=linear` is not competitive.
   - Linear mode worsens A1/A3 and only gives weak pruned-A3 mean improvement with 2/5 fold wins.

5. `freeze` and current `drop` are the viable masked-Z modes.
   - Since `drop` is implemented as frozen post-PS Z while retaining GR/anchor PF features, both modes converge to the same result.

## Decision

| Candidate | Decision |
|---|---|
| A1 PF | Real signal, 4/5 fold wins, but worst-well RMSE regresses from 24.5151 to 25.8741. Safer than full A3 but not the best candidate. |
| A3 full PF+beam+disagreement | Best mean among original families, improves worst fold/worst well, but unstable at 3/5 fold wins. Do not promote as-is. |
| A3 pruned PF+disagreement magnitude | Best diagnostic candidate: mean RMSE 9.2266, 4/5 fold wins, worst fold improves, worst well slightly improves. |
| Linear Z mode | Fail. |
| Beam-only | Fail. Do not promote. |

Gate outcome:

- Freeze pruned A3: pass.
- Drop pruned A3: pass under current masked-Z semantics.
- Linear: fail.
- Full A3: fail stability gate.
- A1: fail worst-well gate.

## 50-Well Justification

The strict gate is satisfied only by `A3_pruned_pf_disagreement_mag` under freeze/drop:

- mean RMSE improves vs A0
- 4/5 folds improve
- worst fold does not materially worsen
- worst well does not materially worsen
- no negative-weight blend dependency
- no leakage flags

Therefore, a future 50-well local validation is justified for **only**:

- `A0_baseline`
- `A1_pf` as comparator
- `A3_pruned_pf_disagreement_mag`
- `postps_z_mode=freeze` or the current masked `drop`

Do not include:

- A2 beam-only
- full A3 with raw beam mean/std
- linear Z mode
- postps_z_mode=`keep` without a leakage review

## Recommended Next Action

Run one user-approved 50-well local validation of pruned A3 only, not an automatic scale-up:

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_pruned_a3_50w --cache-dir output\sunny_pf_feature_cache --max-train-wells 50 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_pruned_a3_50w\report.md
```

Do not run this automatically. Azure and Kaggle remain blocked.
