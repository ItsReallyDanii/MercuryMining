# SunnyWu PF Feature Smoke Report

Last updated: 2026-06-01.

Scope: bounded local 25-well GroupKFold smoke. LightGBM only. No Azure, no Kaggle submission, no full dataset training, no v1 inference modification, no public-output blending, and no candidate submission CSV.

## Command

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate_s17 --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 17 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT_s17.md
```

## Configuration

| Field | Value |
|---|---|
| dataset_root | `C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction` |
| max_train_wells | `100` |
| n_splits | `5` |
| postps_z_mode | `freeze` |
| pf_n_particles | `256` |
| pf_n_seeds | `16` |
| model | LightGBM only |
| cache_dir | `output\sunny_pf_feature_cache` |
| runtime_seconds | `2105.45` |
| cache_hits | `0` |
| cache_misses | `100` |

## Ablation Metrics

| ablation | mean_rmse | mean_fold_rmse | worst_fold_rmse | worst_well_rmse | feature_count |
| --- | --- | --- | --- | --- | --- |
| A0_baseline | 12.749050 | 12.339564 | 17.767469 | 66.147452 | 222 |
| A1_pf | 12.615677 | 12.205638 | 17.617102 | 64.821195 | 229 |
| A3_pruned_pf_disagreement_mag | 12.675880 | 12.255170 | 17.745364 | 66.171386 | 230 |

## Fold Metrics

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline | 0 | 9.324723 | 98751 | 80 | 20 | 222 | 27 |
| A0_baseline | 1 | 9.690171 | 98521 | 80 | 20 | 222 | 21 |
| A0_baseline | 2 | 17.767469 | 98809 | 80 | 20 | 222 | 29 |
| A0_baseline | 3 | 14.121772 | 98758 | 80 | 20 | 222 | 186 |
| A0_baseline | 4 | 10.793684 | 98798 | 80 | 20 | 222 | 19 |
| A1_pf | 0 | 9.124121 | 98751 | 80 | 20 | 229 | 66 |
| A1_pf | 1 | 9.602312 | 98521 | 80 | 20 | 229 | 21 |
| A1_pf | 2 | 17.617102 | 98809 | 80 | 20 | 229 | 26 |
| A1_pf | 3 | 13.934137 | 98758 | 80 | 20 | 229 | 141 |
| A1_pf | 4 | 10.750518 | 98798 | 80 | 20 | 229 | 20 |
| A3_pruned_pf_disagreement_mag | 0 | 8.852926 | 98751 | 80 | 20 | 230 | 79 |
| A3_pruned_pf_disagreement_mag | 1 | 9.892758 | 98521 | 80 | 20 | 230 | 21 |
| A3_pruned_pf_disagreement_mag | 2 | 17.745364 | 98809 | 80 | 20 | 230 | 25 |
| A3_pruned_pf_disagreement_mag | 3 | 13.955877 | 98758 | 80 | 20 | 230 | 200 |
| A3_pruned_pf_disagreement_mag | 4 | 10.828925 | 98798 | 80 | 20 | 230 | 21 |

## Fold Deltas Vs A0

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_pf | 0 | 9.124121 | 98751 | 80 | 20 | 229 | 66 | 9.324723 | -0.200602 |
| A1_pf | 1 | 9.602312 | 98521 | 80 | 20 | 229 | 21 | 9.690171 | -0.087860 |
| A1_pf | 2 | 17.617102 | 98809 | 80 | 20 | 229 | 26 | 17.767469 | -0.150367 |
| A1_pf | 3 | 13.934137 | 98758 | 80 | 20 | 229 | 141 | 14.121772 | -0.187635 |
| A1_pf | 4 | 10.750518 | 98798 | 80 | 20 | 229 | 20 | 10.793684 | -0.043167 |
| A3_pruned_pf_disagreement_mag | 0 | 8.852926 | 98751 | 80 | 20 | 230 | 79 | 9.324723 | -0.471797 |
| A3_pruned_pf_disagreement_mag | 1 | 9.892758 | 98521 | 80 | 20 | 230 | 21 | 9.690171 | 0.202587 |
| A3_pruned_pf_disagreement_mag | 2 | 17.745364 | 98809 | 80 | 20 | 230 | 25 | 17.767469 | -0.022105 |
| A3_pruned_pf_disagreement_mag | 3 | 13.955877 | 98758 | 80 | 20 | 230 | 200 | 14.121772 | -0.165896 |
| A3_pruned_pf_disagreement_mag | 4 | 10.828925 | 98798 | 80 | 20 | 230 | 21 | 10.793684 | 0.035241 |

## Decision

| Gate | Result |
|---|---|
| mean RMSE improves vs A0 | `True` |
| at least 4/5 folds improve | `False` |
| worst fold not materially worse | `True` |
| no negative-weight blend dependency | `true` |
| no leakage flags | `True` |
| pass | `False` |
| 50-well validation justified | `False` |

Notes:

- Features are generated from MD, Z, GR, pre-PS `TVT_input`, and typewell TVT/GR.
- True post-PS `TVT` is used only as the validation label through the existing v1 feature frame target.
- SunnyWu's train-overlap physical formula is not ported.
- Default post-PS Z mode for this run is `freeze`.
