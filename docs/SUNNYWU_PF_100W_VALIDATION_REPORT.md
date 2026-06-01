# SunnyWu PF Feature Smoke Report

Last updated: 2026-06-01.

Scope: bounded local 25-well GroupKFold smoke. LightGBM only. No Azure, no Kaggle submission, no full dataset training, no v1 inference modification, no public-output blending, and no candidate submission CSV.

## Command

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 42 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT.md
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
| runtime_seconds | `2299.64` |
| cache_hits | `0` |
| cache_misses | `100` |

## Ablation Metrics

| ablation | mean_rmse | mean_fold_rmse | worst_fold_rmse | worst_well_rmse | feature_count |
| --- | --- | --- | --- | --- | --- |
| A0_baseline | 13.145443 | 12.754895 | 18.312744 | 67.756090 | 222 |
| A1_pf | 12.895854 | 12.425350 | 18.437141 | 67.042008 | 229 |
| A3_pruned_pf_disagreement_mag | 12.922630 | 12.438406 | 18.592692 | 68.778829 | 230 |

## Fold Metrics

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline | 0 | 9.815984 | 98751 | 80 | 20 | 222 | 15 |
| A0_baseline | 1 | 10.582586 | 98521 | 80 | 20 | 222 | 17 |
| A0_baseline | 2 | 18.312744 | 98809 | 80 | 20 | 222 | 15 |
| A0_baseline | 3 | 14.266298 | 98758 | 80 | 20 | 222 | 199 |
| A0_baseline | 4 | 10.796863 | 98798 | 80 | 20 | 222 | 16 |
| A1_pf | 0 | 8.997600 | 98751 | 80 | 20 | 229 | 79 |
| A1_pf | 1 | 9.796803 | 98521 | 80 | 20 | 229 | 27 |
| A1_pf | 2 | 18.437141 | 98809 | 80 | 20 | 229 | 21 |
| A1_pf | 3 | 13.951218 | 98758 | 80 | 20 | 229 | 200 |
| A1_pf | 4 | 10.943987 | 98798 | 80 | 20 | 229 | 11 |
| A3_pruned_pf_disagreement_mag | 0 | 9.190152 | 98751 | 80 | 20 | 230 | 72 |
| A3_pruned_pf_disagreement_mag | 1 | 9.503753 | 98521 | 80 | 20 | 230 | 36 |
| A3_pruned_pf_disagreement_mag | 2 | 18.592692 | 98809 | 80 | 20 | 230 | 22 |
| A3_pruned_pf_disagreement_mag | 3 | 13.884394 | 98758 | 80 | 20 | 230 | 199 |
| A3_pruned_pf_disagreement_mag | 4 | 11.021039 | 98798 | 80 | 20 | 230 | 11 |

## Fold Deltas Vs A0

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_pf | 0 | 8.997600 | 98751 | 80 | 20 | 229 | 79 | 9.815984 | -0.818384 |
| A1_pf | 1 | 9.796803 | 98521 | 80 | 20 | 229 | 27 | 10.582586 | -0.785783 |
| A1_pf | 2 | 18.437141 | 98809 | 80 | 20 | 229 | 21 | 18.312744 | 0.124398 |
| A1_pf | 3 | 13.951218 | 98758 | 80 | 20 | 229 | 200 | 14.266298 | -0.315080 |
| A1_pf | 4 | 10.943987 | 98798 | 80 | 20 | 229 | 11 | 10.796863 | 0.147124 |
| A3_pruned_pf_disagreement_mag | 0 | 9.190152 | 98751 | 80 | 20 | 230 | 72 | 9.815984 | -0.625832 |
| A3_pruned_pf_disagreement_mag | 1 | 9.503753 | 98521 | 80 | 20 | 230 | 36 | 10.582586 | -1.078833 |
| A3_pruned_pf_disagreement_mag | 2 | 18.592692 | 98809 | 80 | 20 | 230 | 22 | 18.312744 | 0.279948 |
| A3_pruned_pf_disagreement_mag | 3 | 13.884394 | 98758 | 80 | 20 | 230 | 199 | 14.266298 | -0.381905 |
| A3_pruned_pf_disagreement_mag | 4 | 11.021039 | 98798 | 80 | 20 | 230 | 11 | 10.796863 | 0.224175 |

## Decision

| Gate | Result |
|---|---|
| mean RMSE improves vs A0 | `True` |
| at least 4/5 folds improve | `False` |
| worst fold not materially worse | `False` |
| no negative-weight blend dependency | `true` |
| no leakage flags | `True` |
| pass | `False` |
| 50-well validation justified | `False` |

Notes:

- Features are generated from MD, Z, GR, pre-PS `TVT_input`, and typewell TVT/GR.
- True post-PS `TVT` is used only as the validation label through the existing v1 feature frame target.
- SunnyWu's train-overlap physical formula is not ported.
- Default post-PS Z mode for this run is `freeze`.
