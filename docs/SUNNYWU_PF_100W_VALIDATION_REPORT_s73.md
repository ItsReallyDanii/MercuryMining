# SunnyWu PF Feature Smoke Report

Last updated: 2026-06-01.

Scope: bounded local 25-well GroupKFold smoke. LightGBM only. No Azure, no Kaggle submission, no full dataset training, no v1 inference modification, no public-output blending, and no candidate submission CSV.

## Command

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate_s73 --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 73 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT_s73.md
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
| runtime_seconds | `2168.36` |
| cache_hits | `0` |
| cache_misses | `100` |

## Ablation Metrics

| ablation | mean_rmse | mean_fold_rmse | worst_fold_rmse | worst_well_rmse | feature_count |
| --- | --- | --- | --- | --- | --- |
| A0_baseline | 13.347313 | 12.886760 | 18.740347 | 69.625890 | 222 |
| A1_pf | 13.124477 | 12.559941 | 18.695971 | 68.795166 | 229 |
| A3_pruned_pf_disagreement_mag | 13.078801 | 12.542552 | 19.018506 | 69.906114 | 230 |

## Fold Metrics

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline | 0 | 10.479259 | 98751 | 80 | 20 | 222 | 15 |
| A0_baseline | 1 | 9.237684 | 98521 | 80 | 20 | 222 | 31 |
| A0_baseline | 2 | 18.740347 | 98809 | 80 | 20 | 222 | 15 |
| A0_baseline | 3 | 14.821130 | 98758 | 80 | 20 | 222 | 199 |
| A0_baseline | 4 | 11.155378 | 98798 | 80 | 20 | 222 | 11 |
| A1_pf | 0 | 8.832462 | 98751 | 80 | 20 | 229 | 144 |
| A1_pf | 1 | 8.999087 | 98521 | 80 | 20 | 229 | 29 |
| A1_pf | 2 | 18.695971 | 98809 | 80 | 20 | 229 | 10 |
| A1_pf | 3 | 15.048149 | 98758 | 80 | 20 | 229 | 199 |
| A1_pf | 4 | 11.224034 | 98798 | 80 | 20 | 229 | 12 |
| A3_pruned_pf_disagreement_mag | 0 | 9.035243 | 98751 | 80 | 20 | 230 | 101 |
| A3_pruned_pf_disagreement_mag | 1 | 9.253875 | 98521 | 80 | 20 | 230 | 36 |
| A3_pruned_pf_disagreement_mag | 2 | 19.018506 | 98809 | 80 | 20 | 230 | 6 |
| A3_pruned_pf_disagreement_mag | 3 | 13.986700 | 98758 | 80 | 20 | 230 | 199 |
| A3_pruned_pf_disagreement_mag | 4 | 11.418435 | 98798 | 80 | 20 | 230 | 9 |

## Fold Deltas Vs A0

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_pf | 0 | 8.832462 | 98751 | 80 | 20 | 229 | 144 | 10.479259 | -1.646798 |
| A1_pf | 1 | 8.999087 | 98521 | 80 | 20 | 229 | 29 | 9.237684 | -0.238597 |
| A1_pf | 2 | 18.695971 | 98809 | 80 | 20 | 229 | 10 | 18.740347 | -0.044376 |
| A1_pf | 3 | 15.048149 | 98758 | 80 | 20 | 229 | 199 | 14.821130 | 0.227020 |
| A1_pf | 4 | 11.224034 | 98798 | 80 | 20 | 229 | 12 | 11.155378 | 0.068656 |
| A3_pruned_pf_disagreement_mag | 0 | 9.035243 | 98751 | 80 | 20 | 230 | 101 | 10.479259 | -1.444016 |
| A3_pruned_pf_disagreement_mag | 1 | 9.253875 | 98521 | 80 | 20 | 230 | 36 | 9.237684 | 0.016191 |
| A3_pruned_pf_disagreement_mag | 2 | 19.018506 | 98809 | 80 | 20 | 230 | 6 | 18.740347 | 0.278159 |
| A3_pruned_pf_disagreement_mag | 3 | 13.986700 | 98758 | 80 | 20 | 230 | 199 | 14.821130 | -0.834430 |
| A3_pruned_pf_disagreement_mag | 4 | 11.418435 | 98798 | 80 | 20 | 230 | 9 | 11.155378 | 0.263058 |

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
