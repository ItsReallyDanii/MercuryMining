# SunnyWu PF Feature Smoke Report

Last updated: 2026-06-01.

Scope: bounded local 25-well GroupKFold smoke. LightGBM only. No Azure, no Kaggle submission, no full dataset training, no v1 inference modification, no public-output blending, and no candidate submission CSV.

## Command

```powershell
.\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_smoke_25w --cache-dir output\sunny_pf_feature_cache --max-train-wells 25 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4
```

## Configuration

| Field | Value |
|---|---|
| dataset_root | `input\rogii-wellbore-geology-prediction` |
| max_train_wells | `25` |
| n_splits | `5` |
| postps_z_mode | `freeze` |
| pf_n_particles | `256` |
| pf_n_seeds | `16` |
| model | LightGBM only |
| cache_dir | `output\sunny_pf_feature_cache` |
| runtime_seconds | `571.22` |
| cache_hits | `0` |
| cache_misses | `25` |

## Ablation Metrics

| ablation | mean_rmse | mean_fold_rmse | worst_fold_rmse | worst_well_rmse | feature_count |
| --- | --- | --- | --- | --- | --- |
| A0_baseline | 10.052617 | 9.426034 | 15.313493 | 24.515068 | 222 |
| A1_pf | 9.442609 | 8.895777 | 13.796067 | 25.874070 | 229 |
| A2_beam | 10.244008 | 9.540771 | 16.163922 | 25.847186 | 224 |
| A3_pf_beam_disagreement | 9.231638 | 8.835821 | 12.460535 | 22.472356 | 233 |

## Fold Metrics

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline | 0 | 7.129114 | 23934 | 20 | 5 | 222 | 107 |
| A0_baseline | 1 | 5.105603 | 22885 | 20 | 5 | 222 | 57 |
| A0_baseline | 2 | 15.313493 | 23201 | 20 | 5 | 222 | 173 |
| A0_baseline | 3 | 11.001920 | 23602 | 20 | 5 | 222 | 12 |
| A0_baseline | 4 | 8.580041 | 23673 | 20 | 5 | 222 | 5 |
| A1_pf | 0 | 6.034903 | 23934 | 20 | 5 | 229 | 67 |
| A1_pf | 1 | 4.956230 | 22885 | 20 | 5 | 229 | 187 |
| A1_pf | 2 | 13.796067 | 23201 | 20 | 5 | 229 | 158 |
| A1_pf | 3 | 10.599236 | 23602 | 20 | 5 | 229 | 21 |
| A1_pf | 4 | 9.092449 | 23673 | 20 | 5 | 229 | 1 |
| A2_beam | 0 | 7.209914 | 23934 | 20 | 5 | 224 | 44 |
| A2_beam | 1 | 5.051943 | 22885 | 20 | 5 | 224 | 60 |
| A2_beam | 2 | 16.163922 | 23201 | 20 | 5 | 224 | 200 |
| A2_beam | 3 | 10.402630 | 23602 | 20 | 5 | 224 | 20 |
| A2_beam | 4 | 8.875448 | 23673 | 20 | 5 | 224 | 2 |
| A3_pf_beam_disagreement | 0 | 6.640287 | 23934 | 20 | 5 | 233 | 67 |
| A3_pf_beam_disagreement | 1 | 5.142591 | 22885 | 20 | 5 | 233 | 159 |
| A3_pf_beam_disagreement | 2 | 12.460535 | 23201 | 20 | 5 | 233 | 194 |
| A3_pf_beam_disagreement | 3 | 10.858533 | 23602 | 20 | 5 | 233 | 24 |
| A3_pf_beam_disagreement | 4 | 9.077161 | 23673 | 20 | 5 | 233 | 1 |

## Fold Deltas Vs A0

| ablation | fold | rmse | rows | train_wells | valid_wells | feature_count | best_iteration | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_pf | 0 | 6.034903 | 23934 | 20 | 5 | 229 | 67 | 7.129114 | -1.094211 |
| A1_pf | 1 | 4.956230 | 22885 | 20 | 5 | 229 | 187 | 5.105603 | -0.149373 |
| A1_pf | 2 | 13.796067 | 23201 | 20 | 5 | 229 | 158 | 15.313493 | -1.517426 |
| A1_pf | 3 | 10.599236 | 23602 | 20 | 5 | 229 | 21 | 11.001920 | -0.402685 |
| A1_pf | 4 | 9.092449 | 23673 | 20 | 5 | 229 | 1 | 8.580041 | 0.512408 |
| A2_beam | 0 | 7.209914 | 23934 | 20 | 5 | 224 | 44 | 7.129114 | 0.080800 |
| A2_beam | 1 | 5.051943 | 22885 | 20 | 5 | 224 | 60 | 5.105603 | -0.053660 |
| A2_beam | 2 | 16.163922 | 23201 | 20 | 5 | 224 | 200 | 15.313493 | 0.850428 |
| A2_beam | 3 | 10.402630 | 23602 | 20 | 5 | 224 | 20 | 11.001920 | -0.599291 |
| A2_beam | 4 | 8.875448 | 23673 | 20 | 5 | 224 | 2 | 8.580041 | 0.295407 |
| A3_pf_beam_disagreement | 0 | 6.640287 | 23934 | 20 | 5 | 233 | 67 | 7.129114 | -0.488827 |
| A3_pf_beam_disagreement | 1 | 5.142591 | 22885 | 20 | 5 | 233 | 159 | 5.105603 | 0.036988 |
| A3_pf_beam_disagreement | 2 | 12.460535 | 23201 | 20 | 5 | 233 | 194 | 15.313493 | -2.852958 |
| A3_pf_beam_disagreement | 3 | 10.858533 | 23602 | 20 | 5 | 233 | 24 | 11.001920 | -0.143387 |
| A3_pf_beam_disagreement | 4 | 9.077161 | 23673 | 20 | 5 | 233 | 1 | 8.580041 | 0.497120 |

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
