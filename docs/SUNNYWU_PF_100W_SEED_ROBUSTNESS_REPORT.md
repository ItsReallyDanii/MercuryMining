# SunnyWu PF 100W Seed Robustness Report

Last updated: 2026-06-01.

Scope: regenerated local artifact seed robustness only. Seeds: 42, 17, 73. No Azure, no Kaggle, no submission CSV, no v1 inference modification, no feature changes, no clipping, no robust objective, no harm guard, no beam-only, no full A3, and no non-freeze Z modes.

## Commands

### Seed 17

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate_s17 --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 17 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT_s17.md
```

### Seed 42

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 42 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT.md
```

### Seed 73

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_100w_validate_s73 --cache-dir output\sunny_pf_feature_cache --max-train-wells 100 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --seed 73 --report-path docs\SUNNYWU_PF_100W_VALIDATION_REPORT_s73.md
```

## Per-Seed Summary

| seed | runtime_seconds | cache_hits | cache_misses | A0_mean_rmse | A1_mean_rmse | A3_mean_rmse | A1_delta_vs_A0 | A3_delta_vs_A0 | A3_fold_wins | A3_worst_fold_delta_vs_A0 | A3_worst_well_delta_vs_A0 | leakage_ok | raw_beam_excluded | signed_disagreement_excluded | magnitude_disagreement_present | seed_pass_pre_median_gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | 2105.450543 | 0 | 100 | 12.749050 | 12.615677 | 12.675880 | -0.133373 | -0.073170 | 3 | -0.022105 | 0.023933 | True | True | True | True | False |
| 42 | 2299.642709 | 0 | 100 | 13.145443 | 12.895854 | 12.922630 | -0.249588 | -0.222813 | 3 | 0.279948 | 1.022740 | True | True | True | True | False |
| 73 | 2168.358599 | 0 | 100 | 13.347313 | 13.124477 | 13.078801 | -0.222836 | -0.268512 | 2 | 0.278159 | 0.280223 | True | True | True | True | False |

## Fold RMSE Per Seed

| seed | fold | A0_rmse | A1_rmse | A3_rmse | A1_delta_vs_A0 | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- | --- | --- |
| 17.000000 | 0.000000 | 9.324723 | 9.124121 | 8.852926 | -0.200602 | -0.471797 |
| 17.000000 | 1.000000 | 9.690171 | 9.602312 | 9.892758 | -0.087860 | 0.202587 |
| 17.000000 | 2.000000 | 17.767469 | 17.617102 | 17.745364 | -0.150367 | -0.022105 |
| 17.000000 | 3.000000 | 14.121772 | 13.934137 | 13.955877 | -0.187635 | -0.165896 |
| 17.000000 | 4.000000 | 10.793684 | 10.750518 | 10.828925 | -0.043167 | 0.035241 |
| 42.000000 | 0.000000 | 9.815984 | 8.997600 | 9.190152 | -0.818384 | -0.625832 |
| 42.000000 | 1.000000 | 10.582586 | 9.796803 | 9.503753 | -0.785783 | -1.078833 |
| 42.000000 | 2.000000 | 18.312744 | 18.437141 | 18.592692 | 0.124398 | 0.279948 |
| 42.000000 | 3.000000 | 14.266298 | 13.951218 | 13.884394 | -0.315080 | -0.381905 |
| 42.000000 | 4.000000 | 10.796863 | 10.943987 | 11.021039 | 0.147124 | 0.224175 |
| 73.000000 | 0.000000 | 10.479259 | 8.832462 | 9.035243 | -1.646798 | -1.444016 |
| 73.000000 | 1.000000 | 9.237684 | 8.999087 | 9.253875 | -0.238597 | 0.016191 |
| 73.000000 | 2.000000 | 18.740347 | 18.695971 | 19.018506 | -0.044376 | 0.278159 |
| 73.000000 | 3.000000 | 14.821130 | 15.048149 | 13.986700 | 0.227020 | -0.834430 |
| 73.000000 | 4.000000 | 11.155378 | 11.224034 | 11.418435 | 0.068656 | 0.263058 |

## Best Iteration Per Fold Per Seed

| seed | fold | A0_best_iteration | A1_best_iteration | A3_best_iteration |
| --- | --- | --- | --- | --- |
| 17 | 0 | 27 | 66 | 79 |
| 17 | 1 | 21 | 21 | 21 |
| 17 | 2 | 29 | 26 | 25 |
| 17 | 3 | 186 | 141 | 200 |
| 17 | 4 | 19 | 20 | 21 |
| 42 | 0 | 15 | 79 | 72 |
| 42 | 1 | 17 | 27 | 36 |
| 42 | 2 | 15 | 21 | 22 |
| 42 | 3 | 199 | 200 | 199 |
| 42 | 4 | 16 | 11 | 11 |
| 73 | 0 | 15 | 144 | 101 |
| 73 | 1 | 31 | 29 | 36 |
| 73 | 2 | 15 | 10 | 6 |
| 73 | 3 | 199 | 199 | 199 |
| 73 | 4 | 11 | 12 | 9 |

## Worst Wells Per Seed

| seed | ablation | well | rows | rmse | mae |
| --- | --- | --- | --- | --- | --- |
| 17 | A0_baseline | 1b1eba53 | 4655 | 66.147452 | 61.285899 |
| 17 | A1_pf | 1b1eba53 | 4655 | 64.821195 | 59.914999 |
| 17 | A3_pruned_pf_disagreement_mag | 1b1eba53 | 4655 | 66.171386 | 61.085804 |
| 42 | A0_baseline | 1b1eba53 | 4655 | 67.756090 | 62.787115 |
| 42 | A1_pf | 1b1eba53 | 4655 | 67.042008 | 62.362131 |
| 42 | A3_pruned_pf_disagreement_mag | 1b1eba53 | 4655 | 68.778829 | 63.996968 |
| 73 | A0_baseline | 1b1eba53 | 4655 | 69.625890 | 64.788925 |
| 73 | A1_pf | 1b1eba53 | 4655 | 68.795166 | 63.937346 |
| 73 | A3_pruned_pf_disagreement_mag | 1b1eba53 | 4655 | 69.906114 | 64.988675 |

## Feature Audit Per Seed

| seed | ablation | pf_feature_count | disagreement_mag_feature_count | raw_beam_feature_count | signed_disagreement_feature_count | feature_count |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | A0_baseline | 0 | 0 | 0 | 0 | 222 |
| 17 | A1_pf | 7 | 0 | 0 | 0 | 229 |
| 17 | A3_pruned_pf_disagreement_mag | 7 | 1 | 0 | 0 | 230 |
| 42 | A0_baseline | 0 | 0 | 0 | 0 | 222 |
| 42 | A1_pf | 7 | 0 | 0 | 0 | 229 |
| 42 | A3_pruned_pf_disagreement_mag | 7 | 1 | 0 | 0 | 230 |
| 73 | A0_baseline | 0 | 0 | 0 | 0 | 222 |
| 73 | A1_pf | 7 | 0 | 0 | 0 | 229 |
| 73 | A3_pruned_pf_disagreement_mag | 7 | 1 | 0 | 0 | 230 |

## Top Harmed / Improved Wells

### Seed 42

Top 10 improved wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 0bbf5e67 | 4298 | 11.099824 | 18.432942 | -7.333118 |
| 1b08ed48 | 5618 | 14.090931 | 19.935215 | -5.844284 |
| 10b89021 | 5414 | 6.831476 | 12.004927 | -5.173451 |
| 2075c696 | 3188 | 10.049287 | 15.179387 | -5.130100 |
| 1a730ac2 | 4605 | 5.473938 | 10.379380 | -4.905441 |
| 0390d174 | 4411 | 3.278385 | 8.169923 | -4.891538 |
| 03a935ae | 2786 | 26.937351 | 30.314435 | -3.377085 |
| 071d7b45 | 3211 | 9.877687 | 13.157806 | -3.280119 |
| 10a1281a | 5609 | 7.127237 | 10.298101 | -3.170864 |
| 0849b4e2 | 5537 | 10.972510 | 14.105202 | -3.132692 |

Top 10 harmed wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 125be846 | 6510 | 14.802687 | 8.757441 | 6.045246 |
| 059c8f24 | 6258 | 9.459130 | 5.952426 | 3.506703 |
| 10be2420 | 3271 | 9.740966 | 6.728755 | 3.012211 |
| 12f0cd90 | 5947 | 13.189405 | 10.966937 | 2.222469 |
| 09053135 | 5907 | 24.703971 | 22.481538 | 2.222433 |
| 206b6193 | 6535 | 32.855270 | 30.691377 | 2.163893 |
| 201661b5 | 5955 | 14.510640 | 12.382202 | 2.128437 |
| 1550491d | 4563 | 15.462531 | 13.412009 | 2.050522 |
| 1bcb2fcf | 4524 | 6.519519 | 4.931805 | 1.587714 |
| 14fee784 | 4910 | 21.289375 | 19.706253 | 1.583122 |
### Seed 17

Top 10 improved wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 200d233d | 3926 | 15.618529 | 21.155299 | -5.536770 |
| 1a730ac2 | 4605 | 4.681182 | 7.685773 | -3.004591 |
| 2075c696 | 3188 | 10.373060 | 12.965809 | -2.592748 |
| 1aaf1da0 | 4804 | 3.242278 | 5.599827 | -2.357549 |
| 1fdbba44 | 4911 | 13.527613 | 15.628555 | -2.100942 |
| 1b6ba517 | 6597 | 9.273233 | 11.354288 | -2.081055 |
| 10a1281a | 5609 | 7.952302 | 9.903667 | -1.951365 |
| 0849b4e2 | 5537 | 5.710308 | 7.502087 | -1.791779 |
| 028d7b28 | 6234 | 12.522830 | 14.302522 | -1.779692 |
| 1e5e3573 | 5480 | 7.039291 | 8.679901 | -1.640610 |

Top 10 harmed wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 125be846 | 6510 | 8.788649 | 5.717087 | 3.071562 |
| 015fe0d2 | 4296 | 13.130966 | 10.675309 | 2.455656 |
| 09053135 | 5907 | 11.084363 | 8.991819 | 2.092544 |
| 059c8f24 | 6258 | 8.455043 | 6.455539 | 1.999504 |
| 173ed841 | 4883 | 20.950948 | 19.271729 | 1.679219 |
| 19871e7f | 5293 | 9.770892 | 8.256826 | 1.514066 |
| 137d1e44 | 4554 | 24.917797 | 23.580976 | 1.336821 |
| 12203f2a | 3261 | 11.226477 | 9.896851 | 1.329626 |
| 0bbf5e67 | 4298 | 11.776501 | 10.685825 | 1.090676 |
| 155887bb | 5585 | 16.468147 | 15.412035 | 1.056113 |
### Seed 73

Top 10 improved wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 0849b4e2 | 5537 | 7.563687 | 15.986889 | -8.423202 |
| 2075c696 | 3188 | 6.830175 | 14.251841 | -7.421666 |
| 206b6193 | 6535 | 24.586878 | 30.746131 | -6.159253 |
| 1a730ac2 | 4605 | 6.169136 | 10.939188 | -4.770052 |
| 1b6ba517 | 6597 | 7.689847 | 11.822954 | -4.133107 |
| 1b08ed48 | 5618 | 11.392772 | 14.756286 | -3.363514 |
| 1fdbba44 | 4911 | 9.960226 | 13.073389 | -3.113163 |
| 1285a37b | 5597 | 2.717314 | 5.716801 | -2.999487 |
| 200d233d | 3926 | 13.271592 | 16.217138 | -2.945546 |
| 1a68190b | 4474 | 13.709521 | 16.570312 | -2.860791 |

Top 10 harmed wells:

| well | rows | A3_rmse | A0_rmse | A3_delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 125be846 | 6510 | 16.289081 | 8.438010 | 7.851071 |
| 015fe0d2 | 4296 | 20.203300 | 14.656686 | 5.546614 |
| 14fee784 | 4910 | 24.400903 | 20.464318 | 3.936585 |
| 059c8f24 | 6258 | 9.311269 | 5.528249 | 3.783020 |
| 1f9afacb | 5328 | 5.229175 | 2.306890 | 2.922285 |
| 122bd617 | 4570 | 10.355613 | 7.722310 | 2.633303 |
| 10be2420 | 3271 | 10.788002 | 8.543034 | 2.244968 |
| 155887bb | 5585 | 17.690280 | 15.478633 | 2.211647 |
| 14ab73fb | 3649 | 12.192758 | 10.063897 | 2.128861 |
| 15e154a1 | 6068 | 16.990492 | 15.209533 | 1.780959 |

## Robustness Gates

| Gate | Result |
|---|---|
| each A3 run has at least 4/5 fold wins | False |
| each A3 run does not materially worsen worst fold | False |
| each A3 run does not materially worsen worst well | False |
| median A3 mean improvement vs A0 >= 0.3000 | False (0.222813) |
| no leakage flags | True |
| no negative-weight dependency | True |
| raw beam excluded | True |
| signed disagreement excluded | True |
| overall seed robustness pass | False |

## Decision

A3 pruned is not seed-robust enough for Azure promotion. The regenerated 100w artifacts show A3 improves over A0 on mean RMSE, but it does not clear fold/worst-fold/worst-well robustness gates across seeds.

Final recommendation from this aggregate: **run harm diagnostic next**. Rerun the full harm diagnostic against the regenerated artifacts before any guarded validation or training-budget nudge.
