# SunnyWu PF Pruned A3 50-Well Report

Last updated: 2026-06-01.

Scope: bounded local 50-well validation. Freeze Z mode only. No Azure, no Kaggle submission, no candidate submission CSV, no full dataset training, and no v1 inference modification.

## Command Run

```powershell
C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\.venv\Scripts\python.exe train_v1_5_sunny_pf_smoke.py --dataset-root input\rogii-wellbore-geology-prediction --feature-list-source artifacts\baseline_feature_list.txt --baseline-feature-cache outputs\v1_5_stack_smoke_50w\train_features_50w.csv --output-dir outputs\sunny_pf_feature_50w_validate --cache-dir output\sunny_pf_feature_cache --max-train-wells 50 --n-splits 5 --postps-z-mode freeze --pf-n-particles 256 --pf-n-seeds 16 --n-estimators 200 --early-stopping-rounds 40 --n-jobs 4 --ablations A0_baseline,A1_pf,A3_pruned_pf_disagreement_mag --report-path outputs\sunny_pf_feature_50w_validate\report.md
```

## Runtime And Cache

| Field | Value |
|---|---|
| runtime_seconds | 579.89 |
| runtime_minutes | 9.66 |
| rows | 238595 |
| wells | 50 |
| cache_hits | 25 |
| cache_misses | 25 |
| postps_z_mode | freeze |
| seed | 42 |
| CLI seed support | yes, `--seed`; default used because the requested command did not override it |

## Pre-Flight Confirmation

| Check | Result |
|---|---|
| cache dtype patch | confirmed: cached Sunny feature CSVs are read with `dtype={"id": str, "well": str}` |
| ablation token | confirmed: `A3_pruned_pf_disagreement_mag` |
| raw beam in pruned A3 | excluded: raw beam feature count = 0 |
| signed PF-beam in pruned A3 | excluded: signed disagreement count = 0 |
| magnitude disagreement retained | confirmed: magnitude disagreement count = 1 |
| PF/disagreement column count | PF=7, disagreement_mag=1, total added=8 |
| output/cache paths | writable before run |
| leakage flags | no true TVT feature use; GroupKFold by well; no negative-weight blend dependency |

## Ablation Metrics

| ablation | mean_rmse | delta_mean_vs_A0 | worst_fold_rmse | delta_worst_fold_vs_A0 | worst_well_rmse | delta_worst_well_vs_A0 | fold_wins_vs_A0 | feature_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0_baseline | 11.683915 | 0.000000 | 14.353777 | 0.000000 | 29.176138 | 0.000000 |  | 222 |
| A1_pf | 10.973032 | -0.710883 | 13.123913 | -1.229864 | 26.936434 | -2.239704 | 4/5 | 229 |
| A3_pruned_pf_disagreement_mag | 11.032749 | -0.651165 | 12.980775 | -1.373002 | 28.438381 | -0.737758 | 4/5 | 230 |

## Fold Metrics And Deltas

| fold | A0_baseline | A1_pf | A3_pruned_pf_disagreement_mag | A1_pf_delta_vs_A0 | A3_pruned_pf_disagreement_mag_delta_vs_A0 |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 8.564375 | 9.329498 | 9.384652 | 0.765123 | 0.820277 |
| 1.000000 | 12.309335 | 10.622575 | 10.925850 | -1.686761 | -1.383485 |
| 2.000000 | 8.499089 | 8.351113 | 8.402861 | -0.147976 | -0.096228 |
| 3.000000 | 14.353777 | 12.676511 | 12.748358 | -1.677266 | -1.605419 |
| 4.000000 | 13.415697 | 13.123913 | 12.980775 | -0.291784 | -0.434923 |

## Best Iteration Per Fold

| fold | A0_baseline | A1_pf | A3_pruned_pf_disagreement_mag |
| --- | --- | --- | --- |
| 0 | 158 | 15 | 21 |
| 1 | 44 | 66 | 61 |
| 2 | 9 | 14 | 12 |
| 3 | 8 | 58 | 55 |
| 4 | 5 | 11 | 15 |

## Worst Wells

| ablation | well | rows | rmse | mae |
| --- | --- | --- | --- | --- |
| A0_baseline | 03a935ae | 2786 | 29.176138 | 25.352468 |
| A1_pf | 03a935ae | 2786 | 26.936434 | 22.111218 |
| A3_pruned_pf_disagreement_mag | 03a935ae | 2786 | 28.438381 | 23.690743 |

## Top 10 A3 Pruned Feature Importances Per Fold

| fold | rank | feature | importance_gain | importance_split |
| --- | --- | --- | --- | --- |
| 0 | 1 | pf_ancc_delta | 75608121.008789 | 149 |
| 0 | 2 | sunny_pf_delta_from_anchor | 29939890.931396 | 112 |
| 0 | 3 | pf_z_delta | 27559094.341064 | 238 |
| 0 | 4 | beam_cons_d | 18135374.008545 | 65 |
| 0 | 5 | sunny_pf_minus_beam_abs | 9344884.700684 | 36 |
| 0 | 6 | sunny_pf_path_std | 9071491.110107 | 59 |
| 0 | 7 | spatial_vs_dense | 8033168.090088 | 31 |
| 0 | 8 | beam_stiff_d | 7610726.489014 | 62 |
| 0 | 9 | sunny_pf_loglik_best | 5724083.861328 | 17 |
| 0 | 10 | beam_loose_d | 4964552.915771 | 21 |
| 1 | 1 | pf_ancc_delta | 72899792.883331 | 430 |
| 1 | 2 | pf_z_delta | 61559983.244904 | 534 |
| 1 | 3 | beam_cons_d | 30340335.515289 | 113 |
| 1 | 4 | beam_stiff_d | 11142867.092651 | 95 |
| 1 | 5 | spatial_vs_dense | 8779366.842682 | 132 |
| 1 | 6 | pf_vs_z | 8466036.134613 | 147 |
| 1 | 7 | sunny_pf_delta_from_anchor | 7292369.759460 | 155 |
| 1 | 8 | beam_vloose_d | 7086095.205658 | 234 |
| 1 | 9 | beam_vcons_d | 5108931.896484 | 111 |
| 1 | 10 | sunny_pf_loglik_best | 4585046.084473 | 51 |
| 2 | 1 | pf_ancc_delta | 94642366.194824 | 109 |
| 2 | 2 | beam_cons_d | 15569026.632324 | 37 |
| 2 | 3 | pf_z_delta | 11539196.882080 | 92 |
| 2 | 4 | tvt_dense_d | 9499754.300293 | 28 |
| 2 | 5 | beam_vloose_d | 8923171.960449 | 36 |
| 2 | 6 | sunny_pf_delta_from_anchor | 7285410.036621 | 39 |
| 2 | 7 | sunny_pf_loglik_best | 5537418.900391 | 13 |
| 2 | 8 | tvtF50_ASTNU | 4727731.378418 | 10 |
| 2 | 9 | slp_b_d_50 | 4389774.297363 | 61 |
| 2 | 10 | pf_vs_z | 3799959.681885 | 41 |
| 3 | 1 | pf_ancc_delta | 66787987.765717 | 278 |
| 3 | 2 | beam_cons_d | 27553749.142944 | 123 |
| 3 | 3 | sunny_pf_delta_from_anchor | 26220620.421661 | 208 |
| 3 | 4 | pf_z_delta | 15013700.002808 | 464 |
| 3 | 5 | slp_b_d_50 | 11011731.994812 | 181 |
| 3 | 6 | spatial_vs_dense | 10023113.339722 | 150 |
| 3 | 7 | dtw_cost_range | 7309853.212891 | 54 |
| 3 | 8 | slp_50 | 7055927.070557 | 42 |
| 3 | 9 | tvtF_ASTNU | 6656713.937317 | 56 |
| 3 | 10 | sunny_pf_path_std | 6338478.494385 | 168 |
| 4 | 1 | pf_z_delta | 76516674.124268 | 149 |
| 4 | 2 | sunny_pf_delta_from_anchor | 32686814.356201 | 76 |
| 4 | 3 | pf_ancc_delta | 22932347.797363 | 113 |
| 4 | 4 | beam_vloose_d | 7337055.081055 | 44 |
| 4 | 5 | dtw_cost_range | 6650916.852051 | 18 |
| 4 | 6 | sunny_pf_path_std | 5606942.138672 | 62 |
| 4 | 7 | slp_z | 4587572.369629 | 22 |
| 4 | 8 | form_std_d | 4347676.675293 | 37 |
| 4 | 9 | sunny_pf_loglik_best | 3377301.169922 | 12 |
| 4 | 10 | beam_cons_d | 3308515.880371 | 31 |

Full per-ablation importances are in `outputs/sunny_pf_feature_50w_validate/sunny_pf_feature_importances.csv`.

## Per-Well Movement For A3 Pruned

Top 10 improved wells vs A0:

| well | rows | a3_rmse | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 0bbf5e67 | 4298 | 9.444139 | 17.972299 | -8.528160 |
| 11d0f5ac | 4883 | 10.908691 | 18.522875 | -7.614184 |
| 125be846 | 6510 | 16.068508 | 21.367991 | -5.299482 |
| 0be01c24 | 4738 | 2.385055 | 6.427404 | -4.042349 |
| 0849b4e2 | 5537 | 9.436829 | 13.369196 | -3.932367 |
| 060ab2b8 | 6258 | 3.396137 | 6.735301 | -3.339164 |
| 10be2420 | 3271 | 5.547701 | 8.639156 | -3.091455 |
| 059c8f24 | 6258 | 6.007055 | 8.611404 | -2.604349 |
| 0a57a29c | 5821 | 6.187357 | 8.655678 | -2.468321 |
| 01982c1d | 3941 | 3.347215 | 5.592786 | -2.245570 |

Top 10 harmed wells vs A0:

| well | rows | a3_rmse | a0_rmse | delta_vs_A0 |
| --- | --- | --- | --- | --- |
| 09053135 | 5907 | 20.822815 | 16.343493 | 4.479321 |
| 01869cd4 | 5557 | 8.117058 | 5.364187 | 2.752871 |
| 0955cd6c | 5195 | 7.666063 | 5.025203 | 2.640860 |
| 0e5e560d | 3253 | 6.559212 | 4.463563 | 2.095649 |
| 028d7b28 | 6234 | 11.355780 | 9.312525 | 2.043256 |
| 05948241 | 3879 | 4.014048 | 2.160934 | 1.853114 |
| 015fe0d2 | 4296 | 21.007596 | 19.191249 | 1.816347 |
| 1285a37b | 5597 | 7.807880 | 6.133613 | 1.674266 |
| 109d9d70 | 4215 | 15.202438 | 13.644702 | 1.557736 |
| 122bd617 | 4570 | 10.431317 | 9.452562 | 0.978755 |

## Fold 4 Check

Fold 4 did not collapse. A3 pruned improved fold 4 by -0.434923 RMSE versus A0, from 13.415697 to 12.980775. Best iteration on fold 4 was 15 for A3 pruned, versus 5 for A0 and 11 for A1.

## 50-Well Gate

| Gate | Result |
|---|---|
| mean RMSE improves by at least 0.3 vs A0 | True (-0.651165) |
| at least 4/5 folds improve | True (4/5) |
| worst fold not materially worse, tolerance +0.2 | True (-1.373002) |
| worst well not materially worse, tolerance +0.3 | True (-0.737758) |
| no leakage flags | True |
| no negative-weight blend dependency | True |
| pass | True |

## Decision

A3 pruned passes the 50-well local gate. A1 PF has slightly better mean RMSE in this run, but A3 pruned also passes the stability gates and preserves the disagreement signal without raw beam or signed PF-beam features.

Recommendation: **promote to broader local validation later**, not Azure and not Kaggle. The next run, if approved separately, should be a bounded broader local validation of A0/A1/A3-pruned only, freeze mode only, with the same leakage checks and no candidate CSV generation.
