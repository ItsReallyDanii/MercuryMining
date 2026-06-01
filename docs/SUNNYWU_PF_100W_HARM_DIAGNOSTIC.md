# SunnyWu PF 100W Harm Diagnostic

Last updated: 2026-06-01.

Scope: diagnostic only. No Azure, no Kaggle, no submission CSV, no candidate submission generation, no v1 inference modification, no scale beyond 100 wells, no feature changes, no clipping, no robust objective, no training-budget nudge, and no public-output blending.

## Data Availability

| Input | Available | Consequence |
|---|---|---|
| `docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json` | true | recurring harmed/improved lists, fold metrics, best iterations, and seed-level gates are available |
| seed output directories | True | full per-well A1/A3 contrasts are available when directories are present |
| dataset root | True | GR missingness, anchor length, post-PS count, and Z movement are available when present |
| PF feature cache | True | PF std/loglik/disagreement distributions are available when present |

The regenerated artifacts are sufficient for the full requested harm diagnostic. This script did not train or regenerate PF features; it only read the regenerated artifacts and raw data.

## Recurring Harmed Wells

| well | appearance_count | seeds | primary_watched |
| --- | --- | --- | --- |
| 125be846 | 3 | [17, 42, 73] | True |
| 059c8f24 | 3 | [17, 42, 73] | True |
| 10be2420 | 2 | [42, 73] | True |
| 09053135 | 2 | [17, 42] | False |
| 14fee784 | 2 | [42, 73] | True |
| 015fe0d2 | 2 | [17, 73] | False |
| 155887bb | 2 | [17, 73] | False |
| 12f0cd90 | 1 | [42] | False |
| 206b6193 | 1 | [42] | False |
| 201661b5 | 1 | [42] | False |
| 1550491d | 1 | [42] | False |
| 1bcb2fcf | 1 | [42] | False |
| 173ed841 | 1 | [17] | True |
| 19871e7f | 1 | [17] | False |
| 137d1e44 | 1 | [17] | False |
| 12203f2a | 1 | [17] | False |
| 0bbf5e67 | 1 | [17] | False |
| 1f9afacb | 1 | [73] | False |
| 122bd617 | 1 | [73] | False |
| 14ab73fb | 1 | [73] | False |
| 15e154a1 | 1 | [73] | False |

## Recurring Improved Wells

| well | appearance_count | seeds | primary_watched |
| --- | --- | --- | --- |
| 2075c696 | 3 | [17, 42, 73] | False |
| 1a730ac2 | 3 | [17, 42, 73] | False |
| 0849b4e2 | 3 | [17, 42, 73] | False |
| 1b08ed48 | 2 | [42, 73] | False |
| 10a1281a | 2 | [17, 42] | False |
| 200d233d | 2 | [17, 73] | True |
| 1fdbba44 | 2 | [17, 73] | False |
| 1b6ba517 | 2 | [17, 73] | False |
| 0bbf5e67 | 1 | [42] | False |
| 10b89021 | 1 | [42] | False |
| 0390d174 | 1 | [42] | False |
| 03a935ae | 1 | [42] | False |
| 071d7b45 | 1 | [42] | False |
| 1aaf1da0 | 1 | [17] | False |
| 028d7b28 | 1 | [17] | True |
| 1e5e3573 | 1 | [17] | False |
| 206b6193 | 1 | [73] | False |
| 1285a37b | 1 | [73] | False |
| 1a68190b | 1 | [73] | False |

## Primary Watched Wells

| well | harmed_seed_count | harmed_seeds | improved_seed_count | improved_seeds | raw_data_available | pf_cache_available |
| --- | --- | --- | --- | --- | --- | --- |
| 028d7b28 | 0 |  | 1 | 17 | True | True |
| 059c8f24 | 3 | 17,42,73 | 0 |  | True | True |
| 08fecf00 | 0 |  | 0 |  | True | True |
| 109d9d70 | 0 |  | 0 |  | True | True |
| 10be2420 | 2 | 42,73 | 0 |  | True | True |
| 125be846 | 3 | 17,42,73 | 0 |  | True | True |
| 14fee784 | 2 | 42,73 | 0 |  | True | True |
| 173ed841 | 1 | 17 | 0 |  | True | True |
| 1b1eba53 | 0 |  | 0 |  | True | True |
| 1beca81d | 0 |  | 0 |  | True | True |
| 200d233d | 0 |  | 2 | 17,73 | True | True |
| 20402d71 | 0 |  | 0 |  | True | True |

## Harmed Vs Improved Diagnostic Availability

| top_list_status | rows | mean_A3_delta_top_list | raw_available | pf_cache_available | full_per_well_available | gr_missing_fraction_mean | pre_ps_anchor_length_mean | pf_path_std_mean | pf_loglik_mean | disagreement_p95_mean | pf_nan_gr_fraction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| harmed | 30 | 2.639595 | True | True | True | 0.315455 | 1693.933333 | 5.330456 | -1074.611580 | 16.292490 | 0.345831 |
| improved | 30 | -3.908852 | True | True | True | 0.246157 | 1783.466667 | 5.938077 | -932.510665 | 19.552317 | 0.259347 |
| not_top10 | 69 |  | True | True | True | 0.270681 | 1713.304348 | 6.235463 | -900.223855 | 17.645552 | 0.293508 |

## Fold 2 / Fold 4 Analysis

| seed | fold | A0_rmse | A1_rmse | A3_rmse | A1_delta_vs_A0 | A3_delta_vs_A0 | A0_best_iteration | A1_best_iteration | A3_best_iteration | focus_fold | A3_fold_win | harmed_well_count_in_fold | harmed_well_count_note | disagreement_p95_harmed_mean | disagreement_p95_improved_mean | disagreement_distribution_note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 2 | 18.312744 | 18.437141 | 18.592692 | 0.124398 | 0.279948 | 15 | 21 | 22 | True | False | 3 | inferred from regenerated OOF row order | 20.784434 | 21.726907 | computed from regenerated PF cache when harmed/improved wells exist in fold |
| 42 | 4 | 10.796863 | 10.943987 | 11.021039 | 0.147124 | 0.224175 | 16 | 11 | 11 | True | False | 2 | inferred from regenerated OOF row order | 2.473578 | 13.011962 | computed from regenerated PF cache when harmed/improved wells exist in fold |
| 17 | 2 | 17.767469 | 17.617102 | 17.745364 | -0.150367 | -0.022105 | 29 | 26 | 25 | True | True | 5 | inferred from regenerated OOF row order | 19.802495 | 20.033397 | computed from regenerated PF cache when harmed/improved wells exist in fold |
| 17 | 4 | 10.793684 | 10.750518 | 10.828925 | -0.043167 | 0.035241 | 19 | 20 | 21 | True | False | 2 | inferred from regenerated OOF row order | 8.561995 | 22.012484 | computed from regenerated PF cache when harmed/improved wells exist in fold |
| 73 | 2 | 18.740347 | 18.695971 | 19.018506 | -0.044376 | 0.278159 | 15 | 10 | 6 | True | False | 3 | inferred from regenerated OOF row order | 18.637704 | 21.488206 | computed from regenerated PF cache when harmed/improved wells exist in fold |
| 73 | 4 | 11.155378 | 11.224034 | 11.418435 | 0.068656 | 0.263058 | 11 | 12 | 9 | True | False | 2 | inferred from regenerated OOF row order | 2.473578 | 31.013006 | computed from regenerated PF cache when harmed/improved wells exist in fold |

Fold 2 and fold 4 are weak across regenerated seeds. Per-well fold membership was inferred from OOF row order and GroupKFold grouping; disagreement summaries are computed from regenerated PF cache where harmed/improved wells exist in the fold.

## A1 Vs A3 Comparison

The regenerated robustness report shows A3 pruned improves over A0 on mean RMSE, but A1 is stronger than A3 on seeds 17 and 42. A3 remains unstable because it wins only 3/5, 3/5, and 2/5 folds across seeds and weakens fold 2/fold 4 behavior.

## Candidate Guard Matrix

| guard | features | test_safe | leakage_risk | evidence_available_now | expected_effect | implementation_cost | strong_enough_for_guarded_100w | reason | sunny_pf_loglik_best_mean_available | sunny_pf_loglik_best_mean_harmed_mean | sunny_pf_loglik_best_mean_improved_mean | sunny_pf_loglik_best_mean_harmed_median | sunny_pf_loglik_best_mean_improved_median | sunny_pf_path_std_mean_available | sunny_pf_path_std_mean_harmed_mean | sunny_pf_path_std_mean_improved_mean | sunny_pf_path_std_mean_harmed_median | sunny_pf_path_std_mean_improved_median | sunny_pf_minus_beam_abs_p90_available | sunny_pf_minus_beam_abs_p90_harmed_mean | sunny_pf_minus_beam_abs_p90_improved_mean | sunny_pf_minus_beam_abs_p90_harmed_median | sunny_pf_minus_beam_abs_p90_improved_median | sunny_pf_minus_beam_abs_p95_available | sunny_pf_minus_beam_abs_p95_harmed_mean | sunny_pf_minus_beam_abs_p95_improved_mean | sunny_pf_minus_beam_abs_p95_harmed_median | sunny_pf_minus_beam_abs_p95_improved_median | sunny_pf_minus_beam_abs_p99_available | sunny_pf_minus_beam_abs_p99_harmed_mean | sunny_pf_minus_beam_abs_p99_improved_mean | sunny_pf_minus_beam_abs_p99_harmed_median | sunny_pf_minus_beam_abs_p99_improved_median | gr_missing_fraction_available | gr_missing_fraction_harmed_mean | gr_missing_fraction_improved_mean | gr_missing_fraction_harmed_median | gr_missing_fraction_improved_median | sunny_pf_nan_gr_fraction_post_mean_available | sunny_pf_nan_gr_fraction_post_mean_harmed_mean | sunny_pf_nan_gr_fraction_post_mean_improved_mean | sunny_pf_nan_gr_fraction_post_mean_harmed_median | sunny_pf_nan_gr_fraction_post_mean_improved_median | pre_ps_anchor_length_available | pre_ps_anchor_length_harmed_mean | pre_ps_anchor_length_improved_mean | pre_ps_anchor_length_harmed_median | pre_ps_anchor_length_improved_median | tvt_input_anchor_depth_available | tvt_input_anchor_depth_harmed_mean | tvt_input_anchor_depth_improved_mean | tvt_input_anchor_depth_harmed_median | tvt_input_anchor_depth_improved_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A: use A3 only when PF confidence is high | sunny_pf_loglik_best, sunny_pf_path_std | True | low if computed from test-safe PF features only | True | could suppress low-confidence PF wells that drive worst-well regression | low-medium | False | harmed wells show weaker PF loglik on average, but path-std overlap is broad; not enough for a clean guard | True | -1074.611580 | -932.510665 | -923.302881 | -860.054512 | True | 5.330456 | 5.938077 | 4.150248 | 4.818834 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B: fall back to A1/A0 when disagreement magnitude is extreme | sunny_pf_minus_beam_abs p90/p95/p99 | True | low if thresholds are learned inside CV only | True | targets the pruned A3 disagreement channel directly | low | False | top improved wells have higher disagreement magnitude than harmed wells, so an extreme-disagreement fallback would likely suppress useful cases |  |  |  |  |  |  |  |  |  |  | True | 14.585357 | 18.493011 | 14.408822 | 18.688202 | True | 16.292490 | 19.552317 | 16.032060 | 21.397368 | True | 17.922790 | 21.769224 | 20.183663 | 22.286756 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C: fall back when GR missingness is high | GR missingness fraction | True | low | True | could suppress PF when GR matching is underconstrained | low | False | harmed wells have higher GR missingness on average, but overlap with improved wells is too large for a standalone guard |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | True | 0.315455 | 0.246157 | 0.326937 | 0.228080 | True | 0.345831 | 0.259347 | 0.354906 | 0.249955 |  |  |  |  |  |  |  |  |  |  |
| D: fall back when pre-PS anchor length is short | pre-PS TVT_input count, anchor TVT_input depth | True | low | True | could suppress wells with weak anchor calibration | low | False | harmed wells have slightly shorter anchors on average, but this is weak and overlapping |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | True | 1693.933333 | 1783.466667 | 1702.000000 | 1744.000000 | True | 11521.892000 | 11824.101333 | 11459.090000 | 11944.080000 |
| E: fall back on fold-2-like regime if detectable | test-safe trajectory/GR/PF summaries, not fold ID | conditional | medium; fold ID itself is not a deployable feature | True | could address split-sensitive behavior if a real regime signature exists | medium-high | False | fold 2 and 4 are weak, but using fold identity is not deployable and no strong test-safe regime signature is established |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| F: suppress A3 when PF path std/loglik indicates low confidence | sunny_pf_path_std, sunny_pf_loglik_best | True | low if thresholding is CV-local | True | similar to Guard A, likely most aligned with observed instability | low-medium | False | same evidence as Guard A: plausible but too overlapping for a guarded validation without a stronger threshold study | True | -1074.611580 | -932.510665 | -923.302881 | -860.054512 | True | 5.330456 | 5.938077 | 4.150248 | 4.818834 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

## Assessment

No guard is strong enough to justify a guarded 100w validation. The strongest plausible signal is PF/GR confidence: harmed wells have higher GR/PF GR missingness and worse PF loglik on average. However, overlap with improved wells is broad, and disagreement magnitude is actually higher for improved wells, making a simple disagreement-extreme fallback risky.

Tier 2 training nudge should remain delayed. The current evidence says PF has signal, but A3 disagreement is not robust enough and no non-leaky guard is justified yet.

Final recommendation: **keep Sunny PF as research-only**.
