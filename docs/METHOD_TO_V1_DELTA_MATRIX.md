# Method To V1 Delta Matrix

Last updated: 2026-05-30.

Purpose: map public-method claims to the current v1 repo and identify the real deltas. This is a planning artifact only. It does not authorize training, Azure, Kaggle submission, or v1 code changes.

| Method / claim | Present in v1? | Evidence | Missing piece | Inference-safe? | Patch size | Expected upside | Risk |
|---|---:|---|---|---:|---|---|---|
| Residual target: `TVT - last_known_TVT` | Yes | `inference/rogii-rolling_inference_only.py` assigns `target = TVT - last_tvt`; `train.py` trains on `target` and reconstructs absolute TVT | None for v1 | Yes | None | Already captured | Low |
| Physics formula: `TVT = -Z + ANCC + b_well` | Yes, via proxies | `tvtF_*`, `tvtFw_*`, `tvtF50_*`, `tvt_dense*` in inference and feature list | Possibly stronger plane/KNN implementation from public methods | Yes if using test-computable proxies | Medium | Medium if public plane features are materially better | Medium |
| Train-only formation tops handled safely | Mostly yes | `FORMATIONS`, formation imputer, dense ANCC imputer, `self_wid` exclusion for train CV | Need audit exact leave-one-well behavior for all formation proxy families | Yes when using imputed proxies | Small/medium | Medium | Leakage risk if raw train-only tops leak by well |
| FormationPlaneKNN / row KNN formation imputation | Partial | v1 has formation imputer and dense ANCC imputer | Public methods include richer `FormationPlaneKNN`, `RowKNN`, plane gradients, apparent dip | Yes | Medium | Medium/high | Medium; easy to overfit XY/trajectory |
| Beam search features | Yes | `beam_cons_d`, `beam_loose_d`, `beam_vcons_d`, `beam_sm5_d`, `beam_vloose_d`, `beam_mid_d`, `beam_stiff_d`, `beam_mean_d`, `beam_std_d`, `beam_med_d` | Public variants may include different beam configs and transition penalties | Yes | Small/medium | Low/medium | Runtime and duplication |
| Particle Filter features | Yes | `pf_ancc`, `pf_z`, `pf_ancc_delta`, `pf_z_delta`, `tdpf*` | Public variants may include multiple PF configurations and feature interactions | Yes | Medium | Medium | Runtime |
| Self-NCC / multi-scale correlation | Yes | `multi_scale_ncc`, `sc8_*`, `sc15_*`, `sc25_*`, `sc_ens_d`, `sc_trust`, `tdsc*` | Public `NCC-anchor`, `visible_gr_shift`, and confidence features are not fully mirrored | Yes | Medium | Medium | False matches if used as direct predictor |
| xcorr_tvt / local correlation features | Partial | v1 has self-NCC and typewell residual offsets | Explicit `GR_xcorr_tvt`, `GR_xcorr_conf`, `GR_xcorr_smooth`, `GR_xcorr_residual` from public drift tree are not separate v1 features | Yes | Medium | Medium | Can be noisy without gating |
| GR detrending / normalization | Partial | v1 has GR rolling, derivatives, envelope, lag/lead, energy, calibration | Public methods include normalized GR, visible shift, DWT residual, outlier analysis | Yes | Small/medium | Medium | Low |
| DWT / wavelet GR features | Partial | v1 has DTW and stochastic DTW, but not explicit PyWavelets DWT features in baseline list | Add `gr_dwt_approx`, `gr_dwt_detail_energy`, `gr_dwt_residual` | Yes | Small | Medium | Needs `pywt` dependency |
| DTW / stochastic DTW | Yes | `dtw_ens_d`, `dtw_stoch_mean_d`, `dtw_stoch_std`, `dtw_stoch_cv`, `dtw_r*`, `tddtw*` | Public exact settings may differ | Yes | None/small | Already captured | Runtime |
| Trajectory kinematics | Partial | v1 has `z`, `dx`, `dy`, `dz`, `dxy`, `dzdmd`, `dxdmd`, `dydmd` | Public drift tree includes inclination, azimuth, dogleg, build rate, apparent dip direction | Test has X/Y/Z, so yes, but post-PS trajectory is downstream-risk | Medium | Medium | Leakage/distribution risk |
| Anchor short-window slopes | Partial | v1 has `slp_all`, `slp_50`, `slp_b_d_all`, `slp_b_d_50` | Public v4 includes `anchor_slope_k10`, `anchor_slope_k25`, `anchor_slope_k50`, `tvt_extrap_k*`, slope acceleration | Yes | Small | Medium | Low |
| Estimator divergence features | Partial | v1 has `sig_std`, `sig_mean_d`, `pf_vs_spatial`, `pf_vs_dense`, `spatial_vs_dense`, `beam_vs_spatial`, `sc_vs_beam`, `dtw_vs_*` | Public v4 adds a fuller pairwise drift set such as `form_vs_ncc`, `ncc_vs_pf`, `beam_vs_pf`, `estimator_drift_range` | Yes | Small | Medium | Low |
| LightGBM family | Yes | `train.py`, `rogii_pipeline/training.py`, Azure artifact has `lightgbm-1..3` | None | Yes | None | Already captured | Low |
| CatBoost family | No | `environment.yml` lacks CatBoost; `training.py` has no CatBoost family | Add CatBoost CV family and artifact inference support | Yes | Medium/high | High | Dependency, artifact loading, runtime |
| XGBoost family | No | `environment.yml` lacks XGBoost; `training.py` has no XGBoost family | Add XGBoost CV family and artifact inference support | Yes | Medium/high | High | Dependency, artifact loading, runtime |
| HistGradientBoosting family | No | Public `drift_ncc_tree` uses HGB; current v1 does not | Add optional HGB family if memory/runtime acceptable | Yes | Medium | Medium/high | Runtime and model persistence |
| Ridge / NNLS stack | No | v1 uses inverse-RMSE weighting only | Add OOF blend optimizer over model-family OOF predictions | Yes | Medium | High when model families are diverse | Overfit if tuned on weak OOF |
| Stochastic hill-climb blend | No | Public `dwt_based`/`ultra_sub9` use hill climbing; v1 uses inverse-RMSE | Add deterministic seeded hill-climb over OOF columns | Yes | Medium | High | Overfit if too unconstrained |
| Median ensemble | Partial | v1 has no median blend; public notebooks use defensive alternates | Add diagnostic median/simple average blend over model outputs | Yes | Small | Low/medium | Usually conservative |
| Worst-well bias correction | Partial | v1 records worst wells and applies global alpha/smoothing | No systematic per-well failure classifier or bias correction | Maybe, if based only on test-computable features | Medium | Unknown | High leakage risk if learned from well identity |
| Smoothing/postprocess | Yes | `run_postprocess_sweep`, `apply_postprocess_delta`, `sg_smooth`; Azure v1 used alpha `1.01`, window `21`, poly `3` | Public methods may use wider Optuna ranges and PF blend | Yes | Small | Low/medium | Can overfit CV |
| Public artifact baselines | No, not as ledgered workflow | Public notebooks are pulled locally, but no submission ledger exists | Add source-linked benchmark process and ledger | Yes | Docs/process first | High for LB calibration | Reproducibility and legality must be explicit |
| Exact coordinate overlap blend | No | Appears in public blend/TabICL methods | Keep isolated; do not fold into honest v1 CV | Test-time only if competition-legal, but high leakage-risk | Medium | Unknown/high on LB | High private-LB instability |
| Top v2 disagreement feature: `max_abs_ncc_vs_path_tvt` | No exact feature | v1 has related `dtw_vs_*`, `pf_vs_*`, `sc_vs_beam`, `sig_std` | Only add if source-linked and proven useful | Yes | Small | Low/medium | v2 rank/fix failed |
| Top v2 disagreement feature: `max_abs_ncc_delta_from_anchor` | No exact feature | v1 has related `sc*_d`, `sc_ens_d`, `hyb_d` | Only add if cheap and validated with v1.5 stack | Yes | Small | Low/medium | v2 rank/fix failed |

## Immediate Delta Conclusion

The missing high-upside piece is not the basic physics formula. v1 already has that.

The highest-value implementation target is:

1. model-family diversity: CatBoost, XGBoost, optional HistGradientBoosting
2. OOF blend optimization: NNLS/Ridge/hill-climb/median diagnostics
3. small public v4 feature deltas: DWT GR, estimator divergence, short slopes, trajectory kinematics, NCC-anchor/visible-GR shift

Do not revive v2 as a standalone solver path.

