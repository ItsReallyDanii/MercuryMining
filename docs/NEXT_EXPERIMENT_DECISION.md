# Next Experiment Decision

Date: 2026-05-29.

Constraint: credit-safe only. No Azure, no Kaggle, no full all-well training, no new architecture branches, no continuation of failed sequence CNN work unless explicitly requested.

## Decision Summary

The next action should be a small local diagnostic patch, not a model expansion:

1. Implement a clean anchored DTW/windowed-SAD typewell inversion baseline from the public `anchored_seq_cnn` notebook.
2. Test it locally on 25 wells under GroupKFold-style held-out diagnostics or direct train-well post-PS scoring.
3. Compare only against `anchor_constant`, current v2 path/NCC outputs, and v1 reference where available.
4. If it fails to beat anchor by at least 0.3 RMSE, stop this v2 direction.

Azure remains blocked.

## Ranked Actions

| Rank | Action | Expected RMSE upside | Implementation risk | Runtime/credit cost | Leakage risk | Under 10 min local? | Decision |
|---:|---|---|---|---|---|---|---|
| 1 | Clean anchored DTW/windowed-SAD baseline around `TVT_input` anchor | Medium. Public notebook uses it as final primary inference; our exact variant is untested. | Low. Pure NumPy/Pandas, no training. | Low. 25 wells should be quick. | Medium if using post-PS GR/Z; acceptable as test-available but must be ablated. | Yes, likely. | Do next. |
| 2 | GR outlier/reliability gate for path/NCC/DTW estimates | Medium. Current ranker fails because bad candidates hurt more than good candidates help. | Low-medium. Needs diagnostics, not a broad model. | Low. | Low-medium. Uses GR/test-safe features. | Yes. | Do only after DTW baseline exists. |
| 3 | Patch v1 with anchored DTW/SAD features, then retrain existing LightGBM locally | Medium-high if DTW baseline has signal. | Medium. Touches v1-adjacent feature surface. | Medium. Could exceed 10 minutes depending fold count. | Medium. Must preserve trajectory ablations. | Not guaranteed. | Not first. Requires DTW diagnostic pass. |
| 4 | Improve candidate ranker again | Low. `rank_fix` still lost to anchor. | Medium. More complexity without evidence. | Low-medium. | Low. | Yes. | Do not continue now. |
| 5 | Continue sequence CNN | Low. Local `seq_debug` failed all gates. | Medium-high. | Medium. | Medium due post-PS trajectory. | Not reliably. | Blocked. |
| 6 | Replica of public DWT/PF/beam/ultra stack | High theoretical upside, but v1 already overlaps heavily. | High. Artifact lineage and many moving parts. | High. | Medium-high due trajectory/spatial and possible artifact leakage. | No. | Blocked under current constraints. |
| 7 | TabICL/PF artifact inference stack | Unknown/high public upside. | High. Requires external artifacts/GPU/mirror. | High. | High, includes exact coordinate overlap paths. | No. | Blocked. |
| 8 | H-blend/public submission blend | Unknown but likely leaderboard-oriented. | High. Depends on external submissions/artifacts. | Medium-high. | High. | No. | Blocked. |

## Why The Anchored DTW Patch Is First

Supported by current evidence:
- Candidate generation has oracle signal (`8.749300` RMSE), but learned selection failed.
- Public `anchored_seq_cnn` contains a direct, no-training alignment method that avoids learned candidate selection.
- The method is small: for each row, compare a window of horizontal GR against sliding typewell GR windows inside a +/-300 ft anchor band and choose the minimum SAD.
- It can be tested locally without Azure, Kaggle, or full training.

Plausible but not demonstrated:
- This can outperform our current path/NCC selectors because it solves a narrower matching problem and uses the anchor band to avoid global false matches.
- It may serve as a feature for v1 even if it is not strong as a standalone predictor.

Speculative:
- It will reproduce public notebook leaderboard behavior. The public notebook uses attached artifacts and a pre-engineered table, so only the local DTW sub-method is reproducible from source.

## Exact Next Local-Only Patch Prompt

Implement only a local diagnostic for anchored DTW/windowed-SAD typewell inversion. Do not modify v1, do not run Azure, do not submit Kaggle, do not train models.

Create `rogii_pipeline/anchored_dtw.py` and add `train_v2_ablation.py --mode anchored_dtw_debug`.

Method:
- For each well, identify post-Prediction-Start rows where `TVT_input` is null.
- Anchor each row to last known pre-PS `TVT_input`.
- Use horizontal `GR` with neutral interpolation/fill that does not use `TVT`.
- Load the matching typewell `TVT,GR`.
- For each post-PS row, build a horizontal GR window of width 25 rows on each side.
- Search typewell GR windows within +/-300 ft of the anchor.
- Score by sum absolute difference or normalized absolute difference.
- Predict the typewell TVT at the best matching window center.
- Fall back to anchor when no valid match exists.
- Also compute optional `z_physics = anchor + (z_at_anchor - z_now)` as a separate diagnostic, not blended by default.

Outputs:
- `outputs/v2_ablation/anchored_dtw_results.json`
- `outputs/v2_ablation/anchored_dtw_per_well.csv`
- `outputs/v2_ablation/anchored_dtw_predictions.csv`
- `outputs/v2_ablation/anchored_dtw_decision_report.md`

Compare:
- `anchor_constant`
- `z_physics`
- current v2 `path_only` if cheap/reused
- current v2 `ncc_path_level` if cheap/reused
- `anchored_dtw_sad`

Gate:
- If anchored DTW does not beat anchor by at least 0.3 RMSE on 25 wells, stop this v2 line.
- If it beats anchor by at least 0.3 RMSE on 25 wells, run a 50-well local diagnostic.
- If 50-well local remains better than anchor and approaches/bests v1 reference around 12.4, then consider a tiny v1 feature patch.
- Azure remains blocked until local 50/100-well diagnostics justify it.

Suggested command:

```powershell
.\.venv\Scripts\python.exe train_v2_ablation.py --mode anchored_dtw_debug --output-dir outputs/v2_ablation --max-medium-wells 25
```

## Azure/Kaggle Status

Azure remains blocked.

Kaggle submission remains blocked.

Full all-well training remains blocked.
