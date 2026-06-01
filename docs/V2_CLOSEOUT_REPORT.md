# V2 Closeout Report

Date: 2026-05-29

## Decision

**v2 is closed.**

No simple deterministic gate using existing v2 candidate outputs beats `anchor_constant` by 0.3 RMSE. No implementation of `candidate_gate.py` is justified. v1 is preserved as mainline. Azure is blocked. Kaggle is blocked.

---

## Evidence Summary

### Phase 1 — Per-well anchor_gate breakdown

`anchor_gate` (the best v2 selection strategy) selected non-anchor candidates for **9 of 25 wells**.

| Well | anchor_constant RMSE | anchor_gate RMSE | delta | Result |
|---|---|---|---|---|
| 09053135 | 13.2616 | 12.3434 | −0.9182 | IMPROVED |
| 060ab2b8 | 9.0483 | 8.7097 | −0.3386 | IMPROVED |
| 05a0ee4d | 18.3447 | 15.8843 | −2.4604 | IMPROVED |
| 0390d174 | 8.5174 | 9.1242 | +0.6068 | WORSENED |
| 05948241 | 4.9958 | 9.9394 | +4.9437 | WORSENED |
| 02e7fe5a | 8.4144 | 9.1012 | +0.6868 | WORSENED |
| 028d7b28 | 7.3936 | 8.8527 | +1.4591 | WORSENED |
| 0498acab | 5.9961 | 7.1772 | +1.1810 | WORSENED |
| 044af7d1 | 9.8681 | 11.5324 | +1.6643 | WORSENED |

- Non-anchor selections that **helped**: 3/9
- Non-anchor selections that **hurt**: 6/9
- Net aggregate RMSE among those 9 wells: anchor = 10.2177, gate = 10.4684 (**+0.2507 net harm**)
- Full 25-well aggregate: anchor = 12.5483, anchor_gate = 12.6281 (**+0.0798 net harm**)

**Finding:** The gate selects bad candidates 2:1 over good candidates. The 3 helpful selections (two of which have high anchor RMSEs of 13.26 and 18.34) are dominated by the harm from the 6 bad selections on lower-anchor wells.

### Phase 2 — Oracle gate tests (best possible candidate that passes rule)

| Gate rule | Oracle RMSE | delta vs anchor | Verdict |
|---|---|---|---|
| All candidates (no filter) | 8.749 | −3.799 | Oracle only |
| NCC only | 10.156 | −2.393 | Oracle only |
| score_gap > 0.05 | 8.878 | −3.670 | Oracle only |
| anchor_delta_end_abs < 50 | 8.930 | −3.618 | Oracle only |
| max_abs_dtvt_dmd < 0.01 | 9.195 | −3.353 | Oracle only |
| nan_gr_fraction < 0.3 | 10.392 | −2.157 | Oracle only — selects 11 wells |
| calibration_rmse < median | 9.358 | −3.190 | Oracle only — selects 12 wells |
| path_solver only | 14.281 | +1.733 | Worse than anchor even at oracle |
| candidate_spread_mean < 50 | 13.940 | +1.392 | Worse than anchor even at oracle |

**Key insight:** The oracle gap (best possible = 8.75 RMSE) confirms real candidates exist. But the oracle-to-realistic gap is catastrophic for every rule tested.

### Phase 2 — Realistic gate tests (pick highest-scoring candidate that passes rule)

Every realistic gate is **worse than anchor_constant** by a large margin:

| Gate rule | Realistic RMSE | delta vs anchor |
|---|---|---|
| NCC highest score_raw | 82.97 | +70.42 |
| NCC + score_gap > 0.05 | 81.00 | +68.46 |
| NCC + nan_gr_fraction < 0.3 | 50.21 | +37.66 |
| calibration_rmse < 12 + score_gap > 0.05 | 47.23 | +34.68 |
| NCC + nan_gr_fraction < 0.3 + anchor_delta_end_abs < 50 | 24.78 | +12.23 |
| All candidates, pick closest to anchor | 24.64 | +12.09 |
| path_solver index=0 only | 26.88 | +14.34 |
| NCC + anchor_delta_end_abs < 30 | 27.53 | +14.98 |
| calibration_rmse < 11 + anchor_delta_end_abs < 30 | 18.89 | +6.34 |

**No realistic gate beats anchor. The minimum realistic delta is +6.34 RMSE. The gate threshold of −0.3 RMSE is not met by any tested rule.**

### Root cause analysis

The fundamental problem is **candidate score miscalibration**, not gate design:

1. `candidate_score_raw` from NCC path scoring does not correlate with whether the candidate is actually close to true TVT.
2. The highest-scoring NCC candidates are consistently wrong by 80+ RMSE because the score measures something other than TVT proximity.
3. `path_solver` candidates are more bounded (worst case ~26 RMSE at realistic) but still worse than anchor in aggregate — they over-correct in the wrong direction.
4. `oracle_best` for NCC candidates (which uses `candidate_rmse_to_true` directly) achieves RMSE ~10.2 — meaning good NCC candidates exist but are never the top-scored ones.
5. The `nan_gr_fraction < 0.3` oracle sweep shows: oracle RMSE = 10.39 with 11 wells selected, but those 11 wells at realistic selection yield RMSE 50+. The score ordering within those 11 wells is inverted.

**Conclusion:** The candidate ranking problem cannot be solved with a simple column threshold. The score function is fundamentally uncorrelated with prediction quality. This was also the conclusion of rank_fix, rank_debug, and the public notebook audit.

---

## Decision Gates — All Failed

| Gate | Required | Actual | Pass? |
|---|---|---|---|
| Best realistic gate beats anchor by ≥0.3 RMSE | RMSE < 12.248 | Best realistic = 18.89 | **FAIL** |
| Oracle anchor_gate (existing model) beats anchor | RMSE < 12.248 | 12.628 | **FAIL** |
| Any simple rule closes oracle gap | RMSE < 12.248 | None | **FAIL** |

---

## What Is Preserved

- **v1 pipeline** (`train.py`, `inference/rogii-rolling_inference_only.py`, `rogii_pipeline/`) — unchanged, mainline.
- **v2 ablation outputs** under `outputs/v2_ablation/` — preserved for future reference, not deleted.
- **v2 modules** (`rogii_pipeline/candidate_ranker.py`, `rogii_pipeline/path_solver.py`, `rogii_pipeline/ncc_drift.py`, etc.) — present but blocked from use.

---

## What Is Closed

All v2 experimental branches:

| Branch | Final status |
|---|---|
| path/NCC candidate generation | Closed — oracle signal exists but selection is unsolvable with simple gates |
| rank_fix / candidate ranker | Closed — best = 12.628 (worse than anchor 12.548) |
| anchored_dtw_debug | Closed — RMSE 189, catastrophically failed |
| seq_debug / sequence CNN | Closed — RMSE 14.06, worse than anchor |
| Gate search (this report) | Closed — no realistic gate reaches threshold |

---

## Azure and Kaggle Status

- **Azure: BLOCKED.** No local evidence justifies cloud training. Gate requires 50/100-well local evidence better than anchor; no such evidence exists.
- **Kaggle: BLOCKED.** v1 is the strongest known local pipeline. No new artifact or inference improvement has been validated. Submitting v2 anything would be worse than v1.

---

## What Would Change These Decisions

Azure unblocks only if a local 25-well diagnostic beats anchor_constant by ≥0.3 RMSE with a realistic (non-oracle) selection rule, across a method not already tried.

Kaggle unblocks only if a validated artifact from a full-well training run (Azure or local) produces an OOF RMSE that improves on v1 reference (~12.4).

Neither condition is met.

---

## Recommended Next Action (When Resources Allow)

The only live signal in the entire v2 experiment is the oracle gap (oracle = 8.75 vs anchor = 12.55). This proves there are good candidates in the existing pool. The failure is entirely in ranking, not candidate generation.

The productive question is not "build a new candidate" — it is: **"what feature of the oracle-best candidate separates it from the highest-scored candidate for the same well?"**

This is a per-well post-hoc analysis of the existing `rank_candidate_table.csv` (3800 rows × 37 columns), requiring no training and no Azure. It is the only unfired diagnostic that could potentially expose a simple rule that was not tried in this session.

If that analysis finds a separating feature with a high-confidence threshold on all 25 wells, that and only that justifies re-running `--mode gate_debug`.

This analysis is deferred. No action should be taken until the next session with fresh credit budget.

---

*Report generated: 2026-05-29. No files were modified. No training was run. No Azure was launched. No Kaggle submission was made.*
