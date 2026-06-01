# SunnyWu Physical Model Audit

Last updated: 2026-06-01.

Scope: static source audit only. No training, no full notebook run, no Kaggle submission, no candidate CSV generation, no v1 modification, and no public-output blending.

## Source

| Field | Finding |
|---|---|
| Kaggle notebook slug | `sunnywu27/rogii-wellbore-tvt-physical-model` |
| Kaggle title | `ROGII Wellbore TVT - Physical Model` |
| Local source path | `public_kaggle_code/sunnywu_physical_model/rogii-wellbore-tvt-physical-model.py` |
| Metadata path | `public_kaggle_code/sunnywu_physical_model/kernel-metadata.json` |
| Source type | Kaggle script, not an `.ipynb` notebook export |
| GPU/TPU | disabled in metadata |
| Internet | disabled in metadata |
| Competition source | `rogii-wellbore-geology-prediction` |
| Dataset sources | none in metadata |
| Model sources | none in metadata |
| Public score claim | not visible in pulled metadata/source; source comments claim local hidden-test-style average `4.71 ft` for PF ensemble but this is not a Kaggle LB claim |

## Classification

| Question | Answer |
|---|---|
| Inference-only, training-dependent, or hybrid? | Inference-only in the ML sense: no model `.fit` or external model training. Hybrid data logic because it uses competition train files if a test well id is also present in train. |
| Artifact-blocked? | No. It depends only on competition train/test CSVs and standard Python packages already common in Kaggle. |
| Requires private/opaque artifacts? | No external artifacts detected. |
| Uses competition train/test data directly? | Yes. It reads test horizontal/typewell files for every test well and reads train horizontal/typewell files for overlapping well ids. |
| Writes `submission.csv`? | Yes. |
| 1-2 well smoke possible? | Yes. A smoke copy can limit `TEST_WELLS` before the main loop and write a temporary smoke CSV. |
| Smoke requires training? | No. |
| Expected smoke runtime | Low to moderate. For 1-2 wells, likely minutes, but PF uses `128` seeds and `500` particles, so cap at 20 minutes and kill at 25. |
| Expected full runtime | Likely much lower than hill-climbing full rerun because there is no 7.4 GB artifact train cache and no model fitting. Exact runtime is unverified. |

## Required Inputs And Mount Paths

Metadata lists no attached datasets other than the competition source.

Source path discovery:

```text
line 23: '/kaggle/input/rogii-wellbore-geology-prediction'
line 24: '/kaggle/input/competitions/rogii-wellbore-geology-prediction'
line 28: glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
```

Expected competition files:

```text
sample_submission.csv
train/{well}__horizontal_well.csv
train/{well}__typewell.csv
test/{well}__horizontal_well.csv
test/{well}__typewell.csv
```

Required columns inferred from source:

- horizontal well: `MD`, `Z`, `GR`, `TVT_input`
- training horizontal well when overlap exists: `TVT`, `Z`, `TVT_input`, formation/contact column such as `EGFDU`
- typewell: `TVT`, `GR`, `Geology`

## Method Summary

### Physical-contact formula for visible/overlapping wells

If a test well id is also present under train, the script loads the train well and typewell, copies train `TVT_input` into the test frame, and computes a formation-contact physical TVT estimate:

```text
line 52: def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
line 54: ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
line 58: offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
line 59: return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset
line 293: if wid in train_wids:
line 295: hw_tr, tw_tr = load_well(wid, 'train')
line 296: hw_te['TVT_input'] = hw_tr['TVT_input'].values
line 297: tvt_phys = tvt_from_contacts(hw_tr, tw_tr)
```

Audit note: this is legal only if the competition test rows include wells whose labels are already public in train. It is not a general hidden-well inference method. It also uses train-only `TVT` labels inside the physical formula for overlapping wells, so any smoke report must separate overlapping visible wells from hidden test wells.

### Hidden-well particle filter

For non-overlapping wells, the final prediction uses likelihood-weighted PF only:

```text
line 62: def run_particle_filter(hw, tw, n_particles=500, seed=42):
line 68: kn = hw[hw['TVT_input'].notna()]
line 69: ev = hw[hw['TVT_input'].isna()]
line 78: tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
line 81: tail = kn.tail(30)
line 91: pos = ls + 2.0 * rng.standard_normal(N)
line 100: gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
line 116: eg = np.interp(tvt_p, tw_tvt, tw_gr)
line 118: lk = np.exp(-0.5 * np.minimum(d**2, 600.))
line 135: res[i] = float(np.dot(w, pos - z_v[i]))
line 142: def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0):
line 149: for s in range(n_seeds):
line 156: weights = np.exp(liks_n / scale)
line 159: return (weights[:, None] * np.stack(preds, 0)).sum(0)
```

Important features of the PF:

- It anchors at the last known `TVT_input`.
- It tracks `pos = TVT + Z`, then derives `TVT = pos - Z`.
- It uses post-PS `Z` and interpolated post-PS `GR`.
- It scores particles by matching horizontal `GR` against typewell `GR` at candidate TVT.
- It uses 128 random seeds and likelihood-weighted averaging.

Leakage/downstream-feature risk: this uses post-PS `Z` and `GR`. `GR` is a legitimate observed log in the competition; post-PS trajectory `Z` may be downstream of geosteering decisions and should be treated as leaderboard/distribution-risky in our own modeling. This method is still valuable as a public physical/PF baseline.

### Beam-search ensemble

The script also computes a 14-config beam ensemble:

```text
line 162: BEAM_CONFIGS = [
line 183: def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
line 198: MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
line 248: def run_beam_ensemble(hw, tw):
line 263: beam_results = [beam_search(...)]
line 266: beam_mean = np.stack(beam_results, 0).mean(0)
```

However, for hidden wells the final submission ignores `tvt_beam`:

```text
line 314: # 14-config beam ensemble
line 317: tvt_beam = run_beam_ensemble(hw_te, tw_ref)
line 330: # Hidden well: PF-only (beam hurts bimodal-drift wells)
line 331: tvt_val = float(tvt_pf[ridx])
```

This is useful methodologically: the author found beam helped enough to keep as a diagnostic, but PF-only was selected for hidden wells.

## Training And Artifact Loads

Static grep found no ML training calls and no model/artifact loads.

`.fit` cells/snippets:

```text
None found.
```

Model/artifact load cells/snippets:

```text
None found. No joblib/pickle/torch/model load path appears in source.
```

Data loads:

```text
line 47: hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
line 48: tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv'))
line 273: sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))
```

Submission write:

```text
line 335: submission = pd.DataFrame(rows)
line 336: submission.to_csv('submission.csv', index=False)
```

## Smoke Feasibility

Smoke is feasible without training or external artifacts.

Minimum smoke copy requirements:

1. Copy the source to `output/sunnywu_physical_model_smoke/run_sunnywu_physical_smoke.py`.
2. Add a smoke parameter or constant limiting `TEST_WELLS` to 1-2 wells immediately after line 41.
3. Keep `n_seeds=128` for fidelity unless the first smoke threatens the 20-minute cap; if reduced, label it as runtime-only validation, not score evidence.
4. Add stage logs around input discovery, selected wells, train-overlap detection, PF start/end, beam start/end, and CSV write.
5. Write only a smoke CSV under `output/sunnywu_physical_model_smoke/`, not a candidate submission.
6. Report whether selected wells are overlapping train wells or hidden-only wells.

Smoke blockers:

- None from artifacts.
- Requires local/Kaggle competition data mount.
- Must guard against accidental full test run if the smoke limiter is omitted.

## Smoke Result

Local guarded smoke completed.

| Field | Result |
|---|---|
| Smoke script | `output/sunnywu_physical_model_smoke/run_sunnywu_physical_smoke.py` |
| Smoke CSV | `output/sunnywu_physical_model_smoke/smoke_submission.csv` |
| Smoke report | `output/sunnywu_physical_model_smoke/smoke_report.json` |
| Wall runtime | `100.4s` |
| Script runtime | `87.10s` |
| Completed under 20 minutes | yes |
| Rows generated | `9,850` |
| Output columns | `id,tvt` |
| Null `tvt` | `0` |
| Duplicate IDs | `0` |
| Training/model-load detected | false |
| Local test wells | `3` |
| Train-overlap wells | `3` |
| Hidden-only wells | `0` |

Selected wells:

| Well | Local status | Prediction path | Rows | Note |
|---|---|---|---:|---|
| `000d7d20` | train-overlap / visible | physical-contact formula | `3,836` | uses train-overlap physical path |
| `00bbac68` | train-overlap / visible | forced PF diagnostic | `6,014` | PF path forced because no hidden-only local test well existed |

Prediction stats:

| Scope | Min | Mean | Max | Std |
|---|---:|---:|---:|---:|
| overall | `11734.8286` | `12034.3863` | `12241.3175` | `233.8184` |
| `000d7d20` physical | `11734.8286` | `11741.9231` | `11750.0286` | `5.0917` |
| `00bbac68` forced PF | `12198.7817` | `12220.9325` | `12241.3175` | `12.6395` |

Interpretation:

- The script passed an executable smoke: it ran from source, generated a subset CSV, passed basic format checks, and did not hit any training or model-load path.
- It did not validate true hidden-only leaderboard behavior. The local test set contains no hidden-only wells; every local test well also exists in train.
- The forced PF path proves the PF/beam code can execute locally, but it is not score evidence for hidden test wells.
- This is not submission-ready and should not be full-run or submitted without a separate hidden-only validation step.
- It is useful as a method donor: PF in `TVT + Z`, GR interpolation, multi-seed likelihood weighting, and beam diagnostics are the parts worth porting into our owned pipeline.

## Portability Into Our Pipeline

Worth porting as method logic if smoke behavior is sane:

- PF in `TVT + Z` latent coordinate rather than direct TVT grid.
- GR interpolation before PF for NaN-heavy wells.
- Multi-seed likelihood-weighted PF averaging.
- Tail pre-PS rate initialization from `dTVT + dZ` over `dMD`.
- Beam ensemble as a diagnostic, even if not final blend.

Not safe to port blindly:

- Direct train-overlap physical formula using true `TVT`.
- Reliance on post-PS `Z` without trajectory leakage ablation.
- Source-level claim of local `4.71 ft` without a visible CV/LB proof in pulled metadata.

## Candidate Comparison

| Candidate | Expected LB upside | Reproducibility | Artifact availability | Smoke feasibility | Runtime cost | Public CSV copying risk | Helps own model later |
|---|---:|---|---|---|---|---|---|
| SunnyWu physical model | Medium-high but unverified | High as source-only script | No external artifacts required | High: 1-2 wells can be limited | Low-medium | Low if generated from source | High: PF/latent-physics logic is portable |
| Hill-climbing full Kaggle source rerun | Medium-high, public score observed around 9.430 | High after smoke | Artifacts available | Already smoke-validated | High: full rerun about 2h20 on T4 x2 | Low if rerun from source | Medium: mainly artifact blend/provenance |
| Mitch drift/NCC/tree idea-only | High if real artifacts appear | Low now | Artifact-search-negative | No | Blocked | Low if not executed | High as method blueprint |
| Local v1.5 CatBoost/LGB tuning | Low-medium | High | Local features/artifacts available | Already tested | Low-medium | None | Medium, but recent stability gate failed |

## Recommendation

Choose exactly one next action: run SunnyWu 1-2 well smoke next.

Reason:

- It is not artifact-blocked.
- It is not training-dependent.
- It is source-linked and simple enough to smoke under the hard cap.
- It explores the physical/PF path family that our failed v2 candidate generation/ranking work did not implement correctly.
- It is a better next executable candidate than hill-climbing provenance rerun because hill-climbing is already smoke-validated and costs much more for the next increment of information.

Do not submit or full-run after smoke without a separate approval.

Exact next prompt:

```text
Create and run a no-training 1-2 well smoke copy of public_kaggle_code/sunnywu_physical_model/rogii-wellbore-tvt-physical-model.py.
Write it to output/sunnywu_physical_model_smoke/run_sunnywu_physical_smoke.py.
Limit TEST_WELLS to 2 wells, add stage logs, write output/sunnywu_physical_model_smoke/smoke_submission.csv and smoke_report.json, and abort if any training/model-fit path appears.
Do not submit, do not train, do not modify v1.
```
