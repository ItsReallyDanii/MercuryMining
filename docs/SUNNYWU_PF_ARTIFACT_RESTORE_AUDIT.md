# SunnyWu PF Artifact Restore Audit

Last updated: 2026-06-01.

Scope: discovery/inventory only. No training, no Azure, no Kaggle submission, no candidate CSV generation, no v1 inference modification, no feature changes, no clipping, no robust objective, no harm guard, no Git mutation, and no file moves/deletes.

## Sources Read

- `docs/SUNNYWU_PF_100W_HARM_DIAGNOSTIC.md`
- `docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.md`
- `docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json`
- `tools/parse_sunny_seed_reports.py`
- `tools/per_well_sunny_harm_diagnostics.py`

## Search Scope

Searched targeted local/project-adjacent locations:

- `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\`
- `C:\Users\slyki\OneDrive\Desktop\`
- `C:\Users\slyki\Downloads\`
- `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template`
- `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\rogii-clean-push`
- `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\rogii-clean-push-2`
- `C:\Users\slyki\OneDrive\Desktop\kaggle-template`
- `C:\Users\slyki\Downloads\kaggle-template`
- `C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction`
- `C:\Users\slyki\Downloads\rogii_azure_bundle_corrected`
- `C:\Users\slyki\OneDrive\Desktop\downloaded_kaggle_artifacts`

A broad recursive Desktop/Downloads search was attempted first but timed out after 5 minutes, so the final audit uses targeted searches over likely project and backup folders.

## Artifact Availability

| Candidate path | Exists | Size | Key files present | Raw competition data | PF cache | Seed 42/17/73 outputs | Safe for diagnostics | Should remain gitignored |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction` | yes | 1,325,112,684 bytes | `train/`, `test/`, `sample_submission.csv`, PPTX | yes | no | no | yes, as `--dataset-root` | yes |
| `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\outputs\sunny_pf_harm_diagnostic` | yes | 35,384 bytes | `harmed_improved_lists.json`, `per_well_diagnostics.csv`, `fold_regime_summary.csv`, `candidate_guard_matrix.csv` | no | no | no | yes, partial prior diagnostic only | yes |
| `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template` | yes | source tree | docs/scripts/source present; no raw `input`, no PF cache, no seed output dirs | no | no | no | yes for source/docs only | mixed: source trackable, outputs ignored |
| `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\rogii-clean-push` | yes | 127 bytes counted outside `.git` | `.git`, `artifacts`, `.gitignore` | no | no | no | source reference only | yes for generated artifacts |
| `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\rogii-clean-push-2` | yes | 1,629,442 bytes counted outside `.git` | source/docs/inference/pipeline/training files; no `output`/`outputs`/`input` | no | no | no | source reference only | yes for generated artifacts |
| `C:\Users\slyki\OneDrive\Desktop\kaggle-template` | yes | 958,749 bytes counted outside `.git` | older source files; no Sunny outputs | no | no | no | source reference only | yes for generated artifacts |
| `C:\Users\slyki\Downloads\kaggle-template` | yes | 837,801,109 bytes | older template checkout and local env; no Sunny outputs found | no | no | no | source reference only | yes for generated artifacts |
| `C:\Users\slyki\OneDrive\Desktop\downloaded_kaggle_artifacts` | yes | 483,275,916 bytes | v1 Kaggle artifact pack, `submission.csv`, model/config files | no | no | no | not useful for Sunny PF harm diagnostics | yes |

## Raw Competition Data

Usable raw competition data was found at:

`C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction`

Contents:

| Split | Horizontal well CSVs | Typewell CSVs | PNGs |
|---|---:|---:|---:|
| train | 773 | 773 | 773 |
| test | 3 | 3 | 0 |

`sample_submission.csv` exists at:

`C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction\sample_submission.csv`

This path is safe to use for diagnostics as `--dataset-root`, but it should remain outside Git.

## Missing Required Sunny PF Artifacts

The following required paths were not found in the searched locations:

- `output\sunny_pf_feature_cache`
- `outputs\sunny_pf_feature_100w_validate`
- `outputs\sunny_pf_feature_100w_validate_s17`
- `outputs\sunny_pf_feature_100w_validate_s73`

Equivalent folders were also not found under:

- active `kaggle-template`
- `rogii-clean-push`
- `rogii-clean-push-2`
- Desktop `kaggle-template`
- Downloads `kaggle-template`

## File-Level Search Results

| File | Found | Path(s) |
|---|---:|---|
| `train.csv` | no | not found in searched project/data/artifact locations |
| `test.csv` | no | not found in searched project/data/artifact locations |
| `sample_submission.csv` | yes | `C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction\sample_submission.csv` |
| `sunny_pf_results.json` | no | not found |
| `sunny_pf_per_well_rmse.csv` | no | not found |
| `sunny_pf_oof_predictions.csv` | no | not found |
| `sunny_pf_feature_audit.csv` | no | not found |
| `sunny_pf_feature_importances.csv` | no | not found |
| `per_well_diagnostics.csv` | yes | `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\outputs\sunny_pf_harm_diagnostic\per_well_diagnostics.csv` |
| `harmed_improved_lists.json` | yes | `C:\Users\slyki\OneDrive\Desktop\ROGIIandRolling\kaggle-template\outputs\sunny_pf_harm_diagnostic\harmed_improved_lists.json` |

Note: this competition data appears in per-well CSV folder format, not monolithic `train.csv` / `test.csv`.

## Git / Backup Branch Check

Observed branches in the active repo include:

- `main`
- `backup/bad-clean-snapshot`
- `backup/before-clean-snapshot`
- remotes `origin/main`, `origin/feature/uv-environment`

These branches are useful only for source references. Large generated outputs and raw data are gitignored and were not recovered from Git.

`rogii-clean-push-2\.gitignore` explicitly ignores:

- `output/`
- `outputs/`
- `input/`
- `*.csv`
- `*.zip`
- `*.pkl`
- `*.npy`
- `*.parquet`
- model artifact extensions

This is consistent with the current state: source/docs survived the cleanup, while generated local outputs/cache/raw input are absent from the active working folder. This audit cannot prove deletion cause, but the evidence is consistent with cleanup leaving source/docs only and excluding local generated artifacts.

## Can A Complete Harm Diagnostic Run Without Retraining?

No, not from the active working folder alone.

What is available:

- Structured seed robustness JSON.
- Prior partial harm diagnostic outputs.
- Raw competition data in Downloads.

What is missing:

- Per-seed Sunny output directories with `sunny_pf_per_well_rmse.csv`, `sunny_pf_oof_predictions.csv`, fold metrics, feature audit, and feature importances.
- PF feature cache with `sunny_pf_path_std`, `sunny_pf_loglik_best`, `sunny_pf_minus_beam_abs`, slope/curvature, and related confidence/disagreement columns.

Raw data restoration alone is not enough for the full harm diagnostic. Raw data plus restored PF cache plus restored seed output directories would be enough. Without those, a complete diagnostic requires rerunning the local artifact-producing Sunny PF validation stage later.

## Non-Executed Diagnostic Commands

Partial raw-data-enriched diagnostic command using the found raw dataset path:

```powershell
.\.venv\Scripts\python.exe tools\per_well_sunny_harm_diagnostics.py --robustness-json docs\SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json --output-dir outputs\sunny_pf_harm_diagnostic --dataset-root C:\Users\slyki\Downloads\rogii-wellbore-geology-prediction --pf-cache-dir output\sunny_pf_feature_cache --report-path docs\SUNNYWU_PF_100W_HARM_DIAGNOSTIC.md
```

This would add raw-data diagnostics if the script is rerun, but it still would not recover PF cache metrics or per-seed OOF/per-well outputs.

To fully unblock the requested harm diagnostic later, rerun only the local artifact-producing Sunny PF validation stage for seeds 42/17/73, using the found raw data path as `--dataset-root`. Do not run Azure or Kaggle. Do not generate submissions.

## Decision

The artifact restore search found usable raw competition data but did not find the missing Sunny PF cache or per-seed output directories.

Final recommendation: **rerun only artifact-producing diagnostics** later. The rerun should regenerate the local 100w Sunny PF seed outputs/cache needed for harm analysis, then rerun the harm diagnostic scripts. Azure and Kaggle remain blocked.
