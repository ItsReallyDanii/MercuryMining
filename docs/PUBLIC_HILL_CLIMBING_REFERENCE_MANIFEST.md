# Public Hill Climbing Reference Manifest

Last updated: 2026-05-31.

## Scope

This manifest records the downloaded Kaggle `results.zip` output as a source-linked reference artifact. It is not treated as a blind public CSV submission.

Hard rules followed:

- No Azure run.
- No model training.
- No v1 code modification.
- No v2 continuation.
- No Kaggle submission.
- No custom replacement for `hill_climbing.Climber`.

## Source And Lineage

| Field | Value |
|---|---|
| Ledger ID | `public_hill_climbing_output_reference` |
| Source notebook | `ravaghi/wellbore-geology-prediction-hill-climbing` |
| Artifact source | `ravaghi/wellbore-geology-prediction-artifacts` |
| Output source | downloaded Kaggle `results.zip` |
| Local zip path | `C:\Users\slyki\Downloads\results.zip` |
| Extracted folder | `output/public_hill_climbing_reference/` |
| Reference submission | `output/public_hill_climbing_reference/submission.csv` |
| Local format report | `output/public_hill_climbing_reference/format_check.json` |

## Extracted Contents

Confirmed extracted files:

| Path | Size bytes |
|---|---:|
| `submission.csv` | 464,029 |
| `models/lightgbm-1/models.pkl` | 123,380,484 |
| `models/lightgbm-1/oof_preds.pkl` | 15,136,197 |
| `models/lightgbm-2/models.pkl` | 81,892,699 |
| `models/lightgbm-2/oof_preds.pkl` | 15,136,197 |
| `models/lightgbm-3/models.pkl` | 130,704,201 |
| `models/lightgbm-3/oof_preds.pkl` | 15,136,197 |
| `models/catboost-1/models.pkl` | 54,289,263 |
| `models/catboost-1/oof_preds.pkl` | 15,136,197 |
| `models/catboost-2/models.pkl` | 57,716,399 |
| `models/catboost-2/oof_preds.pkl` | 15,136,197 |
| `models/catboost-3/models.pkl` | 57,477,159 |
| `models/catboost-3/oof_preds.pkl` | 15,136,197 |
| `catboost_info/*` | present |
| `__results___files/__results___27_0.png` | present |

Confirmed absent from `results.zip`:

- `data/train.csv`
- `hill_climbing.py`
- `hill_climbing` wheel/source archive

`archive.zip` was not needed to validate the reference CSV. The separate local artifact dataset `public_artifacts/ravaghi/` remains needed for a true local rerun because it contains `data/train.csv`.

## Reference Submission Format Check

Compared against:

`input/rogii-wellbore-geology-prediction/sample_submission.csv`

| Check | Result |
|---|---|
| Row count | `14,151` |
| Sample row count | `14,151` |
| Row count matches sample | pass |
| Columns exactly `id,tvt` | pass |
| Null `tvt` count | `0` |
| Duplicate `id` count | `0` |
| ID order matches sample | pass |
| Prediction min | `11589.856935499174` |
| Prediction mean | `11904.505503930752` |
| Prediction max | `12237.23077470723` |
| Prediction std | `279.51161721132746` |

First 5 rows:

```text
000d7d20_1442,11747.366570642527
000d7d20_1443,11747.370266987591
000d7d20_1444,11747.373531747628
000d7d20_1445,11747.376399269677
000d7d20_1446,11747.378903900772
```

Last 5 rows:

```text
00e12e8b_6379,11596.66943995455
00e12e8b_6380,11596.663170746488
00e12e8b_6381,11596.649294023298
00e12e8b_6382,11596.626197838646
00e12e8b_6383,11596.592270246188
```

## Hill Climbing Dependency Check

Initial import check failed:

```text
importlib.util.find_spec("hill_climbing") -> None
```

Installed the public package:

```powershell
.\.venv\Scripts\python.exe -m pip install hill-climbing==0.1.8
```

Post-install import passed:

```text
from hill_climbing import Climber
Climber OK <class 'hill_climbing.climber.Climber'>
```

## True Local Rerun Attempt

Created path-adapted local rerun copy:

`output/public_hill_climbing_reference/local_rerun/run_dwt_local.py`

Path adaptations:

- `CFG.dataset_path -> input/rogii-wellbore-geology-prediction`
- `CFG.artifacts_path -> public_artifacts/ravaghi`

Training fallback guards were inserted so missing artifacts raise instead of training.

Rerun command:

```powershell
..\..\..\.venv\Scripts\python.exe run_dwt_local.py
```

Working directory:

`output/public_hill_climbing_reference/local_rerun`

Result:

- timed out after 15 minutes
- no local rerun `submission.csv` was generated
- no comparison to the reference CSV was possible
- no Python process was left running after timeout

## Current Decision

Reference CSV status: format-valid reference output, not submitted.

Local rerun status: attempted, dependency fixed, but did not complete locally within 15 minutes.

Submission readiness: not ready as an independently reproduced local artifact. It is ready only as a format-valid Kaggle-output reference requiring explicit user approval and acceptance of the lineage limitation.

## Exact Next Action

Best low-risk next action: run the source notebook in Kaggle with the original artifact dataset and package environment, then compare the resulting `submission.csv` to:

`output/public_hill_climbing_reference/submission.csv`

If local reproduction is still required, rerun `output/public_hill_climbing_reference/local_rerun/run_dwt_local.py` with a longer timeout and monitor memory use. Do not proceed if it enters training fallback.
