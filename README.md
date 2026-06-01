Hi there Daniel. I like what you came up with there. for those three options in your suggestion.

# ROGII Kaggle Recovery Workflow

**Critical point:** this repository is now organized to preserve and reproduce the recovered inference baseline first, then provide a separate rebuild path for future model improvement.

## Scope
- Stable inference path from recovered artifacts.
- Explicit Kaggle attachment/run instructions.
- Diagnostics utilities for reproducibility checks.
- Training rebuild skeleton that exports artifacts in inference-compatible format.

## Project layout
```text
inference/
  rogii-rolling_inference_only.ipynb
  rogii-rolling_inference_only.py
  artifact_loading_notes.md
  kaggle_add_data_instructions.md
  repro_verification_2026-05-25.md

artifacts/
  required_artifacts_manifest.json
  expected_artifact_tree.md

diagnostics/
  README.md
  submission_compare.py
  per_well_rmse.py

training_rebuild/
  README.md
  rebuild_pipeline.py
```

## Exact run order
1. Attach Kaggle data:
- Official competition dataset: `rogii-wellbore-geology-prediction`
- Uploaded artifact dataset from `kaggle_artifacts_upload.zip`

2. Open:
- `inference/rogii-rolling_inference_only.ipynb`

3. If multiple artifact datasets are attached, set:
```python
import os
os.environ["ROGII_ARTIFACT_ROOT"] = "/kaggle/input/<your-artifact-dataset-slug>"
```

4. Run notebook end-to-end.

5. Validate outputs in `/kaggle/working`:
- `submission.csv` (required)
- `inference_diagnostics.json` (expected)

6. Optional local comparison against baseline:
```bash
python diagnostics/submission_compare.py \
  --baseline output/rogii_score_audit/baseline_exact/submission.csv \
  --candidate output/repro_check_run1/submission.csv \
  --output-dir output/diagnostics/submission_compare
```

7. Rebuild path (separate from baseline inference):
```bash
python training_rebuild/rebuild_pipeline.py \
  --dataset-root input/rogii-wellbore-geology-prediction \
  --inference-module inference/rogii-rolling_inference_only.py \
  --output-root training_rebuild/output \
  --artifact-output-root training_rebuild/output/artifacts \
  --n-splits 5 \
  --export-worst-well-plots \
  --export-rogii-viewer-csv
```

## Exact Kaggle attachment requirements
- Required attachment 1:
  - `rogii-wellbore-geology-prediction`
  - expected at `/kaggle/input/rogii-wellbore-geology-prediction`

- Required attachment 2:
  - artifact dataset uploaded from `kaggle_artifacts_upload.zip`
  - expected at `/kaggle/input/<artifact-dataset-slug>`

- Artifact dataset must include:
  - `feature_list.txt`
  - `blend_weights.json`
  - `model_params.json`
  - `optuna_params.json`
  - either:
    - `models/lightgbm-1/models.pkl`, `models/lightgbm-2/models.pkl`, `models/lightgbm-3/models.pkl`
    - or `models.pkl`, `models (1).pkl`, `models (2).pkl`

- Artifact dataset must not include competition train/test files.

## Recovered vs missing
### Recovered and usable now
- Inference notebook path detection and artifact loading.
- Core artifacts:
  - `feature_list.txt`
  - `blend_weights.json`
  - `model_params.json`
  - `optuna_params.json`
  - model files (`models.pkl`, `models (1).pkl`, `models (2).pkl`) or structured equivalents.

### Missing for true model-improvement lineage
- Original training/artifact-generation notebook that produced the current recovered artifacts.
- Original hyperparameter search lineage, experiment tracking context, and exact historical training decisions.

## Reproducibility boundary
- Local runs in this repo verify data/path/artifact integration and output generation.
- Public leaderboard score reproduction (for example a specific `9.617`) cannot be confirmed locally; it requires Kaggle submission in the competition environment.
- Repeated local inference runs with identical artifacts are currently not bitwise deterministic; keep this in mind when comparing CSVs row-by-row.
