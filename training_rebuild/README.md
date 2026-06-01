# Training Rebuild Skeleton

## Goal
Rebuild artifact generation from official Kaggle data while keeping export compatibility with the recovered inference notebook.

## What this provides
- Masked-tail CV grouped by well.
- Per-well RMSE diagnostics and worst-well ranking.
- Blend-weight estimation from CV.
- Postprocess and smoothing grid sweep on OOF predictions.
- Artifact regeneration in inference-compatible layout.
- Optional worst-well plots and optional `rogii_viewer_export.csv`.

## Run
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

## Output structure
```text
training_rebuild/output/
  fold_rmse.csv
  per_well_rmse.csv
  overall_rmse.csv
  oof_predictions.csv
  run_metrics.json
  worst_well_plots/*.png               (optional)
  rogii_viewer_export.csv              (optional)

training_rebuild/output/artifacts/
  feature_list.txt
  blend_weights.json
  model_params.json
  optuna_params.json
  models/
    lightgbm-1/models.pkl
    lightgbm-2/models.pkl
    lightgbm-3/models.pkl
```

## Notes
- This is a rebuild skeleton, not a claim of leaderboard improvement.
- The missing original training notebook means hyperparameter lineage and exact historical sweep logic are not recoverable.
- Use diagnostics-first iteration:
  1. per-well RMSE
  2. worst-well traces
  3. postprocess/smoothing sweep
  4. regenerate artifacts
  5. validate with inference workflow
