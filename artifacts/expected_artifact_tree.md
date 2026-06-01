# Expected Artifact Tree

## Preferred export layout
```text
<artifact_root>/
  blend_weights.json
  feature_list.txt
  model_params.json
  optuna_params.json
  models/
    lightgbm-1/
      models.pkl
    lightgbm-2/
      models.pkl
    lightgbm-3/
      models.pkl
```

## Accepted fallback layout
```text
<artifact_root>/
  blend_weights.json
  feature_list.txt
  model_params.json
  optuna_params.json
  models.pkl
  models (1).pkl
  models (2).pkl
```

## Validation checklist before upload
- `feature_list.txt` is non-empty.
- `blend_weights.json` keys match model groups (`lightgbm-1/2/3`).
- `model_params.json` contains expected model groups and training parameters.
- `optuna_params.json` is present.
- Exactly one accepted model file layout is present.
