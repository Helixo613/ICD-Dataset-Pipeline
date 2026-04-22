# Final Model Contract

## Final Model Scope

The final trained model deliverable is the V2 reranker trained on the prepared V2 reranker dataset derived from the staged `NHANES + UCI + FAERS` final dataset contract.

## Final Artifact Set

Located under:

`artifacts/v2_reranker/`
- `train.parquet`
- `valid.parquet`
- `test.parquet`

`artifacts/v2_reranker_model/`
- `model.joblib`
- `metrics.json`
- `valid_predictions.parquet`

## Model Type

- binary reranker
- `TF-IDF + LogisticRegression`
- scoring input:
  - query text
  - candidate ICD code
  - candidate ICD description

## Training Data Summary

Reranker dataset sizes:
- train rows: `29229`
- valid rows: `8373`
- test rows: `6580`

Validation set:
- unique queries: `1566`
- positive rows: `1576`

## Final Metrics

- top-1 accuracy: `0.8072`
- top-3 accuracy: `0.9783`
- MRR: `0.8908`

## Training Command

```bash
.venv/bin/python main.py prepare-v2-reranker
.venv/bin/python main.py train-v2-reranker
```

## Known Limitations

- model is trained on staged open-data supervision, not credentialed clinical data
- weak labels come from curated local aliases, not clinician-coded diagnoses
- candidate quality constrains reranker quality
- this is suitable for a hackathon/demo system, not clinical production use
