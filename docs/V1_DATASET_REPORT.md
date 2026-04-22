# V1 Dataset Report

## What V1 Is
- Source: NHANES only
- Supervision: strong
- Labels used for baseline training: 3-character ICD category
- Best baseline: TF-IDF + Logistic Regression

## What V1 Is Not
- Not a composite dataset
- Not a full-code ICD predictor
- Not the final hackathon system

## Current Artifacts
- `data/sample_processed/strong_train.parquet`
- `data/sample_processed/strong_valid.parquet`
- `data/sample_processed/strong_test.parquet`
- `artifacts/v1_baselines/summary.json`
- `artifacts/v1_baselines/tfidf/model.joblib`
