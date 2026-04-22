# Final Dataset Contract

## Final Scope

The final dataset basis for this repository is the staged V2 build using:
- `nhanes` as strong supervision
- `uci` as weak supervision
- `faers` as additional weak supervision
- `--local-weak-only` for deterministic weak-label mapping

## Final Artifact Set

Located under `data/processed/`:

- `v2_unified_dataset.parquet`
- `v2_strong_train.parquet`
- `v2_strong_valid.parquet`
- `v2_strong_test.parquet`
- `v2_weak_train.parquet`
- `v2_weak_valid.parquet`
- `v2_weak_test.parquet`

## Required Columns

- `sample_id`
- `source`
- `source_record_id`
- `medication_text`
- `chief_complaint_text`
- `duration_days`
- `icd_10_code`
- `icd_10_description`
- `label_quality`
- `supervision_type`
- `mapping_method`
- `mapping_confidence`
- `split`

## Final Dataset Summary

- unified rows: `9716`
- strong rows: `1783`
- weak rows: `7933`

Strong splits:
- train: `1159`
- valid: `389`
- test: `235`

Weak splits:
- train: `5542`
- valid: `1187`
- test: `1204`

Source breakdown:
- `faers`: `5048`
- `uci`: `2885`
- `nhanes`: `1783`

Weak-source reject summary:
- `uci_rejects`: `53461`
- `faers_rejects`: `60000`

Leakage checks:
- train/valid overlap: `0`
- train/test overlap: `0`
- valid/test overlap: `0`

## Build Command

```bash
.venv/bin/python main.py build-v2 --sources nhanes,uci,faers --local-weak-only
```

## Intended Use

- `v2_unified_dataset.parquet` is the audit/reference view
- `v2_strong_*` files support strong-only analysis or ablations
- `v2_weak_*` files support staged V2 reranker training
- this dataset is designed for the two-stage ICD system, not for direct clinical deployment
