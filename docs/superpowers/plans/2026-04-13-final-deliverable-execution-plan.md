# Final Deliverable Execution Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a final repo deliverable with a stable dataset artifact contract, stable trained model artifact contract, and a demo-ready OCR-fields-to-ICD inference path.

**Architecture:** Keep the current two-stage V2 system. Freeze the current staged V2 dataset as the final dataset contract, retrain and package the final model artifacts against that contract, then wrap the existing `predict-v2` path in a thin OCR-fields inference interface with sample inputs and validation docs.

**Tech Stack:** Python, pandas, pyarrow, scikit-learn, sentence-transformers/transformers artifacts already in repo, parquet, CLI tooling in `main.py`

---

## File Map

- Modify: `src/pipeline.py`
- Modify: `src/split.py`
- Modify: `src/quality_checks.py`
- Modify: `src/v2/train_reranker.py`
- Modify: `src/v2/infer.py`
- Create: `src/v2/contracts.py`
- Create: `src/v2/demo.py`
- Modify: `main.py`
- Modify: `README.md`
- Create: `docs/FINAL_DATASET_CONTRACT.md`
- Create: `docs/FINAL_MODEL_CONTRACT.md`
- Create: `docs/FINAL_DEMO_FLOW.md`
- Create: `tests/test_v2_contracts.py`
- Create: `tests/test_v2_demo.py`
- Modify: `tests/test_main.py`

## Ordered Tasks

### Task 1: Freeze the final dataset contract

**Goal:** Turn the current staged V2 build into an explicit, reproducible final contract instead of an implicit byproduct.

- [ ] Define the final dataset artifact set in `src/v2/contracts.py`.
  - Final files:
    - `data/processed/v2_unified_dataset.parquet`
    - `data/processed/v2_strong_train.parquet`
    - `data/processed/v2_strong_valid.parquet`
    - `data/processed/v2_strong_test.parquet`
    - `data/processed/v2_weak_train.parquet`
    - `data/processed/v2_weak_valid.parquet`
    - `data/processed/v2_weak_test.parquet`
    - `docs/V2_DATASET_REPORT.md`
  - Required columns:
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
- [ ] Add a dataset contract validator test in `tests/test_v2_contracts.py`.
- [ ] Make `build-v2` fail loudly if required files or columns are missing.
- [ ] Ensure `audit-v2` reads from the same contract and reports source counts, strong/weak counts, split counts, top ICDs, top medications, and leakage checks.

### Task 2: Freeze the final model contract

**Goal:** Standardize which trained artifacts count as the final model deliverable.

- [ ] Define the final model artifact set in `src/v2/contracts.py`.
  - Final files:
    - `artifacts/v2_reranker_model/model.joblib`
    - `artifacts/v2_reranker_model/metrics.json`
    - `artifacts/v2_reranker_model/valid_predictions.parquet`
    - `artifacts/v2_reranker/train.parquet`
    - `artifacts/v2_reranker/valid.parquet`
    - `artifacts/v2_reranker/test.parquet`
    - dataset-derived candidate lookup artifacts if generated separately
- [ ] Update `src/v2/train_reranker.py` so training always writes the same contract files and includes:
  - dataset version/source summary
  - top-1
  - top-3
  - MRR
  - training row counts
- [ ] Add a model contract validator test.

### Task 3: Finalize the OCR-fields inference interface

**Goal:** Make the final inference path use the exact input shape expected from the OCR pipeline.

- [ ] Create `src/v2/demo.py` with one stable entrypoint:
  - input:
    - `medication_text`
    - `chief_complaint_text`
    - `duration_days`
    - optional `raw_text`
  - output:
    - `top_prediction`
    - `top_k_predictions`
    - `candidate_count`
    - `model_version`
- [ ] Keep `src/v2/infer.py` as the lower-level predictor and route the demo wrapper through it.
- [ ] Add CLI support in `main.py` for a demo-safe command, for example:
  - `predict-from-ocr-json --input path/to/sample.json`
- [ ] Add tests that cover:
  - valid OCR-field payload
  - missing optional fields
  - empty-candidate fallback
  - top-k output shape

### Task 4: Rebuild and validate the final dataset

**Goal:** Materialize the final dataset artifacts from the current staged source configuration and verify they match the contract.

- [ ] Run `build-v2` with the chosen final source configuration.
  - Current minimal final scope:
    - `nhanes,uci`
    - `--local-weak-only`
- [ ] Run `audit-v2`.
- [ ] Confirm:
  - contract files exist
  - required columns exist
  - strong/weak splits are non-empty where expected
  - no split leakage
- [ ] Save the final dataset report to `docs/FINAL_DATASET_CONTRACT.md` by summarizing:
  - source mix
  - row counts
  - split counts
  - label-space summary
  - intended use

### Task 5: Rebuild and validate the final trained model

**Goal:** Retrain the final V2 reranker against the frozen dataset contract and validate artifact integrity.

- [ ] Run `prepare-v2-reranker`.
- [ ] Run `train-v2-reranker`.
- [ ] Validate:
  - artifact files exist
  - metrics load correctly
  - validation predictions load correctly
  - top-1/top-3/MRR are present
- [ ] Save the final model report to `docs/FINAL_MODEL_CONTRACT.md` with:
  - training data used
  - model type
  - artifact locations
  - metrics
  - known limitations

### Task 6: Validate the final demo path end to end

**Goal:** Prove the final user-facing flow works with OCR-style inputs.

- [ ] Create 3 sample OCR JSON payloads under a small demo fixture directory.
  - diabetes / metformin
  - hypertension / amlodipine
  - reflux / omeprazole
- [ ] Run the demo CLI on each sample.
- [ ] Verify:
  - output JSON shape matches the contract
  - top prediction contains an ICD code and description
  - top-k list is sorted by score
- [ ] Save the demo flow doc to `docs/FINAL_DEMO_FLOW.md` with:
  - expected input schema
  - exact command
  - sample output

### Task 7: Final repository handoff

**Goal:** Leave the repo in a state where the deliverables are obvious and reproducible.

- [ ] Update `README.md` with only the final commands a reviewer needs:
  - `build-v2`
  - `audit-v2`
  - `prepare-v2-reranker`
  - `train-v2-reranker`
  - `predict-from-ocr-json`
- [ ] Run the focused test set for the new contracts/demo path.
- [ ] Run the full test suite.
- [ ] Run `python -m compileall src main.py`.

## Verification Gates

### Gate A: Dataset gate
- Final dataset files exist
- Contract validator passes
- Audit report generated
- Leakage checks pass

### Gate B: Model gate
- Final model files exist
- Metrics file contains top-1, top-3, MRR
- Predictions artifact loads

### Gate C: Demo gate
- OCR JSON input command works
- Returns ranked ICD outputs
- At least 3 sample payloads succeed

### Gate D: Repo gate
- Relevant tests pass
- Full tests pass
- Compile check passes

## Final Deliverables

1. **Final dataset artifact contract**
   - frozen parquet files
   - explicit required-column contract
   - `docs/FINAL_DATASET_CONTRACT.md`

2. **Final trained model artifact contract**
   - reranker model artifact set
   - metrics and predictions artifacts
   - `docs/FINAL_MODEL_CONTRACT.md`

3. **Final demo-ready OCR-fields-to-ICD inference path**
   - stable CLI entrypoint
   - sample OCR JSON fixtures
   - `docs/FINAL_DEMO_FLOW.md`

## Scope Notes

- This plan does **not** add FAERS to the final deliverable scope. That is optional future work, not required for a demo-ready final output in one session.
- This plan does **not** retrain V1 models. V1 remains baseline/reference only.
- This plan treats the current `NHANES + UCI` staged V2 build as the final dataset basis because it is already implemented and validated enough to finish inline.
