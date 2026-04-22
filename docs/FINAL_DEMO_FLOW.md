# Final Demo Flow

## Goal

Take OCR-extracted prescription fields and return ranked ICD predictions.

## Input Schema

JSON input should contain:

- `medication_text`
- `chief_complaint_text`
- `duration_days`
- optional `raw_text`

## Demo Command

```bash
.venv/bin/python main.py predict-from-ocr-json --input demo/ocr_samples/diabetes.json --top-k 3
```

## Sample Inputs

- `demo/ocr_samples/diabetes.json`
- `demo/ocr_samples/hypertension.json`
- `demo/ocr_samples/reflux.json`

## Output Contract

The command returns a JSON-like object with:
- `top_prediction`
- `top_k_predictions`
- `candidate_count`
- `model_version`
- `raw_text`

## Example Behaviors

### Diabetes sample
- top prediction: `E119`
- description: `Type 2 diabetes mellitus without complications`

### Hypertension sample
- top prediction: `I10`
- description: `Essential (primary) hypertension`

### Reflux/dyspepsia sample
- top prediction: `K30`
- description: `Functional dyspepsia`

## End-to-End Flow

1. Prescription image is processed by OCR
2. OCR output is converted to:
   - medication
   - complaint
   - duration
3. `predict-from-ocr-json` loads the payload
4. candidate generator produces ICD shortlist
5. V2 reranker scores candidates
6. ranked ICD predictions are returned
