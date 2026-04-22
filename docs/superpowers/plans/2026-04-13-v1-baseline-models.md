# V1 Baseline Models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and evaluate three V1 baseline models on the NHANES strong dataset using 3-character ICD targets: a TF-IDF linear baseline, an embedding-based classifier, and a lightweight transformer baseline.

**Architecture:** Build a shared preprocessing module that converts strong NHANES rows into a consistent text input and 3-character ICD labels, then plug that dataset into three separate trainers. Save each model’s metrics and predictions in a common artifacts layout so the baselines are directly comparable.

**Tech Stack:** Python, pandas, pyarrow, scikit-learn, sentence-transformers, transformers, torch, pytest

---

### Task 1: Add baseline training dependencies and dataset inspection helpers

**Files:**
- Modify: `requirements.txt`
- Create: `src/baselines/__init__.py`
- Create: `src/baselines/data.py`
- Test: `tests/test_baseline_data.py`

- [ ] **Step 1: Write the failing tests**

```python
import pandas as pd

from src.baselines.data import icd_to_category, format_model_input


def test_icd_to_category_truncates_to_three_character_category():
    assert icd_to_category("E11.9") == "E11"
    assert icd_to_category("I10") == "I10"


def test_format_model_input_includes_medication_complaint_and_duration():
    row = pd.Series(
        {
            "medication_text": "metformin",
            "chief_complaint_text": "type 2 diabetes mellitus",
            "duration_days": 30,
        }
    )
    text = format_model_input(row)
    assert "medication: metformin" in text
    assert "complaint: type 2 diabetes mellitus" in text
    assert "duration_days: 30" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_baseline_data.py -q`
Expected: FAIL with missing module/functions

- [ ] **Step 3: Write minimal implementation**

Add baseline dependencies to `requirements.txt`. Create `src/baselines/data.py` with:
- `icd_to_category(code: str) -> str`
- `format_model_input(row: pd.Series) -> str`
- `load_v1_splits(base_dir: Path)` for `strong_train/valid/test.parquet`
- `prepare_v1_split(frame: pd.DataFrame)` returning text inputs and 3-character labels

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_baseline_data.py -q`
Expected: PASS

### Task 2: Implement the TF-IDF + linear baseline

**Files:**
- Create: `src/baselines/train_tfidf.py`
- Test: `tests/test_train_tfidf.py`

- [ ] **Step 1: Write the failing test**

```python
import pandas as pd

from src.baselines.train_tfidf import train_tfidf_baseline


def test_train_tfidf_baseline_returns_metrics_and_model(tmp_path):
    train = pd.DataFrame(
        {
            "text": ["medication: metformin | complaint: diabetes | duration_days: 30"],
            "label": ["E11"],
        }
    )
    valid = train.copy()
    result = train_tfidf_baseline(train, valid, output_dir=tmp_path)
    assert "metrics" in result
    assert "model_path" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_train_tfidf.py -q`
Expected: FAIL with missing module/function

- [ ] **Step 3: Write minimal implementation**

Train a `TfidfVectorizer` + `LogisticRegression` pipeline, evaluate on validation, and save:
- fitted model
- metrics JSON
- validation predictions CSV

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_train_tfidf.py -q`
Expected: PASS

### Task 3: Implement the sentence-embedding baseline

**Files:**
- Create: `src/baselines/train_embeddings.py`
- Test: `tests/test_train_embeddings.py`

- [ ] **Step 1: Write the failing test**

Write a test that injects a fake embedder and verifies:
- texts are embedded
- a classifier is trained
- metrics are returned and saved

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_train_embeddings.py -q`
Expected: FAIL with missing module/function

- [ ] **Step 3: Write minimal implementation**

Use a sentence-transformer encoder to build dense embeddings, then train a lightweight classifier on top. Save model metadata, metrics, and predictions.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_train_embeddings.py -q`
Expected: PASS

### Task 4: Implement the lightweight transformer baseline

**Files:**
- Create: `src/baselines/train_transformer.py`
- Test: `tests/test_train_transformer.py`

- [ ] **Step 1: Write the failing test**

Write a test that verifies:
- label encoding is consistent
- tokenizer/model objects can be injected for offline tests
- training entrypoint returns metrics and artifact paths

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_train_transformer.py -q`
Expected: FAIL with missing module/function

- [ ] **Step 3: Write minimal implementation**

Implement a lightweight transformer text classifier using Hugging Face `Trainer` or a minimal PyTorch loop, with saved metrics and predictions.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_train_transformer.py -q`
Expected: PASS

### Task 5: Add shared evaluation and reporting

**Files:**
- Create: `src/baselines/evaluate.py`
- Test: `tests/test_baseline_evaluate.py`

- [ ] **Step 1: Write the failing test**

Add a test for:
- accuracy
- macro F1
- top-k accuracy when probabilities are available

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_baseline_evaluate.py -q`
Expected: FAIL with missing module/function

- [ ] **Step 3: Write minimal implementation**

Implement shared metrics computation and JSON serialization.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_baseline_evaluate.py -q`
Expected: PASS

### Task 6: Add a single training entrypoint for all three baselines

**Files:**
- Create: `src/baselines/run_all.py`
- Modify: `main.py`
- Test: `tests/test_run_all_baselines.py`

- [ ] **Step 1: Write the failing test**

Add a test that verifies:
- a `train-v1-baselines` CLI command exists
- it loads the strong V1 splits
- it dispatches all three trainers

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_run_all_baselines.py -q`
Expected: FAIL with missing command/module

- [ ] **Step 3: Write minimal implementation**

Implement a shared runner that trains:
- TF-IDF linear baseline
- embedding baseline
- transformer baseline

Save outputs under:
- `artifacts/v1_baselines/tfidf/`
- `artifacts/v1_baselines/embeddings/`
- `artifacts/v1_baselines/transformer/`
- `artifacts/v1_baselines/summary.json`

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_run_all_baselines.py -q`
Expected: PASS

### Task 7: Install dependencies and train the three baselines

**Files:**
- Modify: `requirements.txt`
- Output: `artifacts/v1_baselines/`

- [ ] **Step 1: Install the required libraries**

Run: `.venv/bin/pip install -r requirements.txt`
Expected: PASS

- [ ] **Step 2: Run the full training command**

Run: `.venv/bin/python main.py train-v1-baselines`
Expected: PASS and artifacts written under `artifacts/v1_baselines/`

- [ ] **Step 3: Verify outputs**

Run:
```bash
find artifacts/v1_baselines -maxdepth 3 -type f | sort
```
Expected: metrics, predictions, and summary files for all three baselines

- [ ] **Step 4: Run the full test suite**

Run: `.venv/bin/python -m pytest tests -q`
Expected: PASS

