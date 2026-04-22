# V1 to V2 Dataset Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Freeze the working V1 baseline, then build the V2 composite dataset in a controlled, auditable sequence so the two-stage ICD system has a stable data foundation.

**Architecture:** Execute data work before new model work. Keep the plan phase-gated: no V2 modeling until source readiness, weak-label mapping quality, artifact contracts, and dataset audits all pass. Treat NHANES as the anchor dataset, then layer Drugs.com and FAERS as weak sources behind explicit validation gates.

**Tech Stack:** Python, pandas, pyarrow, scikit-learn, sentence-transformers, transformers, torch, requests, pytest

---

## Execution Philosophy

This is the order I would actually use:

1. **Freeze what already works**
2. **Audit raw inputs**
3. **Build strong data cleanly**
4. **Add weak data one source at a time**
5. **Validate each layer before merging**
6. **Publish the V2 dataset contract**
7. **Only then move to V2 model training**

The main rule is simple: if a dataset layer is not auditable, it does not enter training.

---

## File Map

**Existing files to modify**
- `src/config.py`
- `src/download.py`
- `src/icd_lookup.py`
- `src/normalize.py`
- `src/process_nhanes.py`
- `src/process_uci.py`
- `src/process_faers.py`
- `src/merge.py`
- `src/split.py`
- `src/quality_checks.py`
- `src/pipeline.py`
- `main.py`
- `README.md`

**Files to create**
- `src/v1/infer.py`
- `src/v2/schema.py`
- `src/v2/build_report.py`
- `src/v2/candidates.py`
- `tests/test_v1_infer.py`
- `tests/test_v2_schema.py`
- `tests/test_v2_build_report.py`
- `tests/test_v2_candidates.py`
- `docs/V1_DATASET_REPORT.md`
- `docs/V2_DATASET_REPORT.md`

---

### Phase 0: Think

**Objective:** Lock constraints before touching more code.

**Files:**
- Create: `docs/V1_DATASET_REPORT.md`

- [ ] **Step 1: Record the current truth**

Write `docs/V1_DATASET_REPORT.md` with:

```markdown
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
```

- [ ] **Step 2: Record the current artifact contract**

Add:

```markdown
## Current Artifacts
- data/sample_processed/strong_train.parquet
- data/sample_processed/strong_valid.parquet
- data/sample_processed/strong_test.parquet
- artifacts/v1_baselines/summary.json
- artifacts/v1_baselines/tfidf/model.joblib
```

- [ ] **Step 3: Verify the current truth**

Run:

```bash
.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('data/sample_processed/strong_train.parquet').shape)"
.venv/bin/python -c "import json; print(json.load(open('artifacts/v1_baselines/summary.json'))['tfidf']['metrics'])"
```

Expected: both commands succeed and match the report.

---

### Phase 1: Plan

**Objective:** Freeze interfaces before expanding the data pipeline.

**Files:**
- Create: `src/v2/schema.py`
- Test: `tests/test_v2_schema.py`

- [ ] **Step 1: Write the failing test**

```python
from src.v2.schema import V2_REQUIRED_COLUMNS


def test_v2_required_columns_define_the_dataset_contract():
    assert "medication_text" in V2_REQUIRED_COLUMNS
    assert "icd_10_code" in V2_REQUIRED_COLUMNS
    assert "supervision_type" in V2_REQUIRED_COLUMNS
    assert "mapping_confidence" in V2_REQUIRED_COLUMNS
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_v2_schema.py -q`
Expected: FAIL with missing module or missing symbol.

- [ ] **Step 3: Write minimal implementation**

Create `src/v2/schema.py`:

```python
V2_REQUIRED_COLUMNS = [
    "sample_id",
    "source",
    "source_record_id",
    "medication_text",
    "raw_medication_text",
    "chief_complaint_text",
    "raw_condition_text",
    "duration_days",
    "icd_10_code",
    "icd_10_description",
    "label_quality",
    "supervision_type",
    "mapping_method",
    "mapping_confidence",
    "split",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_v2_schema.py -q`
Expected: PASS.

---

### Phase 2: Execute

**Objective:** Stabilize the current V1 path and raw-source visibility before building V2.

**Files:**
- Create: `src/v1/infer.py`
- Modify: `src/quality_checks.py`
- Modify: `src/pipeline.py`
- Modify: `main.py`
- Test: `tests/test_v1_infer.py`
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing V1 inference test**

```python
from pathlib import Path

import pandas as pd

from src.v1.infer import predict_with_tfidf_model


def test_predict_with_tfidf_model_returns_one_prediction():
    frame = pd.DataFrame(
        [{"medication_text": "metformin", "chief_complaint_text": "type 2 diabetes mellitus", "duration_days": 30}]
    )
    result = predict_with_tfidf_model(Path("artifacts/v1_baselines/tfidf/model.joblib"), frame)
    assert list(result.columns) == ["pred_label"]
    assert len(result) == 1
```

- [ ] **Step 2: Write the failing source-readiness test**

```python
from src.quality_checks import summarize_source_readiness


def test_summarize_source_readiness_returns_all_sources(tmp_path):
    summary = summarize_source_readiness(tmp_path)
    assert set(summary) >= {"nhanes", "uci", "faers", "icd10"}
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_v1_infer.py tests/test_pipeline.py -q
```

Expected: FAIL.

- [ ] **Step 4: Implement minimal code**

Create `src/v1/infer.py`:

```python
from pathlib import Path

import joblib
import pandas as pd

from src.baselines.data import format_model_input


def predict_with_tfidf_model(model_path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(model_path)
    texts = frame.apply(format_model_input, axis=1)
    labels = model.predict(texts)
    return pd.DataFrame({"pred_label": labels})
```

Add `summarize_source_readiness(raw_dir)` to `src/quality_checks.py` and CLI commands in `main.py`:
- `check-sources`
- `predict-v1`

- [ ] **Step 5: Run tests and live commands**

Run:

```bash
.venv/bin/python -m pytest tests/test_v1_infer.py tests/test_pipeline.py -q
.venv/bin/python main.py check-sources
```

Expected: PASS and readable source summary.

---

### Phase 3: Test

**Objective:** Make the strong V2 layer deterministic before adding weak sources.

**Files:**
- Modify: `src/process_nhanes.py`
- Modify: `src/merge.py`
- Modify: `src/split.py`
- Modify: `tests/test_process_nhanes.py`
- Modify: `tests/test_merge.py`
- Modify: `tests/test_split.py`

- [ ] **Step 1: Write failing tests for strong-only V2 artifacts**

Add tests asserting:
- NHANES rows preserve `duration_days`
- strong rows have `supervision_type == "strong"`
- dedup does not remove rows that differ only by `duration_days`
- split writes `v2_strong_train.parquet`, `v2_strong_valid.parquet`, `v2_strong_test.parquet`

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_process_nhanes.py tests/test_merge.py tests/test_split.py -q
```

Expected: FAIL where the strong-only V2 artifact contract is missing.

- [ ] **Step 3: Implement the minimal strong-layer V2 build**

Update the strong path so the build can emit:
- `data/processed/v2_unified_dataset.parquet`
- `data/processed/v2_strong_train.parquet`
- `data/processed/v2_strong_valid.parquet`
- `data/processed/v2_strong_test.parquet`

without any weak rows yet.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
.venv/bin/python -m pytest tests/test_process_nhanes.py tests/test_merge.py tests/test_split.py -q
```

Expected: PASS.

- [ ] **Step 5: Run the strong-only V2 build**

Run:

```bash
.venv/bin/python main.py build-v2 --strong-only
```

Expected: strong-only V2 artifacts are generated successfully.

---

### Phase 4: Debug

**Objective:** Add weak sources one at a time and keep rejects explicit.

**Files:**
- Modify: `src/normalize.py`
- Modify: `src/process_uci.py`
- Modify: `src/process_faers.py`
- Modify: `tests/test_process_uci.py`
- Modify: `tests/test_process_faers.py`

- [ ] **Step 1: Write failing weak-source tests**

Add tests asserting:
- ambiguous UCI condition mappings become rejects
- low-confidence FAERS indication mappings become rejects
- accepted rows keep `supervision_type == "weak"`
- accepted rows keep `mapping_confidence`

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_process_uci.py tests/test_process_faers.py -q
```

Expected: FAIL where reject handling or confidence handling is incomplete.

- [ ] **Step 3: Implement thresholded mapping**

Use a hard acceptance threshold:

```python
HIGH_CONFIDENCE = 0.90
```

Accepted rows:
- `supervision_type = "weak"`
- `mapping_confidence >= 0.90`

Rejected rows:
- explicit `reject_reason`
- preserved source ids and raw text

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
.venv/bin/python -m pytest tests/test_process_uci.py tests/test_process_faers.py -q
```

Expected: PASS.

- [ ] **Step 5: Run staged live builds**

Run:

```bash
.venv/bin/python main.py build-v2 --sources nhanes,uci
.venv/bin/python main.py build-v2 --sources nhanes,faers
```

Expected: both staged builds succeed and write accepted/reject artifacts.

---

### Phase 5: Test Again

**Objective:** Merge all sources only after staged builds pass.

**Files:**
- Modify: `src/pipeline.py`
- Modify: `src/merge.py`
- Modify: `src/split.py`
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing tests for full V2 artifact emission**

Add tests asserting the full build writes:
- `v2_unified_dataset.parquet`
- `v2_strong_train.parquet`
- `v2_strong_valid.parquet`
- `v2_strong_test.parquet`
- `v2_weak_train.parquet`
- `v2_weak_valid.parquet`
- `v2_weak_test.parquet`

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_pipeline.py tests/test_merge.py tests/test_split.py -q
```

Expected: FAIL until the full V2 contract is wired.

- [ ] **Step 3: Implement the full build path**

Update `src/pipeline.py` so:
- `build-v2 --strong-only` builds only NHANES-derived artifacts
- `build-v2 --sources ...` builds selected staged source combinations
- plain `build-v2` builds the full composite V2 dataset

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
.venv/bin/python -m pytest tests/test_pipeline.py tests/test_merge.py tests/test_split.py -q
```

Expected: PASS.

- [ ] **Step 5: Run the full composite build**

Run:

```bash
.venv/bin/python main.py build-v2
```

Expected: full V2 artifacts are produced.

---

### Phase 6: Validate

**Objective:** Prove the V2 dataset is usable and safe for downstream training.

**Files:**
- Create: `src/v2/build_report.py`
- Create: `tests/test_v2_build_report.py`
- Modify: `src/quality_checks.py`
- Create: `docs/V2_DATASET_REPORT.md`

- [ ] **Step 1: Write the failing report test**

```python
from src.v2.build_report import build_v2_report


def test_build_v2_report_contains_core_sections(tmp_path):
    report = build_v2_report(tmp_path)
    assert "row_counts" in report
    assert "source_breakdown" in report
    assert "reject_breakdown" in report
    assert "split_leakage" in report
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_v2_build_report.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement the report builder**

Create `src/v2/build_report.py` to compute:
- total row counts
- rows by source
- rows by supervision type
- accepted vs rejected weak rows
- top ICD codes
- top medications
- split leakage summary

- [ ] **Step 4: Run test and live audit**

Run:

```bash
.venv/bin/python -m pytest tests/test_v2_build_report.py -q
.venv/bin/python main.py audit-v2
```

Expected: PASS and a readable report is generated.

- [ ] **Step 5: Debug until the report is acceptable**

If any of these happen:
- weak rows dominate strong rows unexpectedly
- reject rate is near 100%
- invalid ICD codes appear
- identical rows leak across splits

then patch the responsible module and rerun:

```bash
.venv/bin/python main.py build-v2
.venv/bin/python main.py audit-v2
```

Expected: stable, valid report.

---

### Phase 7: Final Result

**Objective:** Publish the finished data foundation for V2.

**Files:**
- Modify: `README.md`
- Modify: `main.py`

- [ ] **Step 1: Document the supported commands**

Document:

```bash
.venv/bin/python main.py check-sources
.venv/bin/python main.py predict-v1
.venv/bin/python main.py build-v2 --strong-only
.venv/bin/python main.py build-v2 --sources nhanes,uci
.venv/bin/python main.py build-v2 --sources nhanes,faers
.venv/bin/python main.py build-v2
.venv/bin/python main.py audit-v2
```

- [ ] **Step 2: Run final verification**

Run:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m compileall src main.py
```

Expected: PASS.

- [ ] **Step 3: Verify final deliverables**

Run:

```bash
find data/processed -maxdepth 2 -type f | sort
find artifacts/v1_baselines -maxdepth 3 -type f | sort
```

Expected final deliverables:
- V1 strong datasets
- V1 trained baseline artifacts
- V2 unified audit dataset
- V2 strong split artifacts
- V2 weak split artifacts
- V2 dataset report

---

## Recommended Execution Sequence

This is the actual execution order I would use:

1. Phase 0 and Phase 1 first, no exceptions.
2. Phase 2 to make the current baseline reusable and source visibility explicit.
3. Phase 3 to get a clean strong-only V2 build.
4. Phase 4 to debug weak sources one at a time.
5. Phase 5 only after staged weak-source builds pass.
6. Phase 6 to audit the finished V2 dataset.
7. Phase 7 only after audit passes.

## Final Result Contract

When this plan is complete, the repo must contain:
- a frozen and documented V1 baseline path
- a strong-only V2 build path
- a staged weak-source build path
- a full composite V2 build path
- a V2 dataset report with source, reject, and leakage analysis

Plan complete and saved to `docs/superpowers/plans/2026-04-13-v1-to-v2-dataset-roadmap.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
