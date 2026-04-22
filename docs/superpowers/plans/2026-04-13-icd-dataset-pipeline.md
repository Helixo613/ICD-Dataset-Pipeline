# ICD Dataset Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a dataset synthesis pipeline that downloads, normalizes, merges, and splits open sources into explicit `strong_*` and `weak_*` ICD training artifacts.

**Architecture:** Implement the pipeline as small Python modules with one responsibility each: configuration, downloading, ICD lookup, normalization, per-source extraction, merge, split, and audit. Keep the merged all-tier dataset only for inspection, and emit separate strong/weak split files as the actual training contract.

**Tech Stack:** Python, pandas, pyarrow, requests, pyreadstat, pytest

---

### Task 1: Scaffold the project

**Files:**
- Create: `src/__init__.py`
- Create: `src/config.py`
- Create: `requirements.txt`
- Create: `pytest.ini`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path

from src.config import DATA_DIR, PROCESSED_DIR, RAW_DIR


def test_config_paths_are_under_data_dir():
    assert RAW_DIR.parent == DATA_DIR
    assert PROCESSED_DIR.parent == DATA_DIR


def test_required_directories_can_be_created(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.BASE_DIR", tmp_path)
    from src.config import build_paths

    paths = build_paths(tmp_path)
    for path in paths.values():
        if path.suffix:
            continue
        assert isinstance(path, Path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 3: Write minimal implementation**

Create `src/config.py` with path builders and constants for raw/interim/processed directories. Add `src/__init__.py`, `requirements.txt`, `pytest.ini`, and empty `tests/conftest.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests -q`
Expected: PASS for config tests

### Task 2: Implement ICD reference loading

**Files:**
- Create: `src/icd_lookup.py`
- Test: `tests/test_icd_lookup.py`

- [ ] **Step 1: Write the failing test**

```python
from src.icd_lookup import load_icd_reference_text


def test_load_icd_reference_parses_code_and_description():
    mapping = load_icd_reference_text("A00 Cholera\nB00 Herpesviral [herpes simplex] infections\n")
    assert mapping["A00"] == "Cholera"
    assert mapping["B00"] == "Herpesviral [herpes simplex] infections"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_icd_lookup.py -q`
Expected: FAIL with `ImportError` or missing function

- [ ] **Step 3: Write minimal implementation**

Implement text parsing, code normalization, reference DataFrame export, and validation helpers.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_icd_lookup.py -q`
Expected: PASS

### Task 3: Implement normalization and cache interfaces

**Files:**
- Create: `src/normalize.py`
- Test: `tests/test_normalize.py`

- [ ] **Step 1: Write the failing tests**

```python
from src.normalize import normalize_complaint, normalize_icd_code, normalize_medication_fallback


def test_normalize_complaint_collapses_spaces():
    assert normalize_complaint("  chest   pain  ") == "chest pain"


def test_normalize_icd_code_uppercases_and_trims():
    assert normalize_icd_code(" e11.9 ") == "E11.9"


def test_normalize_medication_fallback_lowercases():
    assert normalize_medication_fallback("METFORMIN HCL 500MG TAB") == "metformin hcl 500mg tab"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_normalize.py -q`
Expected: FAIL with missing module/functions

- [ ] **Step 3: Write minimal implementation**

Implement normalization helpers and cache-backed API client interfaces that are injectable in tests.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_normalize.py -q`
Expected: PASS

### Task 4: Implement NHANES extraction

**Files:**
- Create: `src/process_nhanes.py`
- Test: `tests/test_process_nhanes.py`

- [ ] **Step 1: Write the failing test**

```python
import pandas as pd

from src.process_nhanes import expand_nhanes_rows


def test_expand_nhanes_rows_unpivots_multiple_reason_codes():
    frame = pd.DataFrame(
        [
            {
                "SEQN": 1,
                "RXDDRUG": "Metformin",
                "RXDDAYS": 30,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
                "RXDRSC2": "Z79.84",
                "RXDRSD2": "Long term use of oral hypoglycemic drugs",
            }
        ]
    )
    rows = expand_nhanes_rows(frame, cycle="2017-2018")
    assert len(rows) == 2
    assert {row["icd_10_code"] for row in rows} == {"E11.9", "Z79.84"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_process_nhanes.py -q`
Expected: FAIL with missing module/function

- [ ] **Step 3: Write minimal implementation**

Implement row expansion, schema mapping, and high-trust metadata assignment.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_process_nhanes.py -q`
Expected: PASS

### Task 5: Implement UCI and FAERS mappers

**Files:**
- Create: `src/process_uci.py`
- Create: `src/process_faers.py`
- Test: `tests/test_process_uci.py`
- Test: `tests/test_process_faers.py`

- [ ] **Step 1: Write the failing tests**

Add tests that:
- map a UCI row with a fake ICD mapper into a weak row
- join FAERS DRUG and INDI on `primaryid + drug_seq/indi_drug_seq`
- reject unmatched FAERS rows

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_process_uci.py tests/test_process_faers.py -q`
Expected: FAIL with missing modules/functions

- [ ] **Step 3: Write minimal implementation**

Implement source-specific transforms with injected ICD mapping callables so tests stay offline.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_process_uci.py tests/test_process_faers.py -q`
Expected: PASS

### Task 6: Implement merge and split outputs

**Files:**
- Create: `src/merge.py`
- Create: `src/split.py`
- Test: `tests/test_merge.py`
- Test: `tests/test_split.py`

- [ ] **Step 1: Write the failing tests**

Add tests that:
- near-exact dedup only removes identical `(medication_text, chief_complaint_text, icd_10_code)` rows
- per-code cap prefers `high_trust`
- split writes `strong_*` and `weak_*` artifact partitions

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_merge.py tests/test_split.py -q`
Expected: FAIL with missing modules/functions

- [ ] **Step 3: Write minimal implementation**

Implement merge filtering, per-code cap, grouped split assignment, and strong/weak artifact filtering.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_merge.py tests/test_split.py -q`
Expected: PASS

### Task 7: Implement downloader and CLI orchestration

**Files:**
- Create: `src/download.py`
- Create: `src/quality_checks.py`
- Create: `main.py`
- Test: `tests/test_download.py`
- Test: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

Add tests that:
- build download targets from config without hitting the network
- dispatch `download`, `build`, and `audit` CLI commands to the right functions

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_download.py tests/test_main.py -q`
Expected: FAIL with missing modules/functions

- [ ] **Step 3: Write minimal implementation**

Implement download target enumeration, orchestration functions, and CLI command parsing.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_download.py tests/test_main.py -q`
Expected: PASS

### Task 8: Verify the whole test suite

**Files:**
- Test: `tests/`

- [ ] **Step 1: Run the full suite**

Run: `pytest tests -q`
Expected: PASS

- [ ] **Step 2: Spot-check import paths and generated docs**

Run: `python -m compileall src main.py`
Expected: PASS

