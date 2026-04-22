# V2 Demo Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the staged V2 candidate-generator plus reranker as a usable CLI inference path that accepts prescription-derived fields and returns top-k ICD predictions.

**Architecture:** Keep the current offline V2 stack intact. Add a thin CLI wrapper over `src/v2/infer.py` so the user can pass medication, complaint, and duration directly, then rank candidates with the trained reranker model and return structured predictions.

**Tech Stack:** Python, pandas, scikit-learn, pytest

---

### Task 1: Add CLI-ready V2 inference inputs
- Modify: `src/v2/infer.py`
- Modify: `main.py`
- Test: `tests/test_v2_infer.py`
- Test: `tests/test_main.py`

- [ ] Add a function that accepts medication, complaint, duration, and top-k.
- [ ] Add parser flags for `predict-v2`.
- [ ] Return sorted top-k predictions instead of a hardcoded sample.
- [ ] Verify with focused tests.

### Task 2: Document and verify the demo path
- Modify: `README.md`
- [ ] Add the `predict-v2` command example.
- [ ] Run focused tests and then the full suite.

### Task 3: Deliver the demo contract
- [ ] Ensure the command works with real values from OCR extraction.
- [ ] Keep output machine-readable for easy UI/API wrapping later.
