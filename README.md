# ICD Dataset Pipeline

This repository builds ICD training datasets and baseline models for the prescription-to-ICD project.

## Commands

```bash
.venv/bin/python main.py download
.venv/bin/python main.py build
.venv/bin/python main.py audit
.venv/bin/python main.py train-v1-baselines
.venv/bin/python main.py check-sources
.venv/bin/python main.py predict-v1
.venv/bin/python main.py build-v2 --strong-only
.venv/bin/python main.py build-v2 --sources nhanes,uci
.venv/bin/python main.py build-v2 --sources nhanes,faers
.venv/bin/python main.py build-v2
.venv/bin/python main.py audit-v2
.venv/bin/python main.py prepare-v2-reranker
.venv/bin/python main.py train-v2-reranker
.venv/bin/python main.py predict-v2
.venv/bin/python main.py predict-v2 --medication "metformin" --complaint "type 2 diabetes mellitus" --duration-days 30 --top-k 3
```

## Current Status

- V1 baseline is trained on the NHANES strong dataset.
- V2 dataset build supports strong-only and staged composite builds.
- `docs/V1_DATASET_REPORT.md` and `docs/V2_DATASET_REPORT.md` describe the current dataset state.
