from __future__ import annotations

from pathlib import Path

import pandas as pd


FINAL_DATASET_FILES = [
    "v2_unified_dataset.parquet",
    "v2_strong_train.parquet",
    "v2_strong_valid.parquet",
    "v2_strong_test.parquet",
    "v2_weak_train.parquet",
    "v2_weak_valid.parquet",
    "v2_weak_test.parquet",
]

FINAL_DATASET_REQUIRED_COLUMNS = [
    "sample_id",
    "source",
    "source_record_id",
    "medication_text",
    "chief_complaint_text",
    "duration_days",
    "icd_10_code",
    "icd_10_description",
    "label_quality",
    "supervision_type",
    "mapping_method",
    "mapping_confidence",
    "split",
]

FINAL_MODEL_FILES = [
    "artifacts/v2_reranker/train.parquet",
    "artifacts/v2_reranker/valid.parquet",
    "artifacts/v2_reranker/test.parquet",
    "artifacts/v2_reranker_model/model.joblib",
    "artifacts/v2_reranker_model/metrics.json",
    "artifacts/v2_reranker_model/valid_predictions.parquet",
]


def validate_dataset_contract(processed_dir: Path) -> dict[str, object]:
    missing_files = [name for name in FINAL_DATASET_FILES if not (processed_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing dataset contract files: {missing_files}")
    column_report: dict[str, list[str]] = {}
    for name in FINAL_DATASET_FILES:
        frame = pd.read_parquet(processed_dir / name)
        missing_columns = [col for col in FINAL_DATASET_REQUIRED_COLUMNS if col not in frame.columns]
        if missing_columns:
            raise ValueError(f"{name} missing required columns: {missing_columns}")
        column_report[name] = list(frame.columns)
    return {"files": FINAL_DATASET_FILES, "columns": column_report}


def validate_model_contract(base_dir: Path) -> dict[str, object]:
    missing_files = [name for name in FINAL_MODEL_FILES if not (base_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing model contract files: {missing_files}")
    return {"files": FINAL_MODEL_FILES}
