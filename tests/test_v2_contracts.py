from pathlib import Path

import json
import pandas as pd

from src.v2.contracts import (
    FINAL_DATASET_FILES,
    FINAL_DATASET_REQUIRED_COLUMNS,
    FINAL_MODEL_FILES,
    validate_dataset_contract,
    validate_model_contract,
)


def _dataset_row():
    return {
        "sample_id": "a",
        "source": "nhanes",
        "source_record_id": "1",
        "medication_text": "metformin",
        "chief_complaint_text": "diabetes",
        "duration_days": 30,
        "icd_10_code": "E119",
        "icd_10_description": "Type 2 diabetes mellitus without complications",
        "label_quality": "high_trust",
        "supervision_type": "strong",
        "mapping_method": "direct",
        "mapping_confidence": 1.0,
        "split": "train",
    }


def test_validate_dataset_contract_accepts_expected_files(tmp_path: Path):
    for name in FINAL_DATASET_FILES:
        pd.DataFrame([_dataset_row()]).to_parquet(tmp_path / name, index=False)
    result = validate_dataset_contract(tmp_path)
    assert "files" in result
    assert set(FINAL_DATASET_REQUIRED_COLUMNS).issubset(result["columns"][FINAL_DATASET_FILES[0]])


def test_validate_model_contract_accepts_expected_files(tmp_path: Path):
    for name in FINAL_MODEL_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            pd.DataFrame([{"a": 1}]).to_parquet(path, index=False)
        elif path.suffix == ".json":
            path.write_text(json.dumps({"ranking_metrics": {"top1_accuracy": 1.0}}), encoding="utf-8")
        else:
            path.write_bytes(b"model")
    result = validate_model_contract(tmp_path)
    assert "files" in result
