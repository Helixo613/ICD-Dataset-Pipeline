from pathlib import Path

import pandas as pd

from src.baselines.data import (
    V1SplitBundle,
    format_model_input,
    icd_to_category,
    load_v1_splits,
    prepare_v1_split,
)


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


def test_prepare_v1_split_returns_text_and_category_labels():
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "icd_10_code": "E11.9",
            }
        ]
    )
    prepared = prepare_v1_split(frame)
    assert prepared.texts == [
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30"
    ]
    assert prepared.labels == ["E11"]


def test_load_v1_splits_reads_strong_split_files(tmp_path: Path):
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "icd_10_code": "E11.9",
            }
        ]
    )
    for name in ("strong_train.parquet", "strong_valid.parquet", "strong_test.parquet"):
        frame.to_parquet(tmp_path / name, index=False)

    bundle = load_v1_splits(tmp_path)

    assert isinstance(bundle, V1SplitBundle)
    assert len(bundle.train) == 1
    assert len(bundle.valid) == 1
    assert len(bundle.test) == 1
