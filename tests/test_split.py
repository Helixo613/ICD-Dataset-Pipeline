from pathlib import Path

import pandas as pd

from src.split import assign_group_splits, write_split_artifacts


def test_assign_group_splits_keeps_same_medication_code_pair_together():
    frame = pd.DataFrame(
        [
            {"medication_text": "metformin", "icd_10_code": "E11.9", "supervision_type": "strong"},
            {"medication_text": "metformin", "icd_10_code": "E11.9", "supervision_type": "strong"},
            {"medication_text": "amlodipine", "icd_10_code": "I10", "supervision_type": "weak"},
        ]
    )

    assigned = assign_group_splits(frame, random_state=42)

    metformin_splits = set(
        assigned.loc[assigned["medication_text"] == "metformin", "split"].tolist()
    )
    assert len(metformin_splits) == 1


def test_write_split_artifacts_writes_strong_and_weak_files(tmp_path: Path):
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "icd_10_code": "E11.9",
                "supervision_type": "strong",
                "split": "train",
            },
            {
                "medication_text": "amlodipine",
                "icd_10_code": "I10",
                "supervision_type": "weak",
                "split": "valid",
            },
        ]
    )

    write_split_artifacts(frame, tmp_path)

    assert (tmp_path / "strong_train.parquet").exists()
    assert (tmp_path / "weak_valid.parquet").exists()


def test_write_split_artifacts_can_write_v2_prefixed_files(tmp_path: Path):
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "icd_10_code": "E11.9",
                "supervision_type": "strong",
                "split": "train",
            }
        ]
    )

    from src.split import write_split_artifacts_with_prefix

    write_split_artifacts_with_prefix(frame, tmp_path, prefix="v2")

    assert (tmp_path / "v2_strong_train.parquet").exists()
