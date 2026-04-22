from pathlib import Path

import pandas as pd

from src.v2.candidates import build_reranker_artifacts


def test_build_reranker_artifacts_writes_split_files(tmp_path: Path):
    processed = tmp_path / "processed"
    processed.mkdir()
    unified = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 30,
                "icd_10_code": "E11",
                "icd_10_description": "Type 2 diabetes mellitus",
            },
            {
                "sample_id": "b",
                "source": "uci",
                "split": "valid",
                "medication_text": "amlodipine",
                "chief_complaint_text": "hypertension",
                "duration_days": None,
                "icd_10_code": "I10",
                "icd_10_description": "Essential (primary) hypertension",
            },
        ]
    )
    unified.to_parquet(processed / "v2_unified_dataset.parquet", index=False)
    unified.loc[unified["split"] == "train"].to_parquet(processed / "v2_strong_train.parquet", index=False)
    pd.DataFrame(columns=unified.columns).to_parquet(processed / "v2_weak_train.parquet", index=False)
    pd.DataFrame(columns=unified.columns).to_parquet(processed / "v2_strong_valid.parquet", index=False)
    unified.loc[unified["split"] == "valid"].to_parquet(processed / "v2_weak_valid.parquet", index=False)
    pd.DataFrame(columns=unified.columns).to_parquet(processed / "v2_strong_test.parquet", index=False)
    pd.DataFrame(columns=unified.columns).to_parquet(processed / "v2_weak_test.parquet", index=False)

    output_dir = tmp_path / "reranker"
    summary = build_reranker_artifacts(processed, output_dir, max_candidates=5)

    assert (output_dir / "train.parquet").exists()
    assert (output_dir / "valid.parquet").exists()
    assert summary["train"]["unique_queries"] == 1
