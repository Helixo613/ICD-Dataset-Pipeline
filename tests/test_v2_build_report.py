from pathlib import Path

import pandas as pd

from src.v2.build_report import build_v2_report


def test_build_v2_report_contains_core_sections(tmp_path: Path):
    pd.DataFrame([{"sample_id": "a", "source": "nhanes", "supervision_type": "strong"}]).to_parquet(
        tmp_path / "v2_unified_dataset.parquet", index=False
    )
    pd.DataFrame([{"sample_id": "a"}]).to_parquet(tmp_path / "v2_strong_train.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "v2_strong_valid.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "v2_strong_test.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "v2_weak_train.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "v2_weak_valid.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "v2_weak_test.parquet", index=False)
    (tmp_path / "interim").mkdir()
    pd.DataFrame().to_parquet(tmp_path / "interim" / "uci_rejects.parquet", index=False)
    pd.DataFrame().to_parquet(tmp_path / "interim" / "faers_rejects.parquet", index=False)

    report = build_v2_report(tmp_path)

    assert "row_counts" in report
    assert "source_breakdown" in report
    assert "reject_breakdown" in report
    assert "split_leakage" in report
