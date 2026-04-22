from pathlib import Path

import pandas as pd

from src.pipeline import build_dataset_from_frames, build_v2_dataset
from src.quality_checks import summarize_dataset, summarize_source_readiness


def test_build_dataset_from_frames_writes_expected_artifacts(tmp_path: Path):
    nhanes = pd.DataFrame(
        [
            {
                "SEQN": 1,
                "RXDDRUG": "Metformin",
                "RXDDAYS": 30,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
            }
        ]
    )
    uci = pd.DataFrame([{"drugName": "Sertraline", "condition": "Depression"}])
    faers_drug = pd.DataFrame([{"primaryid": 1, "drug_seq": 1, "drugname": "Amlodipine"}])
    faers_indi = pd.DataFrame([{"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"}])
    icd_map = {
        "E11.9": "Type 2 diabetes mellitus without complications",
        "F32.9": "Major depressive disorder, single episode, unspecified",
        "I10": "Essential (primary) hypertension",
    }

    def fake_mapper(text: str):
        values = {
            "depression": {
                "icd_10_code": "F32.9",
                "icd_10_description": icd_map["F32.9"],
                "mapping_method": "nlm_exact",
                "mapping_confidence": 1.0,
            },
            "hypertension": {
                "icd_10_code": "I10",
                "icd_10_description": icd_map["I10"],
                "mapping_method": "nlm_exact",
                "mapping_confidence": 1.0,
            },
        }
        return values.get(text)

    outputs = build_dataset_from_frames(
        nhanes_frames={"2017-2018": nhanes},
        uci_frame=uci,
        faers_frames=[("2024Q1", faers_drug, faers_indi)],
        icd_mapping=icd_map,
        output_dir=tmp_path,
        weak_mapper=fake_mapper,
        medication_normalizer=lambda raw: raw.strip().lower().split()[0],
    )

    assert (tmp_path / "unified_icd_dataset.parquet").exists()
    assert (tmp_path / "strong_train.parquet").exists()
    assert (tmp_path / "interim" / "nhanes.parquet").exists()
    assert (tmp_path / "interim" / "uci.parquet").exists()
    assert (tmp_path / "interim" / "uci_rejects.parquet").exists()
    assert (tmp_path / "interim" / "faers.parquet").exists()
    assert (tmp_path / "interim" / "faers_rejects.parquet").exists()
    assert "summary" in outputs


def test_summarize_dataset_reports_quality_and_split_breakdowns():
    frame = pd.DataFrame(
        [
            {"icd_10_code": "E11.9", "medication_text": "metformin", "supervision_type": "strong", "split": "train"},
            {"icd_10_code": "I10", "medication_text": "amlodipine", "supervision_type": "weak", "split": "test"},
        ]
    )

    summary = summarize_dataset(frame)

    assert summary["rows"] == 2
    assert summary["strong_rows"] == 1
    assert summary["weak_rows"] == 1
    assert summary["train_rows"] == 1
    assert summary["test_rows"] == 1


def test_summarize_source_readiness_reports_missing_and_present_sources(tmp_path: Path):
    (tmp_path / "nhanes").mkdir(parents=True)
    (tmp_path / "uci").mkdir(parents=True)
    (tmp_path / "faers" / "ASCII").mkdir(parents=True)
    (tmp_path / "icd10").mkdir(parents=True)
    (tmp_path / "nhanes" / "RXQ_RX_H.XPT").write_text("", encoding="utf-8")
    (tmp_path / "uci" / "drugsComTrain_raw.csv").write_text("", encoding="utf-8")
    (tmp_path / "faers" / "ASCII" / "DRUG24Q2.txt").write_text("", encoding="utf-8")
    (tmp_path / "faers" / "ASCII" / "INDI24Q2.txt").write_text("", encoding="utf-8")
    (tmp_path / "icd10" / "icd10cm-codes-2026.txt").write_text("A00 Cholera\n", encoding="utf-8")

    summary = summarize_source_readiness(tmp_path)

    assert summary["nhanes"]["present"] is True
    assert summary["uci"]["present"] is True
    assert summary["faers"]["present"] is True
    assert summary["icd10"]["present"] is True


def test_build_v2_dataset_includes_faers_rows_from_raw_files(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "nhanes").mkdir(parents=True)
    (raw_dir / "uci").mkdir(parents=True)
    (raw_dir / "faers" / "ASCII").mkdir(parents=True)
    (raw_dir / "icd10").mkdir(parents=True)

    (raw_dir / "nhanes" / "RXQ_RX_H.XPT").write_text("", encoding="utf-8")
    (raw_dir / "icd10" / "icd10cm-codes-2026.txt").write_text(
        "I10 Essential (primary) hypertension\n"
        "E119 Type 2 diabetes mellitus without complications\n",
        encoding="utf-8",
    )
    (raw_dir / "faers" / "ASCII" / "DRUG24Q1.txt").write_text(
        "primaryid$caseid$drug_seq$drugname\n"
        "1$10$1$Amlodipine\n",
        encoding="utf-8",
    )
    (raw_dir / "faers" / "ASCII" / "INDI24Q1.txt").write_text(
        "primaryid$caseid$indi_drug_seq$indi_pt\n"
        "1$10$1$Hypertension\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"
    result = build_v2_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        sources=("faers",),
        local_weak_only=True,
    )

    frame = pd.read_parquet(output_dir / "v2_unified_dataset.parquet")
    assert result["summary"]["rows"] == 1
    assert frame["source"].tolist() == ["faers"]
    assert frame["icd_10_code"].tolist() == ["I10"]
