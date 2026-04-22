import pandas as pd
from pathlib import Path

from src.process_faers import map_faers_rows, split_faers_rows, split_faers_rows_from_paths


def test_map_faers_rows_joins_on_primaryid_and_drug_seq():
    drug = pd.DataFrame(
        [
            {"primaryid": 1, "drug_seq": 1, "drugname": "Amlodipine"},
            {"primaryid": 1, "drug_seq": 2, "drugname": "Metformin"},
        ]
    )
    indi = pd.DataFrame(
        [
            {"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"},
            {"primaryid": 1, "indi_drug_seq": 2, "indi_pt": "Type 2 diabetes mellitus"},
        ]
    )

    def fake_mapper(text: str) -> dict[str, object] | None:
        mapping = {
            "hypertension": {"icd_10_code": "I10", "icd_10_description": "Essential (primary) hypertension"},
            "type 2 diabetes mellitus": {
                "icd_10_code": "E11.9",
                "icd_10_description": "Type 2 diabetes mellitus without complications",
            },
        }
        result = mapping.get(text)
        if result is None:
            return None
        return {**result, "mapping_method": "nlm_exact", "mapping_confidence": 1.0}

    rows = map_faers_rows(drug, indi, mapper=fake_mapper, quarter="2024Q1")

    assert len(rows) == 2
    assert {(row["medication_text"], row["icd_10_code"]) for row in rows} == {
        ("amlodipine", "I10"),
        ("metformin", "E11.9"),
    }


def test_map_faers_rows_uses_medication_normalizer():
    drug = pd.DataFrame([{"primaryid": 1, "drug_seq": 1, "drugname": "AMLODIPINE 5MG TAB"}])
    indi = pd.DataFrame([{"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"}])

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "I10",
            "icd_10_description": "Essential (primary) hypertension",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    rows = map_faers_rows(
        drug,
        indi,
        mapper=fake_mapper,
        quarter="2024Q1",
        medication_normalizer=lambda raw: "amlodipine",
    )

    assert rows[0]["medication_text"] == "amlodipine"


def test_map_faers_rows_normalizes_each_unique_medication_once():
    drug = pd.DataFrame(
        [
            {"primaryid": 1, "drug_seq": 1, "drugname": "AMLODIPINE 5MG TAB"},
            {"primaryid": 2, "drug_seq": 1, "drugname": "AMLODIPINE 5MG TAB"},
        ]
    )
    indi = pd.DataFrame(
        [
            {"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"},
            {"primaryid": 2, "indi_drug_seq": 1, "indi_pt": "Hypertension"},
        ]
    )
    calls: list[str] = []

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "I10",
            "icd_10_description": "Essential (primary) hypertension",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    def fake_normalizer(raw: str) -> str:
        calls.append(raw)
        return "amlodipine"

    rows = map_faers_rows(
        drug,
        indi,
        mapper=fake_mapper,
        quarter="2024Q1",
        medication_normalizer=fake_normalizer,
    )

    assert len(rows) == 2
    assert calls == ["AMLODIPINE 5MG TAB"]


def test_map_faers_rows_maps_each_unique_indication_once():
    drug = pd.DataFrame(
        [
            {"primaryid": 1, "drug_seq": 1, "drugname": "Amlodipine"},
            {"primaryid": 2, "drug_seq": 1, "drugname": "Losartan"},
        ]
    )
    indi = pd.DataFrame(
        [
            {"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"},
            {"primaryid": 2, "indi_drug_seq": 1, "indi_pt": "Hypertension"},
        ]
    )
    calls: list[str] = []

    def fake_mapper(text: str) -> dict[str, object] | None:
        calls.append(text)
        return {
            "icd_10_code": "I10",
            "icd_10_description": "Essential (primary) hypertension",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    rows = map_faers_rows(drug, indi, mapper=fake_mapper, quarter="2024Q1")

    assert len(rows) == 2
    assert calls == ["hypertension"]


def test_faers_mapping_keeps_only_high_confidence_indication_matches():
    drug = pd.DataFrame([{"primaryid": 1, "drug_seq": 1, "drugname": "Amlodipine"}])
    indi = pd.DataFrame([{"primaryid": 1, "indi_drug_seq": 1, "indi_pt": "Hypertension"}])

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "I10",
            "icd_10_description": "Essential (primary) hypertension",
            "mapping_method": "nlm_fuzzy",
            "mapping_confidence": 0.4,
        }

    accepted, rejected = split_faers_rows(drug, indi, mapper=fake_mapper, quarter="2024Q1")

    assert accepted == []
    assert rejected[0]["rejection_reason"] == "low_mapping_confidence"


def test_split_faers_rows_from_paths_reads_and_maps_file_pairs(tmp_path: Path):
    drug_path = tmp_path / "DRUG24Q1.txt"
    indi_path = tmp_path / "INDI24Q1.txt"
    drug_path.write_text(
        "primaryid$caseid$drug_seq$drugname\n"
        "1$10$1$Amlodipine\n"
        "1$10$2$Metformin\n",
        encoding="utf-8",
    )
    indi_path.write_text(
        "primaryid$caseid$indi_drug_seq$indi_pt\n"
        "1$10$1$Hypertension\n"
        "1$10$2$Type 2 diabetes mellitus\n",
        encoding="utf-8",
    )

    def fake_mapper(text: str) -> dict[str, object] | None:
        values = {
            "hypertension": {
                "icd_10_code": "I10",
                "icd_10_description": "Essential (primary) hypertension",
                "mapping_method": "local_alias",
                "mapping_confidence": 1.0,
            },
            "type 2 diabetes mellitus": {
                "icd_10_code": "E119",
                "icd_10_description": "Type 2 diabetes mellitus without complications",
                "mapping_method": "local_alias",
                "mapping_confidence": 1.0,
            },
        }
        return values.get(text)

    accepted, rejected = split_faers_rows_from_paths(
        drug_path,
        indi_path,
        mapper=fake_mapper,
        quarter="24Q1",
    )

    assert rejected == []
    assert {(row["medication_text"], row["icd_10_code"]) for row in accepted} == {
        ("amlodipine", "I10"),
        ("metformin", "E119"),
    }
