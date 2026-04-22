import pandas as pd
from pathlib import Path

from src.process_uci import load_uci_file, map_uci_rows
from src.process_uci import split_uci_rows


def test_map_uci_rows_uses_mapper_and_marks_rows_weak():
    frame = pd.DataFrame([{"drugName": "Sertraline", "condition": "Depression"}])

    def fake_mapper(text: str) -> dict[str, object] | None:
        assert text == "depression"
        return {
            "icd_10_code": "F32.9",
            "icd_10_description": "Major depressive disorder, single episode, unspecified",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    rows = map_uci_rows(frame, mapper=fake_mapper, source_name="uci")

    assert len(rows) == 1
    assert rows[0]["medication_text"] == "sertraline"
    assert rows[0]["chief_complaint_text"] == "depression"
    assert rows[0]["supervision_type"] == "weak"


def test_map_uci_rows_uses_medication_normalizer():
    frame = pd.DataFrame([{"drugName": "SERTRALINE 50 MG", "condition": "Depression"}])

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "F32.9",
            "icd_10_description": "Major depressive disorder, single episode, unspecified",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    rows = map_uci_rows(frame, mapper=fake_mapper, medication_normalizer=lambda raw: "sertraline")

    assert rows[0]["medication_text"] == "sertraline"


def test_map_uci_rows_normalizes_each_unique_medication_once():
    frame = pd.DataFrame(
        [
            {"drugName": "SERTRALINE 50 MG", "condition": "Depression"},
            {"drugName": "SERTRALINE 50 MG", "condition": "Depression"},
        ]
    )
    calls: list[str] = []

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "F32.9",
            "icd_10_description": "Major depressive disorder, single episode, unspecified",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    def fake_normalizer(raw: str) -> str:
        calls.append(raw)
        return "sertraline"

    rows = map_uci_rows(frame, mapper=fake_mapper, medication_normalizer=fake_normalizer)

    assert len(rows) == 2
    assert calls == ["SERTRALINE 50 MG"]


def test_load_uci_file_supports_csv(tmp_path: Path):
    path = tmp_path / "drugsComTrain_raw.csv"
    path.write_text("drugName,condition\nSertraline,Depression\n", encoding="utf-8")

    frame = load_uci_file(str(path))

    assert list(frame.columns) == ["drugName", "condition"]
    assert frame.iloc[0]["drugName"] == "Sertraline"


def test_map_uci_rows_maps_each_unique_condition_once():
    frame = pd.DataFrame(
        [
            {"drugName": "Sertraline", "condition": "Depression"},
            {"drugName": "Fluoxetine", "condition": "Depression"},
        ]
    )
    calls: list[str] = []

    def fake_mapper(text: str) -> dict[str, object] | None:
        calls.append(text)
        return {
            "icd_10_code": "F32.9",
            "icd_10_description": "Major depressive disorder, single episode, unspecified",
            "mapping_method": "nlm_exact",
            "mapping_confidence": 1.0,
        }

    rows = map_uci_rows(frame, mapper=fake_mapper)

    assert len(rows) == 2
    assert calls == ["depression"]


def test_uci_mapping_marks_low_confidence_condition_as_reject():
    frame = pd.DataFrame([{"drugName": "Sertraline", "condition": "Depression"}])

    def fake_mapper(_: str) -> dict[str, object] | None:
        return {
            "icd_10_code": "F32.9",
            "icd_10_description": "Major depressive disorder, single episode, unspecified",
            "mapping_method": "nlm_fuzzy",
            "mapping_confidence": 0.5,
        }

    accepted, rejected = split_uci_rows(frame, mapper=fake_mapper)

    assert accepted == []
    assert rejected[0]["rejection_reason"] == "low_mapping_confidence"
