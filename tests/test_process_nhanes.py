import pandas as pd

from src.process_nhanes import expand_nhanes_rows


def test_expand_nhanes_rows_unpivots_multiple_reason_codes():
    frame = pd.DataFrame(
        [
            {
                "SEQN": 1,
                "RXDDRUG": "Metformin",
                "RXDDAYS": 30,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
                "RXDRSC2": "Z79.84",
                "RXDRSD2": "Long term use of oral hypoglycemic drugs",
            }
        ]
    )

    rows = expand_nhanes_rows(frame, cycle="2017-2018")

    assert len(rows) == 2
    assert {row["icd_10_code"] for row in rows} == {"E11.9", "Z79.84"}
    assert all(row["label_quality"] == "high_trust" for row in rows)
    assert all(row["supervision_type"] == "strong" for row in rows)


def test_expand_nhanes_rows_uses_medication_normalizer():
    frame = pd.DataFrame(
        [
            {
                "SEQN": 2,
                "RXDDRUG": "METFORMIN HCL 500MG TAB",
                "RXDDAYS": 30,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
            }
        ]
    )

    rows = expand_nhanes_rows(frame, cycle="2017-2018", medication_normalizer=lambda raw: "metformin")

    assert rows[0]["medication_text"] == "metformin"


def test_expand_nhanes_rows_normalizes_each_unique_medication_once():
    frame = pd.DataFrame(
        [
            {
                "SEQN": 2,
                "RXDDRUG": "METFORMIN HCL 500MG TAB",
                "RXDDAYS": 30,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
            },
            {
                "SEQN": 3,
                "RXDDRUG": "METFORMIN HCL 500MG TAB",
                "RXDDAYS": 90,
                "RXDRSC1": "E11.9",
                "RXDRSD1": "Type 2 diabetes mellitus without complications",
            },
        ]
    )
    calls: list[str] = []

    def fake_normalizer(raw: str) -> str:
        calls.append(raw)
        return "metformin"

    rows = expand_nhanes_rows(frame, cycle="2017-2018", medication_normalizer=fake_normalizer)

    assert len(rows) == 2
    assert calls == ["METFORMIN HCL 500MG TAB"]
