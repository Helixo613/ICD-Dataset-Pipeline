import pandas as pd

from src.merge import apply_per_code_cap, merge_rows


def test_merge_rows_only_deduplicates_near_exact_matches():
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 30,
                "icd_10_code": "E11.9",
                "label_quality": "high_trust",
                "mapping_confidence": 1.0,
            },
            {
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes follow up",
                "duration_days": 30,
                "icd_10_code": "E11.9",
                "label_quality": "high_trust",
                "mapping_confidence": 1.0,
            },
            {
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 30,
                "icd_10_code": "E11.9",
                "label_quality": "high_trust",
                "mapping_confidence": 1.0,
            },
        ]
    )

    merged = merge_rows([frame], min_confidence=0.9)

    assert len(merged) == 2


def test_merge_rows_preserves_rows_that_only_differ_in_duration():
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 30,
                "icd_10_code": "E11.9",
                "label_quality": "high_trust",
                "mapping_confidence": 1.0,
            },
            {
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 90,
                "icd_10_code": "E11.9",
                "label_quality": "high_trust",
                "mapping_confidence": 1.0,
            },
        ]
    )

    merged = merge_rows([frame], min_confidence=0.9)

    assert len(merged) == 2


def test_apply_per_code_cap_prefers_high_trust_rows():
    frame = pd.DataFrame(
        [
            {"icd_10_code": "I10", "label_quality": "high_trust", "sample_id": "a"},
            {"icd_10_code": "I10", "label_quality": "high_trust", "sample_id": "b"},
            {"icd_10_code": "I10", "label_quality": "weak", "sample_id": "c"},
        ]
    )

    capped = apply_per_code_cap(frame, max_rows_per_code=2, random_state=42)

    assert set(capped["sample_id"]) == {"a", "b"}
