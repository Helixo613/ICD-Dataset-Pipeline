import pandas as pd

from src.v2.candidates import (
    build_candidate_indices,
    generate_candidate_codes,
    prepare_reranker_pairs,
)


def test_generate_candidate_codes_returns_ranked_unique_codes():
    candidates = generate_candidate_codes(
        medication_text="metformin",
        chief_complaint_text="type 2 diabetes mellitus",
        medication_to_icd={"metformin": ["E11", "R73"]},
        complaint_to_icd={"type 2 diabetes mellitus": ["E11"]},
    )
    assert candidates[0] == "E11"
    assert candidates == ["E11", "R73"]


def test_build_candidate_indices_ranks_codes_by_frequency():
    frame = pd.DataFrame(
        [
            {"medication_text": "metformin", "chief_complaint_text": "diabetes", "icd_10_code": "E11"},
            {"medication_text": "metformin", "chief_complaint_text": "diabetes", "icd_10_code": "E11"},
            {"medication_text": "metformin", "chief_complaint_text": "prediabetes", "icd_10_code": "R73"},
        ]
    )

    indices = build_candidate_indices(frame)

    assert indices["medication_to_icd"]["metformin"] == ["E11", "R73"]
    assert indices["complaint_to_icd"]["diabetes"] == ["E11"]


def test_prepare_reranker_pairs_keeps_true_code_in_candidates():
    frame = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "diabetes",
                "duration_days": 30,
                "icd_10_code": "E11",
            }
        ]
    )

    pairs = prepare_reranker_pairs(
        frame,
        medication_to_icd={"metformin": ["R73"]},
        complaint_to_icd={},
        code_to_description={"E11": "Type 2 diabetes mellitus", "R73": "Elevated blood glucose"},
        max_candidates=5,
    )

    assert set(pairs["candidate_code"]) == {"E11", "R73"}
    assert pairs.loc[pairs["candidate_code"] == "E11", "label"].iloc[0] == 1
