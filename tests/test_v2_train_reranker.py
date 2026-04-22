from pathlib import Path

import pandas as pd

from src.v2.train_reranker import (
    build_reranker_text,
    compute_ranking_metrics,
    train_v2_reranker,
)


def test_build_reranker_text_includes_query_and_candidate_fields():
    row = pd.Series(
        {
            "query_text": "medication: metformin | complaint: diabetes | duration_days: 30",
            "candidate_code": "E11",
            "candidate_description": "Type 2 diabetes mellitus",
        }
    )

    text = build_reranker_text(row)

    assert "medication: metformin" in text
    assert "candidate_code: E11" in text
    assert "candidate_description: Type 2 diabetes mellitus" in text


def test_compute_ranking_metrics_scores_grouped_predictions():
    frame = pd.DataFrame(
        [
            {"sample_id": "a", "label": 1, "score": 0.9},
            {"sample_id": "a", "label": 0, "score": 0.1},
            {"sample_id": "b", "label": 0, "score": 0.7},
            {"sample_id": "b", "label": 1, "score": 0.8},
        ]
    )

    metrics = compute_ranking_metrics(frame)

    assert metrics["top1_accuracy"] == 1.0
    assert metrics["top3_accuracy"] == 1.0
    assert metrics["mrr"] == 1.0


def test_train_v2_reranker_writes_artifacts(tmp_path: Path):
    train = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "query_text": "medication: metformin | complaint: diabetes | duration_days: 30",
                "candidate_code": "E11",
                "candidate_description": "Type 2 diabetes mellitus",
                "label": 1,
            },
            {
                "sample_id": "a",
                "query_text": "medication: metformin | complaint: diabetes | duration_days: 30",
                "candidate_code": "R73",
                "candidate_description": "Elevated blood glucose level",
                "label": 0,
            },
            {
                "sample_id": "b",
                "query_text": "medication: amlodipine | complaint: hypertension | duration_days: unknown",
                "candidate_code": "I10",
                "candidate_description": "Essential (primary) hypertension",
                "label": 1,
            },
            {
                "sample_id": "b",
                "query_text": "medication: amlodipine | complaint: hypertension | duration_days: unknown",
                "candidate_code": "R03",
                "candidate_description": "Elevated blood-pressure reading",
                "label": 0,
            },
        ]
    )
    valid = train.copy()

    result = train_v2_reranker(train, valid, output_dir=tmp_path)

    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "valid_predictions.parquet").exists()
    assert "ranking_metrics" in result
