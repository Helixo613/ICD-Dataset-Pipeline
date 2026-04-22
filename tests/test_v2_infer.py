from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.v2.infer import predict_v2, predict_v2_for_frame


def test_predict_v2_for_frame_returns_ranked_candidates(tmp_path: Path):
    unified = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "icd_10_code": "E11",
                "icd_10_description": "Type 2 diabetes mellitus",
            },
            {
                "sample_id": "b",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "prediabetes",
                "duration_days": 30,
                "icd_10_code": "R73",
                "icd_10_description": "Elevated blood glucose level",
            },
        ]
    )
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    unified.to_parquet(processed_dir / "v2_unified_dataset.parquet", index=False)

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    train_texts = [
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: E11 | candidate_description: Type 2 diabetes mellitus",
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: R73 | candidate_description: Elevated blood glucose level",
    ]
    model.fit(train_texts, [1, 0])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    joblib.dump(model, model_dir / "model.joblib")

    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
            }
        ]
    )

    predictions = predict_v2_for_frame(
        frame=frame,
        processed_dir=processed_dir,
        model_path=model_dir / "model.joblib",
        max_candidates=5,
    )

    assert len(predictions) >= 1
    assert predictions.iloc[0]["candidate_code"] == "E11"
    assert "score" in predictions.columns


def test_predict_v2_returns_top_k_rows(tmp_path: Path):
    unified = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "icd_10_code": "E11",
                "icd_10_description": "Type 2 diabetes mellitus",
            },
            {
                "sample_id": "b",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "prediabetes",
                "duration_days": 30,
                "icd_10_code": "R73",
                "icd_10_description": "Elevated blood glucose level",
            },
        ]
    )
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    unified.to_parquet(processed_dir / "v2_unified_dataset.parquet", index=False)

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    train_texts = [
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: E11 | candidate_description: Type 2 diabetes mellitus",
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: R73 | candidate_description: Elevated blood glucose level",
    ]
    model.fit(train_texts, [1, 0])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    joblib.dump(model, model_dir / "model.joblib")

    predictions = predict_v2(
        medication_text="metformin",
        chief_complaint_text="type 2 diabetes mellitus",
        duration_days=30,
        processed_dir=processed_dir,
        model_path=model_dir / "model.joblib",
        top_k=1,
    )

    assert len(predictions) == 1
    assert predictions.iloc[0]["candidate_code"] == "E11"
