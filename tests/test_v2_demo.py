import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.v2.demo import predict_from_ocr_json, predict_from_ocr_payload


def _setup_demo_assets(tmp_path: Path):
    unified = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "icd_10_code": "E119",
                "icd_10_description": "Type 2 diabetes mellitus without complications",
            },
            {
                "sample_id": "b",
                "source": "nhanes",
                "split": "train",
                "medication_text": "metformin",
                "chief_complaint_text": "prediabetes",
                "duration_days": 30,
                "icd_10_code": "R7303",
                "icd_10_description": "Prediabetes",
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
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: E119 | candidate_description: Type 2 diabetes mellitus without complications",
        "medication: metformin | complaint: type 2 diabetes mellitus | duration_days: 30 | candidate_code: R7303 | candidate_description: Prediabetes",
    ]
    model.fit(train_texts, [1, 0])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    joblib.dump(model, model_dir / "model.joblib")
    return processed_dir, model_dir / "model.joblib"


def test_predict_from_ocr_payload_returns_demo_shape(tmp_path: Path):
    processed_dir, model_path = _setup_demo_assets(tmp_path)
    result = predict_from_ocr_payload(
        {
            "medication_text": "metformin",
            "chief_complaint_text": "type 2 diabetes mellitus",
            "duration_days": 30,
        },
        processed_dir=processed_dir,
        model_path=model_path,
        top_k=2,
    )
    assert "top_prediction" in result
    assert "top_k_predictions" in result
    assert result["candidate_count"] >= 1


def test_predict_from_ocr_json_reads_file(tmp_path: Path):
    processed_dir, model_path = _setup_demo_assets(tmp_path)
    payload_path = tmp_path / "sample.json"
    payload_path.write_text(
        json.dumps(
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
                "raw_text": "Metformin 500 mg once daily",
            }
        ),
        encoding="utf-8",
    )
    result = predict_from_ocr_json(
        payload_path,
        processed_dir=processed_dir,
        model_path=model_path,
        top_k=2,
    )
    assert result["top_prediction"]["candidate_code"] == "E119"
