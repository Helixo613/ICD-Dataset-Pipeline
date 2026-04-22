from pathlib import Path

import pandas as pd

from src.v1.infer import predict_with_tfidf_model


def test_predict_with_tfidf_model_returns_one_prediction():
    frame = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
            }
        ]
    )
    result = predict_with_tfidf_model(Path("artifacts/v1_baselines/tfidf/model.joblib"), frame)
    assert list(result.columns) == ["pred_label"]
    assert len(result) == 1
