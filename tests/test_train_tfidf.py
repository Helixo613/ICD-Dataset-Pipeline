import pandas as pd

from src.baselines.train_tfidf import train_tfidf_baseline


def test_train_tfidf_baseline_returns_metrics_and_model(tmp_path):
    train = pd.DataFrame(
        {
            "text": [
                "medication: metformin | complaint: diabetes | duration_days: 30",
                "medication: lisinopril | complaint: hypertension | duration_days: 90",
            ],
            "label": ["E11", "I10"],
        }
    )
    valid = train.copy()
    result = train_tfidf_baseline(train, valid, output_dir=tmp_path)
    assert "metrics" in result
    assert "model_path" in result

