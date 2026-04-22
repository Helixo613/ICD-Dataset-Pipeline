import numpy as np
import pandas as pd

from src.baselines.train_embeddings import train_embedding_baseline


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return np.array([[float(i), float(i + 1)] for i, _ in enumerate(texts)], dtype=float)


def test_train_embedding_baseline_returns_metrics_and_model(tmp_path):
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
    result = train_embedding_baseline(train, valid, output_dir=tmp_path, embedder=FakeEmbedder())
    assert "metrics" in result
    assert "model_path" in result

