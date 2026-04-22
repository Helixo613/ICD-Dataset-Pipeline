from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.baselines.evaluate import compute_classification_metrics


def train_embedding_baseline(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    output_dir: Path,
    embedder=None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if embedder is None:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    train_vec = np.asarray(embedder.encode(train["text"].tolist(), show_progress_bar=False))
    valid_vec = np.asarray(embedder.encode(valid["text"].tolist(), show_progress_bar=False))
    clf = LogisticRegression(max_iter=2000)
    clf.fit(train_vec, train["label"])
    valid_pred = clf.predict(valid_vec)
    metrics = compute_classification_metrics(
        y_true=valid["label"].tolist(),
        y_pred=valid_pred.tolist(),
        labels=sorted(train["label"].unique()),
    )
    model_path = output_dir / "classifier.joblib"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "valid_predictions.csv"
    joblib.dump(clf, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "text": valid["text"],
            "true_label": valid["label"],
            "pred_label": valid_pred,
        }
    ).to_csv(predictions_path, index=False)
    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
    }
