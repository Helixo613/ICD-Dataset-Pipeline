from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.baselines.evaluate import compute_classification_metrics


def train_tfidf_baseline(train: pd.DataFrame, valid: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    pipeline.fit(train["text"], train["label"])
    valid_pred = pipeline.predict(valid["text"])
    metrics = compute_classification_metrics(
        y_true=valid["label"].tolist(),
        y_pred=valid_pred.tolist(),
        labels=sorted(train["label"].unique()),
    )
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "valid_predictions.csv"
    joblib.dump(pipeline, model_path)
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
