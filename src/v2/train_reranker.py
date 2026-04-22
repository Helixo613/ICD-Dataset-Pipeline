from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_reranker_text(row: pd.Series) -> str:
    return (
        f"{row.get('query_text', '')} | "
        f"candidate_code: {row.get('candidate_code', '')} | "
        f"candidate_description: {row.get('candidate_description', '')}"
    )


def compute_ranking_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {"top1_accuracy": 0.0, "top3_accuracy": 0.0, "mrr": 0.0}
    top1_hits = 0
    top3_hits = 0
    reciprocal_ranks = 0.0
    groups = frame.sort_values(["sample_id", "score"], ascending=[True, False]).groupby("sample_id")
    total = 0
    for _, group in groups:
        total += 1
        labels = group["label"].tolist()
        if labels and labels[0] == 1:
            top1_hits += 1
        if 1 in labels[:3]:
            top3_hits += 1
        for rank, label in enumerate(labels, start=1):
            if label == 1:
                reciprocal_ranks += 1.0 / rank
                break
    return {
        "top1_accuracy": top1_hits / total,
        "top3_accuracy": top3_hits / total,
        "mrr": reciprocal_ranks / total,
    }


def train_v2_reranker(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_texts = [build_reranker_text(row) for _, row in train.iterrows()]
    valid_frame = valid.copy()
    valid_frame["model_text"] = [build_reranker_text(row) for _, row in valid_frame.iterrows()]

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(train_texts, train["label"].tolist())

    scores = model.predict_proba(valid_frame["model_text"])[:, 1]
    valid_frame["score"] = scores
    metrics = compute_ranking_metrics(valid_frame[["sample_id", "label", "score"]])

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "valid_predictions.parquet"

    joblib.dump(model, model_path)
    metrics_payload = {
        "model_type": "tfidf_logreg_binary_reranker",
        "dataset_version": "v2_nhanes_uci_faers_local_weak_only",
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "ranking_metrics": metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    valid_frame.to_parquet(predictions_path, index=False)

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "dataset_version": metrics_payload["dataset_version"],
        "ranking_metrics": metrics,
    }


def train_v2_reranker_from_artifacts(
    reranker_dir: Path,
    output_dir: Path,
) -> dict[str, object]:
    train = pd.read_parquet(reranker_dir / "train.parquet")
    valid = pd.read_parquet(reranker_dir / "valid.parquet")
    return train_v2_reranker(train, valid, output_dir)
