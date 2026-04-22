from __future__ import annotations

import json
from pathlib import Path

from src.v2.infer import predict_v2


def predict_from_ocr_payload(
    payload: dict[str, object],
    *,
    processed_dir: Path,
    model_path: Path,
    top_k: int = 5,
) -> dict[str, object]:
    predictions = predict_v2(
        medication_text=str(payload.get("medication_text", "")),
        chief_complaint_text=str(payload.get("chief_complaint_text", "")),
        duration_days=payload.get("duration_days"),
        processed_dir=processed_dir,
        model_path=model_path,
        top_k=top_k,
    )
    records = predictions.to_dict(orient="records")
    return {
        "top_prediction": records[0] if records else None,
        "top_k_predictions": records,
        "candidate_count": len(records),
        "model_version": "v2_reranker_tfidf_logreg",
        "raw_text": payload.get("raw_text"),
    }


def predict_from_ocr_json(
    input_path: Path,
    *,
    processed_dir: Path,
    model_path: Path,
    top_k: int = 5,
) -> dict[str, object]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    return predict_from_ocr_payload(
        payload,
        processed_dir=processed_dir,
        model_path=model_path,
        top_k=top_k,
    )
