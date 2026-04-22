from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.baselines.data import format_model_input
from src.v2.candidates import (
    build_candidate_indices,
    build_code_description_lookup,
    generate_candidate_codes,
)
from src.v2.train_reranker import build_reranker_text


def predict_v2(
    *,
    medication_text: str,
    chief_complaint_text: str,
    duration_days: int | None,
    processed_dir: Path,
    model_path: Path,
    max_candidates: int = 20,
    top_k: int = 5,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "medication_text": medication_text,
                "chief_complaint_text": chief_complaint_text,
                "duration_days": duration_days,
            }
        ]
    )
    ranked = predict_v2_for_frame(
        frame=frame,
        processed_dir=processed_dir,
        model_path=model_path,
        max_candidates=max_candidates,
    )
    if ranked.empty:
        return ranked
    return ranked.head(top_k).reset_index(drop=True)


def predict_v2_for_frame(
    frame: pd.DataFrame,
    processed_dir: Path,
    model_path: Path,
    max_candidates: int = 20,
) -> pd.DataFrame:
    unified = pd.read_parquet(processed_dir / "v2_unified_dataset.parquet")
    indices = build_candidate_indices(unified)
    code_to_description = build_code_description_lookup(unified)
    model = joblib.load(model_path)

    rows: list[dict[str, object]] = []
    for row_index, (_, row) in enumerate(frame.iterrows()):
        query_text = format_model_input(row)
        candidates = generate_candidate_codes(
            medication_text=str(row.get("medication_text", "")),
            chief_complaint_text=str(row.get("chief_complaint_text", "")),
            medication_to_icd=indices["medication_to_icd"],
            complaint_to_icd=indices["complaint_to_icd"],
            max_candidates=max_candidates,
        )
        if not candidates:
            continue
        candidate_rows = pd.DataFrame(
            [
                {
                    "sample_id": f"infer_{row_index}",
                    "query_text": query_text,
                    "candidate_code": code,
                    "candidate_description": code_to_description.get(code, ""),
                }
                for code in candidates
            ]
        )
        model_texts = [build_reranker_text(candidate_row) for _, candidate_row in candidate_rows.iterrows()]
        scores = model.predict_proba(model_texts)[:, 1]
        candidate_rows["score"] = scores
        rows.extend(candidate_rows.to_dict(orient="records"))

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["sample_id", "score"], ascending=[True, False], ignore_index=True)
