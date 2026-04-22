from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.baselines.data import format_model_input


def _rank_mapping(frame: pd.DataFrame, key_column: str, value_column: str) -> dict[str, list[str]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    subset = frame[[key_column, value_column]].dropna()
    for _, row in subset.iterrows():
        key = str(row[key_column]).strip()
        value = str(row[value_column]).strip()
        if key and value:
            counts[key][value] += 1
    return {
        key: [code for code, _ in counter.most_common()]
        for key, counter in counts.items()
    }


def build_candidate_indices(frame: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    return {
        "medication_to_icd": _rank_mapping(frame, "medication_text", "icd_10_code"),
        "complaint_to_icd": _rank_mapping(frame, "chief_complaint_text", "icd_10_code"),
    }


def build_code_description_lookup(frame: pd.DataFrame) -> dict[str, str]:
    subset = frame[["icd_10_code", "icd_10_description"]].dropna().drop_duplicates()
    return {
        str(row["icd_10_code"]).strip(): str(row["icd_10_description"]).strip()
        for _, row in subset.iterrows()
    }


def generate_candidate_codes(
    medication_text: str,
    chief_complaint_text: str,
    medication_to_icd: dict[str, list[str]],
    complaint_to_icd: dict[str, list[str]],
    max_candidates: int = 20,
) -> list[str]:
    ranked: list[str] = []
    ranked.extend(complaint_to_icd.get(chief_complaint_text, []))
    ranked.extend(medication_to_icd.get(medication_text, []))
    seen: set[str] = set()
    unique = [code for code in ranked if not (code in seen or seen.add(code))]
    return unique[:max_candidates]


def prepare_reranker_pairs(
    frame: pd.DataFrame,
    medication_to_icd: dict[str, list[str]],
    complaint_to_icd: dict[str, list[str]],
    code_to_description: dict[str, str],
    max_candidates: int = 20,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, record in frame.iterrows():
        query_text = format_model_input(record)
        true_code = str(record["icd_10_code"])
        candidates = generate_candidate_codes(
            medication_text=str(record.get("medication_text", "")),
            chief_complaint_text=str(record.get("chief_complaint_text", "")),
            medication_to_icd=medication_to_icd,
            complaint_to_icd=complaint_to_icd,
            max_candidates=max_candidates,
        )
        if true_code not in candidates:
            candidates = [true_code, *candidates][:max_candidates]
        for rank, code in enumerate(candidates, start=1):
            rows.append(
                {
                    "sample_id": str(record["sample_id"]),
                    "source": str(record["source"]),
                    "split": str(record["split"]),
                    "query_text": query_text,
                    "candidate_code": code,
                    "candidate_description": code_to_description.get(code, ""),
                    "label": int(code == true_code),
                    "candidate_rank": rank,
                    "true_code": true_code,
                }
            )
    return pd.DataFrame(rows)


def build_reranker_artifacts(
    processed_dir: Path,
    output_dir: Path,
    max_candidates: int = 20,
) -> dict[str, object]:
    unified = pd.read_parquet(processed_dir / "v2_unified_dataset.parquet")
    indices = build_candidate_indices(unified)
    code_to_description = build_code_description_lookup(unified)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}
    for split_name in ("train", "valid", "test"):
        strong_path = processed_dir / f"v2_strong_{split_name}.parquet"
        weak_path = processed_dir / f"v2_weak_{split_name}.parquet"
        frames = [pd.read_parquet(path) for path in (strong_path, weak_path) if path.exists()]
        split_frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        reranker_frame = prepare_reranker_pairs(
            split_frame,
            medication_to_icd=indices["medication_to_icd"],
            complaint_to_icd=indices["complaint_to_icd"],
            code_to_description=code_to_description,
            max_candidates=max_candidates,
        )
        reranker_frame.to_parquet(output_dir / f"{split_name}.parquet", index=False)
        summary[split_name] = {
            "rows": int(len(reranker_frame)),
            "positive_rows": int(reranker_frame["label"].sum()) if len(reranker_frame) else 0,
            "unique_queries": int(reranker_frame["sample_id"].nunique()) if len(reranker_frame) else 0,
        }
    return summary
