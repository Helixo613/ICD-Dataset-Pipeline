from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from src.normalize import normalize_complaint, normalize_medication_fallback


Mapper = Callable[[str], dict[str, object] | None]
HIGH_CONFIDENCE = 0.90


def split_uci_rows(
    frame: pd.DataFrame,
    mapper: Mapper,
    source_name: str = "uci",
    medication_normalizer=normalize_medication_fallback,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    mapping_cache: dict[str, dict[str, object] | None] = {}
    medication_cache: dict[str, str] = {}
    for index, record in frame.iterrows():
        raw_condition = str(record.get("condition", "")).strip()
        raw_medication = str(record.get("drugName", "")).strip()
        if not raw_condition or not raw_medication:
            continue
        normalized_condition = normalize_complaint(raw_condition)
        if raw_medication not in medication_cache:
            medication_cache[raw_medication] = medication_normalizer(raw_medication)
        normalized_medication = medication_cache[raw_medication]
        if normalized_condition not in mapping_cache:
            mapping_cache[normalized_condition] = mapper(normalized_condition)
        mapped = mapping_cache[normalized_condition]
        if mapped is None:
            rejected.append(
                {
                    "source": source_name,
                    "source_record_id": str(index),
                    "raw_medication_text": raw_medication,
                    "raw_condition_text": raw_condition,
                    "chief_complaint_text": normalized_condition,
                    "rejection_reason": "no_mapping",
                }
            )
            continue
        confidence = float(mapped["mapping_confidence"])
        if confidence < HIGH_CONFIDENCE:
            rejected.append(
                {
                    "source": source_name,
                    "source_record_id": str(index),
                    "raw_medication_text": raw_medication,
                    "raw_condition_text": raw_condition,
                    "chief_complaint_text": normalized_condition,
                    "rejection_reason": "low_mapping_confidence",
                    "mapping_confidence": confidence,
                }
            )
            continue
        accepted.append(
            {
                "sample_id": f"{source_name}_{index}",
                "source": source_name,
                "source_record_id": str(index),
                "medication_text": normalized_medication,
                "raw_medication_text": raw_medication,
                "chief_complaint_text": normalized_condition,
                "raw_condition_text": raw_condition,
                "duration_days": None,
                "icd_10_code": str(mapped["icd_10_code"]),
                "icd_10_description": str(mapped["icd_10_description"]),
                "label_quality": "weak",
                "supervision_type": "weak",
                "mapping_method": str(mapped["mapping_method"]),
                "mapping_confidence": confidence,
            }
        )
    return accepted, rejected


def map_uci_rows(
    frame: pd.DataFrame,
    mapper: Mapper,
    source_name: str = "uci",
    medication_normalizer=normalize_medication_fallback,
) -> list[dict[str, Any]]:
    accepted, _ = split_uci_rows(
        frame,
        mapper=mapper,
        source_name=source_name,
        medication_normalizer=medication_normalizer,
    )
    return accepted


def load_uci_file(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_csv(path, sep="\t")
