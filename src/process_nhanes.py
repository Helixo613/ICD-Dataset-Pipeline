from __future__ import annotations

from typing import Any

import pandas as pd
import pyreadstat

from src.normalize import normalize_complaint, normalize_icd_code, normalize_medication_fallback


def expand_nhanes_rows(
    frame: pd.DataFrame,
    cycle: str,
    medication_normalizer=normalize_medication_fallback,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    medication_cache: dict[str, str] = {}
    for _, record in frame.iterrows():
        raw_medication = str(record.get("RXDDRUG", "")).strip()
        if not raw_medication:
            continue
        if raw_medication not in medication_cache:
            medication_cache[raw_medication] = medication_normalizer(raw_medication)
        normalized_medication = medication_cache[raw_medication]
        for index in (1, 2, 3):
            code = record.get(f"RXDRSC{index}")
            description = record.get(f"RXDRSD{index}")
            if pd.isna(code) or not str(code).strip():
                continue
            rows.append(
                {
                    "sample_id": f"nhanes_{cycle}_{record.get('SEQN')}_{index}",
                    "source": "nhanes",
                    "source_record_id": str(record.get("SEQN")),
                    "medication_text": normalized_medication,
                    "raw_medication_text": raw_medication,
                    "chief_complaint_text": normalize_complaint(str(description or "")),
                    "raw_condition_text": str(description or ""),
                    "duration_days": None if pd.isna(record.get("RXDDAYS")) else int(record.get("RXDDAYS")),
                    "icd_10_code": normalize_icd_code(str(code)),
                    "icd_10_description": str(description or "").strip(),
                    "label_quality": "high_trust",
                    "supervision_type": "strong",
                    "mapping_method": "direct",
                    "mapping_confidence": 1.0,
                }
            )
    return rows


def load_nhanes_file(path: str) -> pd.DataFrame:
    try:
        frame, _ = pyreadstat.read_xport(path)
    except UnicodeDecodeError:
        frame, _ = pyreadstat.read_xport(path, encoding="latin1")
    return frame
