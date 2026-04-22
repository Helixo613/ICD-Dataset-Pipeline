from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.normalize import normalize_complaint, normalize_medication_fallback


Mapper = Callable[[str], dict[str, object] | None]
HIGH_CONFIDENCE = 0.90


def split_faers_rows(
    drug_frame: pd.DataFrame,
    indi_frame: pd.DataFrame,
    mapper: Mapper,
    quarter: str,
    medication_normalizer=normalize_medication_fallback,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    merged = drug_frame.merge(
        indi_frame,
        left_on=["primaryid", "drug_seq"],
        right_on=["primaryid", "indi_drug_seq"],
        how="inner",
    )
    if merged.empty:
        return [], []

    merged = merged.loc[:, ["primaryid", "drug_seq", "drugname", "indi_pt"]].copy()
    merged["raw_medication_text"] = merged["drugname"].astype(str).str.strip()
    merged["raw_condition_text"] = merged["indi_pt"].astype(str).str.strip()
    merged = merged.loc[
        (merged["raw_medication_text"] != "") & (merged["raw_condition_text"] != "")
    ].copy()
    if merged.empty:
        return [], []

    medication_map = {
        raw: medication_normalizer(raw)
        for raw in merged["raw_medication_text"].drop_duplicates().tolist()
    }
    merged["medication_text"] = merged["raw_medication_text"].map(medication_map)
    merged["chief_complaint_text"] = merged["raw_condition_text"].map(normalize_complaint)

    condition_map = {
        normalized: mapper(normalized)
        for normalized in merged["chief_complaint_text"].drop_duplicates().tolist()
    }
    mapping_frame = pd.DataFrame(
        [
            {
                "chief_complaint_text": normalized,
                "icd_10_code": None if mapped is None else str(mapped["icd_10_code"]),
                "icd_10_description": None
                if mapped is None
                else str(mapped["icd_10_description"]),
                "mapping_method": None if mapped is None else str(mapped["mapping_method"]),
                "mapping_confidence": None
                if mapped is None
                else float(mapped["mapping_confidence"]),
            }
            for normalized, mapped in condition_map.items()
        ]
    )
    merged = merged.merge(mapping_frame, on="chief_complaint_text", how="left")
    merged["source_record_id"] = (
        merged["primaryid"].astype(str) + ":" + merged["drug_seq"].astype(str)
    )

    accepted_frame = merged.loc[
        merged["mapping_confidence"].fillna(0.0) >= HIGH_CONFIDENCE
    ].copy()
    accepted_frame = accepted_frame.reset_index(drop=True)
    accepted_frame["sample_id"] = accepted_frame.index.map(
        lambda index: f"faers_{quarter}_{accepted_frame.at[index, 'primaryid']}_{accepted_frame.at[index, 'drug_seq']}_{index}"
    )
    accepted_frame["source"] = "faers"
    accepted_frame["duration_days"] = None
    accepted_frame["label_quality"] = "weak"
    accepted_frame["supervision_type"] = "weak"

    rejected_frame = merged.loc[merged["mapping_confidence"].isna()].copy()
    rejected_frame["source"] = "faers"
    rejected_frame["rejection_reason"] = "no_mapping"
    low_confidence_frame = merged.loc[
        merged["mapping_confidence"].notna()
        & (merged["mapping_confidence"] < HIGH_CONFIDENCE)
    ].copy()
    low_confidence_frame["source"] = "faers"
    low_confidence_frame["rejection_reason"] = "low_mapping_confidence"
    rejected_frame = pd.concat([rejected_frame, low_confidence_frame], ignore_index=True)

    accepted = accepted_frame[
        [
            "sample_id",
            "source",
            "source_record_id",
            "medication_text",
            "raw_medication_text",
            "chief_complaint_text",
            "raw_condition_text",
            "duration_days",
            "icd_10_code",
            "icd_10_description",
            "label_quality",
            "supervision_type",
            "mapping_method",
            "mapping_confidence",
        ]
    ].to_dict(orient="records")
    rejected_cols = [
        "source",
        "source_record_id",
        "raw_medication_text",
        "raw_condition_text",
        "chief_complaint_text",
        "rejection_reason",
    ]
    if "mapping_confidence" in rejected_frame.columns:
        rejected_cols.append("mapping_confidence")
    rejected = rejected_frame[rejected_cols].to_dict(orient="records")
    return accepted, rejected


def map_faers_rows(
    drug_frame: pd.DataFrame,
    indi_frame: pd.DataFrame,
    mapper: Mapper,
    quarter: str,
    medication_normalizer=normalize_medication_fallback,
) -> list[dict[str, Any]]:
    accepted, _ = split_faers_rows(
        drug_frame,
        indi_frame,
        mapper=mapper,
        quarter=quarter,
        medication_normalizer=medication_normalizer,
    )
    return accepted


def load_faers_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="$", engine="python")


def split_faers_rows_from_paths(
    drug_path: Path,
    indi_path: Path,
    mapper: Mapper,
    quarter: str,
    medication_normalizer=normalize_medication_fallback,
    max_rows_per_code: int | None = None,
    max_reject_rows: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    drug_frame = pd.read_csv(
        drug_path,
        sep="$",
        engine="python",
        usecols=["primaryid", "drug_seq", "drugname"],
    )
    indi_frame = pd.read_csv(
        indi_path,
        sep="$",
        engine="python",
        usecols=["primaryid", "indi_drug_seq", "indi_pt"],
    )
    accepted, rejected = split_faers_rows(
        drug_frame,
        indi_frame,
        mapper=mapper,
        quarter=quarter,
        medication_normalizer=medication_normalizer,
    )
    if max_rows_per_code is not None and accepted:
        accepted_frame = pd.DataFrame(accepted)
        accepted = (
            accepted_frame.groupby("icd_10_code", sort=False, group_keys=False)
            .head(max_rows_per_code)
            .to_dict(orient="records")
        )
    if max_reject_rows is not None and len(rejected) > max_reject_rows:
        rejected = rejected[:max_reject_rows]
    return accepted, rejected
