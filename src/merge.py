from __future__ import annotations

from typing import Iterable

import pandas as pd


QUALITY_ORDER = {"high_trust": 0, "weak": 1}


def merge_rows(frames: Iterable[pd.DataFrame], min_confidence: float = 0.90) -> pd.DataFrame:
    merged = pd.concat(list(frames), ignore_index=True)
    if "mapping_confidence" in merged.columns and "label_quality" in merged.columns:
        mask = (merged["label_quality"] == "high_trust") | (
            merged["mapping_confidence"] >= min_confidence
        )
        merged = merged.loc[mask].copy()
    dedup_cols = ["medication_text", "chief_complaint_text", "duration_days", "icd_10_code"]
    return merged.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)


def apply_per_code_cap(
    frame: pd.DataFrame, max_rows_per_code: int = 500, random_state: int = 42
) -> pd.DataFrame:
    capped_groups: list[pd.DataFrame] = []
    for _, group in frame.groupby("icd_10_code", sort=False):
        ordered = group.assign(
            _quality_rank=group["label_quality"].map(QUALITY_ORDER).fillna(99)
        ).sort_values(["_quality_rank", "sample_id"], kind="stable")
        if len(ordered) > max_rows_per_code:
            high_trust = ordered.loc[ordered["label_quality"] == "high_trust"]
            weak = ordered.loc[ordered["label_quality"] != "high_trust"]
            if len(high_trust) >= max_rows_per_code:
                ordered = high_trust.head(max_rows_per_code)
            else:
                remaining = max_rows_per_code - len(high_trust)
                sampled_weak = weak.sample(
                    n=min(remaining, len(weak)), random_state=random_state
                )
                ordered = pd.concat([high_trust, sampled_weak], ignore_index=True)
        capped_groups.append(ordered.drop(columns="_quality_rank", errors="ignore"))
    return pd.concat(capped_groups, ignore_index=True)
