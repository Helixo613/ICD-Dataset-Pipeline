from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class PreparedSplit:
    frame: pd.DataFrame
    texts: list[str]
    labels: list[str]


@dataclass
class V1SplitBundle:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def icd_to_category(code: str) -> str:
    return code.strip().upper().split(".", 1)[0][:3]


def format_model_input(row: pd.Series) -> str:
    duration = row.get("duration_days")
    duration_text = "unknown" if pd.isna(duration) else str(int(duration))
    return (
        f"medication: {row.get('medication_text', '')} | "
        f"complaint: {row.get('chief_complaint_text', '')} | "
        f"duration_days: {duration_text}"
    )


def prepare_v1_split(frame: pd.DataFrame) -> PreparedSplit:
    texts = [format_model_input(row) for _, row in frame.iterrows()]
    labels = [icd_to_category(code) for code in frame["icd_10_code"].tolist()]
    prepared = frame.copy()
    prepared["label_3char"] = labels
    prepared["model_text"] = texts
    return PreparedSplit(frame=prepared, texts=texts, labels=labels)


def load_v1_splits(base_dir: Path) -> V1SplitBundle:
    return V1SplitBundle(
        train=pd.read_parquet(base_dir / "strong_train.parquet"),
        valid=pd.read_parquet(base_dir / "strong_valid.parquet"),
        test=pd.read_parquet(base_dir / "strong_test.parquet"),
    )
