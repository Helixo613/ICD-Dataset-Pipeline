from __future__ import annotations

from pathlib import Path

import pandas as pd


def assign_group_splits(
    frame: pd.DataFrame,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    assigned = frame.copy()
    group_frame = (
        assigned[["medication_text", "icd_10_code"]]
        .drop_duplicates()
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    total = len(group_frame)
    train_cut = int(total * train_ratio)
    valid_cut = train_cut + int(total * valid_ratio)
    labels = []
    for index in range(total):
        if index < train_cut:
            labels.append("train")
        elif index < valid_cut:
            labels.append("valid")
        else:
            labels.append("test")
    group_frame["split"] = labels
    return assigned.merge(group_frame, on=["medication_text", "icd_10_code"], how="left")


def write_split_artifacts(frame: pd.DataFrame, output_dir: Path) -> None:
    write_split_artifacts_with_prefix(frame, output_dir, prefix="")


def write_split_artifacts_with_prefix(frame: pd.DataFrame, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix_value = f"{prefix}_" if prefix else ""
    for supervision_type in ("strong", "weak"):
        filtered = frame.loc[frame["supervision_type"] == supervision_type]
        prefix = "strong" if supervision_type == "strong" else "weak"
        for split_name in ("train", "valid", "test"):
            split_frame = filtered.loc[filtered["split"] == split_name]
            split_frame.to_parquet(
                output_dir / f"{prefix_value}{prefix}_{split_name}.parquet", index=False
            )
