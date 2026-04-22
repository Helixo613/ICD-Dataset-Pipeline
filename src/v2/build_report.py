from __future__ import annotations

from pathlib import Path

import pandas as pd


def _safe_read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _group_keys(frame: pd.DataFrame) -> set[tuple[str, str]]:
    if frame.empty or "medication_text" not in frame or "icd_10_code" not in frame:
        return set()
    subset = frame[["medication_text", "icd_10_code"]].drop_duplicates()
    return set(map(tuple, subset.to_records(index=False)))


def build_v2_report(base_dir: Path) -> dict[str, object]:
    unified = _safe_read(base_dir / "v2_unified_dataset.parquet")
    strong_train = _safe_read(base_dir / "v2_strong_train.parquet")
    strong_valid = _safe_read(base_dir / "v2_strong_valid.parquet")
    strong_test = _safe_read(base_dir / "v2_strong_test.parquet")
    weak_train = _safe_read(base_dir / "v2_weak_train.parquet")
    weak_valid = _safe_read(base_dir / "v2_weak_valid.parquet")
    weak_test = _safe_read(base_dir / "v2_weak_test.parquet")

    train_keys = _group_keys(strong_train) | _group_keys(weak_train)
    valid_keys = _group_keys(strong_valid) | _group_keys(weak_valid)
    test_keys = _group_keys(strong_test) | _group_keys(weak_test)
    split_leakage = {
        "train_valid_overlap": len(train_keys & valid_keys),
        "train_test_overlap": len(train_keys & test_keys),
        "valid_test_overlap": len(valid_keys & test_keys),
    }

    interim_dir = base_dir / "interim"
    reject_counts = {}
    for name in ("uci_rejects.parquet", "faers_rejects.parquet"):
        path = interim_dir / name
        reject_counts[name.replace(".parquet", "")] = len(_safe_read(path))

    return {
        "row_counts": {
            "unified": len(unified),
            "strong_train": len(strong_train),
            "strong_valid": len(strong_valid),
            "strong_test": len(strong_test),
            "weak_train": len(weak_train),
            "weak_valid": len(weak_valid),
            "weak_test": len(weak_test),
        },
        "source_breakdown": unified["source"].value_counts().to_dict() if "source" in unified else {},
        "label_breakdown": unified["supervision_type"].value_counts().to_dict() if "supervision_type" in unified else {},
        "reject_breakdown": reject_counts,
        "split_leakage": split_leakage,
    }
