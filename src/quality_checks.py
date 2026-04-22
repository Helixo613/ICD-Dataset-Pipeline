from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

import pandas as pd


def summarize_source_readiness(raw_dir: Path) -> dict[str, dict[str, object]]:
    expectations = {
        "nhanes": ["*.xpt"],
        "uci": ["*.csv", "*.tsv"],
        "faers": ["drug*.txt", "indi*.txt"],
        "icd10": ["icd10cm-codes*.txt"],
    }
    summary: dict[str, dict[str, object]] = {}
    for source, patterns in expectations.items():
        source_dir = raw_dir / source
        files: list[str] = []
        if source_dir.exists():
            for path in sorted(source_dir.rglob("*")):
                if not path.is_file():
                    continue
                lower_name = path.name.lower()
                if any(fnmatch(lower_name, pattern.lower()) for pattern in patterns):
                    files.append(str(path.relative_to(raw_dir)))
        if source == "icd10":
            files = [path for path in files if "addenda" not in path.lower()]
        summary[source] = {
            "present": bool(files),
            "file_count": len(files),
            "files": files,
        }
    return summary


def summarize_dataset(frame: pd.DataFrame) -> dict[str, int]:
    summary = {
        "rows": int(len(frame)),
        "unique_icd_codes": int(frame["icd_10_code"].nunique()) if "icd_10_code" in frame else 0,
        "unique_medications": int(frame["medication_text"].nunique()) if "medication_text" in frame else 0,
    }
    if "supervision_type" in frame:
        supervision_counts = frame["supervision_type"].value_counts()
        summary["strong_rows"] = int(supervision_counts.get("strong", 0))
        summary["weak_rows"] = int(supervision_counts.get("weak", 0))
    if "split" in frame:
        split_counts = frame["split"].value_counts()
        summary["train_rows"] = int(split_counts.get("train", 0))
        summary["valid_rows"] = int(split_counts.get("valid", 0))
        summary["test_rows"] = int(split_counts.get("test", 0))
    return summary
