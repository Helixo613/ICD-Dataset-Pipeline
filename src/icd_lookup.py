from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_icd_reference_text(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        code, description = line.split(maxsplit=1)
        mapping[code.strip().upper()] = description.strip()
    return mapping


def load_icd_reference_file(path: Path) -> dict[str, str]:
    return load_icd_reference_text(path.read_text(encoding="utf-8"))


def icd_reference_frame(mapping: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"icd_10_code": code, "icd_10_description": description} for code, description in mapping.items()]
    ).sort_values("icd_10_code", ignore_index=True)


def is_valid_icd_code(code: str, mapping: dict[str, str]) -> bool:
    return code.strip().upper() in mapping


def get_icd_description(code: str, mapping: dict[str, str]) -> str | None:
    return mapping.get(code.strip().upper())


def attach_icd_descriptions(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["icd_10_code"] = enriched["icd_10_code"].str.upper()
    enriched = enriched.loc[enriched["icd_10_code"].isin(mapping)].copy()
    enriched["icd_10_description"] = enriched["icd_10_code"].map(mapping)
    return enriched.reset_index(drop=True)
