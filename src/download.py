from __future__ import annotations

from pathlib import Path
import zipfile
from fnmatch import fnmatch

import requests

from src.config import FAERS_YEARS, ICD10_URL, NHANES_URLS, RAW_DIR, UCI_URL


def build_download_targets() -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for cycle, url in NHANES_URLS.items():
        targets.append({"name": "nhanes", "label": cycle, "url": url})
    targets.append({"name": "uci", "label": "drugscom", "url": UCI_URL})
    for year in FAERS_YEARS:
        for quarter in range(1, 5):
            targets.append(
                {
                    "name": "faers",
                    "label": f"{year}Q{quarter}",
                    "url": f"https://ftp.fda.gov/MedWatch/Safety_Alerts/AdverseEvents/FAERS/ASCII/faers_ascii_{year}Q{quarter}.zip",
                }
            )
    targets.append({"name": "icd10", "label": "2025-april-1", "url": ICD10_URL})
    return targets


def ensure_raw_directories(base_dir: Path = RAW_DIR) -> None:
    for folder in ("nhanes", "uci", "faers", "icd10"):
        (base_dir / folder).mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def extract_supported_archive(path: Path) -> list[Path]:
    if path.suffix.lower() != ".zip":
        return [path]
    extracted_paths: list[Path] = []
    with zipfile.ZipFile(path) as archive:
        archive.extractall(path.parent)
        for member in archive.namelist():
            extracted_paths.append(path.parent / member)
    return extracted_paths


def find_matching_files(base_dir: Path, pattern: str) -> list[Path]:
    lowered_pattern = pattern.lower()
    matches: list[Path] = []
    for path in base_dir.rglob("*"):
        if not path.is_file():
            continue
        if fnmatch(path.name.lower(), lowered_pattern):
            matches.append(path)
    return sorted(matches)
