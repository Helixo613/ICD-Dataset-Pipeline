from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import ICD10_URL, INTERIM_DIR, NLM_ICD_CACHE_PATH, PROCESSED_DIR, RAW_DIR, RXNORM_CACHE_PATH
from src.download import build_download_targets, download_file, ensure_raw_directories, extract_supported_archive, find_matching_files
from src.icd_lookup import attach_icd_descriptions
from src.merge import apply_per_code_cap, merge_rows
from src.normalize import (
    NlmIcdMapper,
    RxNormNormalizer,
    SqliteKeyValueCache,
    map_local_alias_text,
    normalize_medication_fallback,
)
from src.process_faers import load_faers_table, split_faers_rows, split_faers_rows_from_paths
from src.process_nhanes import expand_nhanes_rows, load_nhanes_file
from src.process_uci import load_uci_file, split_uci_rows
from src.quality_checks import summarize_dataset, summarize_source_readiness
from src.split import assign_group_splits, write_split_artifacts, write_split_artifacts_with_prefix
from src.v2.contracts import validate_dataset_contract


Mapper = Callable[[str], dict[str, object] | None]
FAERS_MAX_ROWS_PER_CODE = 250
FAERS_MAX_REJECT_ROWS_PER_QUARTER = 10000


def build_dataset_from_frames(
    *,
    nhanes_frames: dict[str, pd.DataFrame],
    uci_frame: pd.DataFrame,
    faers_frames: list[tuple[str, pd.DataFrame, pd.DataFrame]],
    faers_file_pairs: list[tuple[str, Path, Path]] | None = None,
    icd_mapping: dict[str, str],
    output_dir: Path,
    weak_mapper: Mapper,
    medication_normalizer: Callable[[str], str] | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    interim_dir = output_dir / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    medication_normalizer = medication_normalizer or normalize_medication_fallback
    nhanes_rows = [
        row
        for cycle, frame in nhanes_frames.items()
        for row in expand_nhanes_rows(frame, cycle=cycle, medication_normalizer=medication_normalizer)
    ]
    uci_rows, uci_rejects = split_uci_rows(
        uci_frame, mapper=weak_mapper, medication_normalizer=medication_normalizer
    )
    faers_rows: list[dict[str, object]] = []
    faers_rejects: list[dict[str, object]] = []
    for quarter, drug_frame, indi_frame in faers_frames:
        accepted, rejected = split_faers_rows(
            drug_frame,
            indi_frame,
            mapper=weak_mapper,
            quarter=quarter,
            medication_normalizer=medication_normalizer,
        )
        faers_rows.extend(accepted)
        faers_rejects.extend(rejected)
    for quarter, drug_path, indi_path in faers_file_pairs or []:
        accepted, rejected = split_faers_rows_from_paths(
            drug_path,
            indi_path,
            mapper=weak_mapper,
            quarter=quarter,
            medication_normalizer=medication_normalizer,
            max_rows_per_code=FAERS_MAX_ROWS_PER_CODE,
            max_reject_rows=FAERS_MAX_REJECT_ROWS_PER_QUARTER,
        )
        faers_rows.extend(accepted)
        faers_rejects.extend(rejected)

    nhanes_frame = pd.DataFrame(nhanes_rows)
    uci_mapped_frame = pd.DataFrame(uci_rows)
    uci_reject_frame = pd.DataFrame(uci_rejects)
    faers_mapped_frame = pd.DataFrame(faers_rows)
    faers_reject_frame = pd.DataFrame(faers_rejects)
    nhanes_frame.to_parquet(interim_dir / "nhanes.parquet", index=False)
    uci_mapped_frame.to_parquet(interim_dir / "uci.parquet", index=False)
    uci_reject_frame.to_parquet(interim_dir / "uci_rejects.parquet", index=False)
    faers_mapped_frame.to_parquet(interim_dir / "faers.parquet", index=False)
    faers_reject_frame.to_parquet(interim_dir / "faers_rejects.parquet", index=False)

    merged = merge_rows(
        [
            nhanes_frame,
            uci_mapped_frame,
            faers_mapped_frame,
        ]
    )
    merged = attach_icd_descriptions(merged, icd_mapping)
    merged = apply_per_code_cap(merged)
    assigned = assign_group_splits(merged)

    assigned.to_parquet(output_dir / "unified_icd_dataset.parquet", index=False)
    assigned.to_csv(output_dir / "unified_icd_dataset.csv", index=False)
    write_split_artifacts(assigned, output_dir)

    return {
        "summary": summarize_dataset(assigned),
        "rows": assigned,
    }


def _find_faers_file_pairs(raw_dir: Path) -> list[tuple[str, Path, Path]]:
    faers_pairs: list[tuple[str, Path, Path]] = []
    for drug_path in find_matching_files(raw_dir / "faers", "drug*.txt"):
        suffix = drug_path.stem[4:]
        indi_candidates = [
            path
            for path in find_matching_files(raw_dir / "faers", "indi*.txt")
            if path.stem[4:].lower() == suffix.lower()
        ]
        if indi_candidates:
            faers_pairs.append((suffix, drug_path, indi_candidates[0]))
    return faers_pairs


def _load_disk_sources(
    raw_dir: Path,
    *,
    include_nhanes: bool = True,
    include_uci: bool = True,
    include_faers_frames: bool = True,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[tuple[str, pd.DataFrame, pd.DataFrame]], dict[str, str]]:
    nhanes_frames: dict[str, pd.DataFrame] = {}
    if include_nhanes:
        for path in find_matching_files(raw_dir / "nhanes", "*.xpt"):
            nhanes_frames[path.stem] = load_nhanes_file(str(path))

    uci_parts = []
    if include_uci:
        uci_parts = [
            load_uci_file(str(path))
            for path in find_matching_files(raw_dir / "uci", "*.csv")
            + find_matching_files(raw_dir / "uci", "*.tsv")
        ]
    uci_frame = pd.concat(uci_parts, ignore_index=True) if uci_parts else pd.DataFrame()

    faers_frames: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    if include_faers_frames:
        for suffix, drug_path, indi_path in _find_faers_file_pairs(raw_dir):
            faers_frames.append(
                (
                    suffix,
                    load_faers_table(str(drug_path)),
                    load_faers_table(str(indi_path)),
                )
            )

    icd_files = find_matching_files(raw_dir / "icd10", "icd10cm-codes*.txt")
    icd_files = [path for path in icd_files if "addenda" not in path.name.lower()]
    if not icd_files:
        raise FileNotFoundError("No ICD-10 reference file found under data/raw/icd10")
    preferred_file = sorted(icd_files, key=lambda path: ("2026" not in path.name, path.name))[0]
    icd_mapping = {
        line.split(maxsplit=1)[0].upper(): line.split(maxsplit=1)[1].strip()
        for line in preferred_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and len(line.split(maxsplit=1)) == 2
    }
    return nhanes_frames, uci_frame, faers_frames, icd_mapping


def build_dataset_from_disk(
    *,
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DIR,
    output_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    interim_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    nhanes_frames, uci_frame, faers_frames, icd_mapping = _load_disk_sources(raw_dir)

    mapper = NlmIcdMapper(SqliteKeyValueCache(NLM_ICD_CACHE_PATH)).map_text
    return build_dataset_from_frames(
        nhanes_frames=nhanes_frames,
        uci_frame=uci_frame,
        faers_frames=faers_frames,
        icd_mapping=icd_mapping,
        output_dir=output_dir,
        weak_mapper=mapper,
        medication_normalizer=normalize_medication_fallback,
        faers_file_pairs=None,
    )


def build_v2_dataset(
    *,
    raw_dir: Path = RAW_DIR,
    output_dir: Path = PROCESSED_DIR,
    sources: tuple[str, ...] | None = None,
    strong_only: bool = False,
    local_weak_only: bool = False,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = set(sources or ("nhanes", "uci", "faers"))
    selected_nhanes = "nhanes" in selected
    selected_uci = (not strong_only) and ("uci" in selected)
    nhanes_frames, uci_frame, faers_frames, icd_mapping = _load_disk_sources(
        raw_dir,
        include_nhanes=selected_nhanes,
        include_uci=selected_uci,
        include_faers_frames=False,
    )
    faers_file_pairs = _find_faers_file_pairs(raw_dir)
    if strong_only or "faers" not in selected:
        faers_file_pairs = []
    mapper = map_local_alias_text if local_weak_only else NlmIcdMapper(SqliteKeyValueCache(NLM_ICD_CACHE_PATH)).map_text
    result = build_dataset_from_frames(
        nhanes_frames=nhanes_frames,
        uci_frame=uci_frame,
        faers_frames=faers_frames,
        faers_file_pairs=faers_file_pairs,
        icd_mapping=icd_mapping,
        output_dir=output_dir,
        weak_mapper=mapper,
        medication_normalizer=normalize_medication_fallback,
    )
    assigned = result["rows"]
    assigned.to_parquet(output_dir / "v2_unified_dataset.parquet", index=False)
    write_split_artifacts_with_prefix(assigned, output_dir, prefix="v2")
    validate_dataset_contract(output_dir)
    return {
        "summary": summarize_dataset(assigned),
        "source_readiness": summarize_source_readiness(raw_dir),
    }


def audit_v2_dataset(output_dir: Path = PROCESSED_DIR) -> dict[str, object]:
    from src.v2.build_report import build_v2_report

    return build_v2_report(output_dir)


def download_raw_sources(raw_dir: Path = RAW_DIR) -> list[Path]:
    ensure_raw_directories(raw_dir)
    downloaded: list[Path] = []
    for target in build_download_targets():
        if target["name"] == "nhanes":
            destination = raw_dir / "nhanes" / Path(target["url"]).name
        elif target["name"] == "uci":
            destination = raw_dir / "uci" / Path(target["url"]).name
        elif target["name"] == "faers":
            destination = raw_dir / "faers" / Path(target["url"]).name
        else:
            destination = raw_dir / "icd10" / Path(target["url"]).name
        downloaded_path = download_file(target["url"], destination)
        downloaded.append(downloaded_path)
        downloaded.extend(extract_supported_archive(downloaded_path))
    return downloaded
