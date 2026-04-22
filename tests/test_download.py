from pathlib import Path
import zipfile

from src.download import build_download_targets, extract_supported_archive, find_matching_files


def test_build_download_targets_includes_all_sources():
    targets = build_download_targets()
    target_names = {target["name"] for target in targets}
    assert {"nhanes", "uci", "faers", "icd10"} <= target_names


def test_extract_supported_archive_unzips_zip_files(tmp_path: Path):
    archive_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/file.txt", "hello")

    extracted = extract_supported_archive(archive_path)

    assert any(path.name == "file.txt" for path in extracted)


def test_find_matching_files_searches_recursively_and_case_insensitively(tmp_path: Path):
    nested = tmp_path / "outer" / "inner"
    nested.mkdir(parents=True)
    target = nested / "Drug24Q1.TXT"
    target.write_text("hello", encoding="utf-8")

    matches = find_matching_files(tmp_path, "drug*.txt")

    assert target in matches
