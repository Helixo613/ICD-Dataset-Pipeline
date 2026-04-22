from pathlib import Path

from src.config import DATA_DIR, PROCESSED_DIR, RAW_DIR, build_paths


def test_config_paths_are_under_data_dir():
    assert RAW_DIR.parent == DATA_DIR
    assert PROCESSED_DIR.parent == DATA_DIR


def test_required_directories_can_be_created(tmp_path):
    paths = build_paths(tmp_path)
    for path in paths.values():
        if path.suffix:
            continue
        assert isinstance(path, Path)
