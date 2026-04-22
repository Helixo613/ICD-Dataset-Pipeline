from src.normalize import (
    NlmIcdMapper,
    normalize_complaint,
    normalize_icd_code,
    normalize_medication_fallback,
    SqliteKeyValueCache,
)


def test_normalize_complaint_collapses_spaces():
    assert normalize_complaint("  chest   pain  ") == "chest pain"


def test_normalize_icd_code_uppercases_and_trims():
    assert normalize_icd_code(" e11.9 ") == "E11.9"


def test_normalize_medication_fallback_lowercases():
    assert normalize_medication_fallback("METFORMIN HCL 500MG TAB") == "metformin hcl 500mg tab"


def test_nlm_mapper_uses_local_aliases_without_network(tmp_path):
    mapper = NlmIcdMapper(SqliteKeyValueCache(tmp_path / "cache.db"))

    result = mapper.map_text("Depression")

    assert result is not None
    assert result["icd_10_code"] == "F32A"
    assert result["mapping_method"] == "local_alias"
