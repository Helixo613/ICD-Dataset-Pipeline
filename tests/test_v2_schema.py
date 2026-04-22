from src.v2.schema import V2_REQUIRED_COLUMNS


def test_v2_required_columns_define_the_dataset_contract():
    assert "medication_text" in V2_REQUIRED_COLUMNS
    assert "icd_10_code" in V2_REQUIRED_COLUMNS
    assert "supervision_type" in V2_REQUIRED_COLUMNS
    assert "mapping_confidence" in V2_REQUIRED_COLUMNS
