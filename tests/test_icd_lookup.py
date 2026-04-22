from src.icd_lookup import load_icd_reference_text


def test_load_icd_reference_parses_code_and_description():
    mapping = load_icd_reference_text(
        "A00 Cholera\nB00 Herpesviral [herpes simplex] infections\n"
    )
    assert mapping["A00"] == "Cholera"
    assert mapping["B00"] == "Herpesviral [herpes simplex] infections"
