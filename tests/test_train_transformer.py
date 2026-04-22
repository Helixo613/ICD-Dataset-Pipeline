import pandas as pd

from src.baselines.train_transformer import encode_labels, train_transformer_baseline


def test_encode_labels_is_stable():
    mapping = encode_labels(["E11", "I10", "E11"])
    assert mapping["label_to_id"]["E11"] != mapping["label_to_id"]["I10"]
    assert mapping["id_to_label"][mapping["label_to_id"]["E11"]] == "E11"


def test_train_transformer_baseline_supports_dry_run(tmp_path):
    train = pd.DataFrame(
        {
            "text": [
                "medication: metformin | complaint: diabetes | duration_days: 30",
                "medication: lisinopril | complaint: hypertension | duration_days: 90",
            ],
            "label": ["E11", "I10"],
        }
    )
    valid = train.copy()
    result = train_transformer_baseline(train, valid, output_dir=tmp_path, dry_run=True)
    assert "metrics" in result
    assert "model_path" in result
