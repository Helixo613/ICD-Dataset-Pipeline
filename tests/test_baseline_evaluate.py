from src.baselines.evaluate import compute_classification_metrics


def test_compute_classification_metrics_returns_accuracy_and_macro_f1():
    metrics = compute_classification_metrics(
        y_true=["E11", "I10", "E11"],
        y_pred=["E11", "I10", "I10"],
        labels=["E11", "I10"],
    )
    assert "accuracy" in metrics
    assert "macro_f1" in metrics

