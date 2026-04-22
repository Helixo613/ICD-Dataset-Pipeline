from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def encode_labels(labels: list[str]) -> dict[str, dict]:
    unique = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return {"label_to_id": label_to_id, "id_to_label": id_to_label}


def train_transformer_baseline(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = encode_labels(train["label"].tolist())
    model_path = output_dir / "transformer_model"
    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "valid_predictions.csv"

    if dry_run:
        metrics = {"accuracy": 0.0, "macro_f1": 0.0, "mode": "dry_run"}
        model_path.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "text": valid["text"],
                "true_label": valid["label"],
                "pred_label": valid["label"],
            }
        ).to_csv(predictions_path, index=False)
        return {
            "metrics": metrics,
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "predictions_path": str(predictions_path),
            "label_mapping": mapping,
        }

    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    import numpy as np
    from src.baselines.evaluate import compute_classification_metrics

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(mapping["label_to_id"]),
        id2label=mapping["id_to_label"],
        label2id=mapping["label_to_id"],
    )

    def to_dataset(frame: pd.DataFrame) -> Dataset:
        encoded_labels = [mapping["label_to_id"][label] for label in frame["label"].tolist()]
        ds = Dataset.from_dict({"text": frame["text"].tolist(), "label": encoded_labels})
        return ds.map(lambda batch: tokenizer(batch["text"], truncation=True), batched=True)

    train_ds = to_dataset(train)
    valid_ds = to_dataset(valid)
    args = TrainingArguments(
        output_dir=str(output_dir / "hf_output"),
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_strategy="no",
        save_strategy="no",
        report_to=[],
        eval_strategy="epoch",
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()
    pred = trainer.predict(valid_ds)
    pred_ids = np.argmax(pred.predictions, axis=1)
    valid_pred = [mapping["id_to_label"][int(idx)] for idx in pred_ids]
    metrics = compute_classification_metrics(
        y_true=valid["label"].tolist(),
        y_pred=valid_pred,
        labels=sorted(train["label"].unique()),
    )
    trainer.save_model(str(model_path))
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "text": valid["text"],
            "true_label": valid["label"],
            "pred_label": valid_pred,
        }
    ).to_csv(predictions_path, index=False)
    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "label_mapping": mapping,
    }
