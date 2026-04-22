from __future__ import annotations

import json
from pathlib import Path

from src.baselines.data import load_v1_splits, prepare_v1_split
from src.baselines.train_embeddings import train_embedding_baseline
from src.baselines.train_tfidf import train_tfidf_baseline
from src.baselines.train_transformer import train_transformer_baseline


def run_all_v1_baselines(data_dir: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_v1_splits(data_dir)
    train = prepare_v1_split(bundle.train)
    valid = prepare_v1_split(bundle.valid)

    train_frame = train.frame[["model_text", "label_3char"]].rename(
        columns={"model_text": "text", "label_3char": "label"}
    )
    valid_frame = valid.frame[["model_text", "label_3char"]].rename(
        columns={"model_text": "text", "label_3char": "label"}
    )

    summary = {
        "tfidf": train_tfidf_baseline(train_frame, valid_frame, output_dir / "tfidf"),
        "embeddings": train_embedding_baseline(train_frame, valid_frame, output_dir / "embeddings"),
        "transformer": train_transformer_baseline(train_frame, valid_frame, output_dir / "transformer"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
