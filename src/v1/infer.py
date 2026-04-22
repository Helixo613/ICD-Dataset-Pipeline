from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.baselines.data import format_model_input


def predict_with_tfidf_model(model_path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(model_path)
    texts = frame.apply(format_model_input, axis=1)
    labels = model.predict(texts)
    return pd.DataFrame({"pred_label": labels})
