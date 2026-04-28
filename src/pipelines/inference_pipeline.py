from pathlib import Path
from typing import Any

import pandas as pd

from src.models.predict import load_model, predict


def run_inference_pipeline(
    records: list[dict[str, Any]],
    model_path: str | Path = "models/premium_model.joblib",
) -> list[float]:
    """Load a model and return predictions for input records."""
    model = load_model(model_path)
    features = pd.DataFrame(records)
    predictions = predict(model, features)
    return [float(value) for value in predictions]
