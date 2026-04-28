from pathlib import Path

import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline


def load_model(model_path: str | Path) -> Pipeline:
    """Load a serialized model pipeline from disk."""
    return joblib.load(Path(model_path))


def predict(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Run inference using a fitted model pipeline."""
    return model.predict(features)
