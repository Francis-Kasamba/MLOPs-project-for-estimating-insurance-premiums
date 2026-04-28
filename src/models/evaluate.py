from typing import Dict

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def evaluate_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
    """Compute common regression metrics on a fitted model."""
    predictions = model.predict(features)
    return {
        "mae": float(mean_absolute_error(target, predictions)),
        "mse": float(mean_squared_error(target, predictions)),
        "rmse": float(mean_squared_error(target, predictions) ** 0.5),
        "r2": float(r2_score(target, predictions)),
    }
