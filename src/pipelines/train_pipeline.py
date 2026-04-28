import json
from pathlib import Path
from typing import Iterable

import joblib

from src.data.load_data import load_data
from src.data.split_data import split_data
from src.features.build_features import build_features
from src.models.evaluate import evaluate_model
from src.models.train import train_model
from src.utils.config import default_config
from src.utils.logger import get_logger

NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["gender", "discount_eligibility", "region"]

logger = get_logger(__name__)


def run_training_pipeline(
    root_dir: str | Path = ".",
    numeric_features: Iterable[str] = NUMERIC_FEATURES,
    categorical_features: Iterable[str] = CATEGORICAL_FEATURES,
) -> dict[str, float]:
    """Execute the full training workflow and persist outputs."""
    config = default_config(root_dir)

    logger.info("Loading raw data from %s", config.raw_data_path)
    data = load_data(config.raw_data_path)
    features, target = build_features(data, target_column=config.target_column)

    x_train, x_test, y_train, y_test = split_data(features, target)

    logger.info("Training model")
    model = train_model(
        x_train,
        y_train,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    metrics = evaluate_model(model, x_test, y_test)
    logger.info("Evaluation metrics: %s", metrics)

    config.model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_output_path)

    with config.metrics_output_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    logger.info("Saved model to %s", config.model_output_path)
    logger.info("Saved metrics to %s", config.metrics_output_path)

    return metrics


if __name__ == "__main__":
    run_training_pipeline()
