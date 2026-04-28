from typing import Iterable

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.features.preprocessing import create_preprocessor


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
    random_state: int = 42,
) -> Pipeline:
    """Train and return a preprocessing + regression pipeline."""
    preprocessor = create_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(features, target)
    return model
