import pandas as pd

from src.models.train import train_model


NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["gender", "discount_eligibility", "region"]


def _sample_training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "gender": ["female", "male", "female", "male"],
            "bmi": [22.1, 27.3, 31.5, 29.8],
            "children": [0, 1, 2, 3],
            "discount_eligibility": ["no", "yes", "no", "yes"],
            "region": ["northwest", "southeast", "northeast", "southwest"],
            "premium": [110.0, 210.0, 310.0, 410.0],
        }
    )


def test_model_training_returns_fitted_pipeline():
    df = _sample_training_frame()
    features = df.drop(columns=["premium"])
    target = df["premium"]

    model = train_model(
        features,
        target,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    predictions = model.predict(features)

    assert model is not None
    assert len(predictions) == len(features)
