from typing import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_NUMERIC_FEATURES = ["age", "bmi", "children"]
DEFAULT_CATEGORICAL_FEATURES = ["gender", "discount_eligibility", "region"]


def create_preprocessor(
    numeric_features: Iterable[str] = DEFAULT_NUMERIC_FEATURES,
    categorical_features: Iterable[str] = DEFAULT_CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical inputs."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ]
    )
