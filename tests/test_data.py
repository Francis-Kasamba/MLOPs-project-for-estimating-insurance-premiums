import pandas as pd

from src.data.split_data import split_data
from src.features.build_features import build_features


def test_build_features_extracts_target():
    df = pd.DataFrame(
        {
            "age": [20, 30],
            "gender": ["female", "male"],
            "bmi": [25.0, 30.0],
            "children": [0, 1],
            "discount_eligibility": ["no", "yes"],
            "region": ["northwest", "southeast"],
            "premium": [120.5, 220.3],
        }
    )

    features, target = build_features(df, target_column="premium")

    assert "premium" not in features.columns
    assert target.name == "premium"
    assert len(features) == len(target) == 2


def test_split_data_returns_expected_sizes():
    features = pd.DataFrame({"x": list(range(10))})
    target = pd.Series(list(range(10)))

    x_train, x_test, y_train, y_test = split_data(features, target, test_size=0.2, random_state=42)

    assert len(x_train) == 8
    assert len(x_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2
