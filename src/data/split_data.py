from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train and test subsets."""
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
