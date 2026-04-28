from typing import Iterable, Tuple

import pandas as pd


def build_features(
    df: pd.DataFrame,
    target_column: str = "premium",
    excluded_columns: Iterable[str] = ("expenses",),
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return model features and target from a raw dataframe.

    Columns in ``excluded_columns`` are removed to avoid leakage from fields
    such as the raw cost amount that directly determines the premium target.
    """
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataframe")

    drop_columns = [target_column, *[column for column in excluded_columns if column in df.columns]]
    features = df.drop(columns=drop_columns)
    target = df[target_column]
    return features, target
