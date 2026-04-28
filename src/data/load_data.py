from pathlib import Path

import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Data file not found: {dataset_path}")
    return pd.read_csv(dataset_path)
