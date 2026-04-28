from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Central project paths and defaults."""

    root_dir: Path
    raw_data_path: Path
    model_output_path: Path
    metrics_output_path: Path
    target_column: str = "premium"


def default_config(root_dir: str | Path = ".") -> ProjectConfig:
    """Build default paths from a project root directory."""
    root = Path(root_dir).resolve()
    return ProjectConfig(
        root_dir=root,
        raw_data_path=root / "data" / "raw" / "medical_insurance.csv",
        model_output_path=root / "models" / "premium_model.joblib",
        metrics_output_path=root / "models" / "training_metrics.json",
    )
