"""
Central configuration for POAF DXL baseline pipeline.

All pipeline constants and default paths live here. Build a Config instance
from CLI args (see run_dxl_baseline.py).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    """Pipeline configuration. Paths are resolved relative to script_dir when built from CLI."""

    # Data source: "cts_master" | "urmc_tripled"
    data_source: str = "cts_master"
    # For cts_master: path to CTS_Master_v7.csv
    data_path: str = ""
    # For urmc_tripled: directory containing URMC_CTS_TripledSamples_measurements.csv and _globalmeasurements.csv
    data_dir: str = ""
    # For urmc_tripled: path to labels.csv (default inferred from data/processed)
    labels_path: str = ""

    # Output
    output_dir: str = "outputs"
    # Cohort to run: "cabg" | "valve" | "all"
    cohort: str = "all"
    # Random seed
    seed: int = 42

    # Cross-validation
    n_folds: int = 5
    k_values: List[int] = field(default_factory=lambda: [10, 25, 50, 100])
    models: List[str] = field(default_factory=lambda: ["lr", "rf", "xgb"])

    # Preprocessing (same for all models)
    missing_threshold: float = 0.60
    variance_threshold: float = 0.01

    # Optional: add run subdir under output_dir (e.g. by data_source or timestamp)
    use_run_subdir: bool = False

    def resolve_paths(self, script_dir: Path) -> "Config":
        """Resolve data_path, data_dir, labels_path, output_dir relative to script_dir. Returns self for chaining."""
        if self.data_path and not Path(self.data_path).is_absolute():
            self.data_path = str(script_dir / self.data_path)
        if self.data_dir and not Path(self.data_dir).is_absolute():
            self.data_dir = str(script_dir / self.data_dir)
        if self.labels_path and not Path(self.labels_path).is_absolute():
            self.labels_path = str(script_dir / self.labels_path)
        if self.output_dir and not Path(self.output_dir).is_absolute():
            self.output_dir = str(script_dir / self.output_dir)
        return self


# Default data paths (relative to project root)
DEFAULT_CTS_MASTER_PATH = "data/processed/CTS_Master_v7.csv"
DEFAULT_URMC_DATA_DIR = "data/raw/ecg_measurements"
DEFAULT_LABELS_PATH = "data/processed/labels.csv"
