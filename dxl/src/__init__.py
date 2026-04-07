"""
POAF DXL Traditional ML Baseline Pipeline

Method 2 in three-method comparison:
- Method 1: CNN on raw ECG + demographics
- Method 2: Traditional ML on DXL features (this module)
- Method 3: Traditional ML on Nate algorithm features (future)

Data sources: cts_master (CTS_Master_v7.csv) or urmc_tripled (URMC CSVs + labels).
"""

from .config import Config
from .data_loader import load_data, get_cohort_data, get_feature_columns, coerce_to_numeric
from .preprocessing import Preprocessor
from .feature_selection import FeatureSelector, select_features_for_fold
from .models import get_model, get_model_display_name, compute_pos_weight
from .evaluation import Evaluator, compute_cv_summary, convert_to_serializable
from .pipeline import run_pipeline

__all__ = [
    'Config',
    'load_data',
    'get_cohort_data',
    'get_feature_columns',
    'coerce_to_numeric',
    'Preprocessor',
    'FeatureSelector',
    'select_features_for_fold',
    'get_model',
    'get_model_display_name',
    'compute_pos_weight',
    'Evaluator',
    'compute_cv_summary',
    'convert_to_serializable',
    'run_pipeline',
]

