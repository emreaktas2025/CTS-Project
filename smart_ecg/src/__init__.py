"""
POAF Smart ECG Traditional ML Baseline Pipeline

Method 3 in three-method comparison:
- Method 1: CNN on raw ECG + demographics
- Method 2: Traditional ML on DXL features
- Method 3: Traditional ML on Nate/Smart ECG features (this module)
"""

from .data_loader import load_data, get_cohort_data, get_feature_columns
from .preprocessing import Preprocessor
from .feature_selection import FeatureSelector
from .models import get_model
from .evaluation import Evaluator

__all__ = [
    'load_data',
    'get_cohort_data',
    'get_feature_columns',
    'Preprocessor',
    'FeatureSelector',
    'get_model',
    'Evaluator'
]

