"""
Model definitions for POAF DXL baseline.

Models:
1. Logistic Regression (L2 regularized, class-weighted)
2. Random Forest (class-weighted)
3. XGBoost (scale_pos_weight for imbalance)

All models use consistent hyperparameters suitable for medical ML.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from typing import Union, Dict, Any


ModelType = Union[LogisticRegression, RandomForestClassifier, XGBClassifier]


def get_model(
    model_name: str,
    random_state: int = 42,
    pos_weight: float = 1.0
) -> ModelType:
    """
    Get configured model instance.
    
    Args:
        model_name: One of 'lr', 'rf', 'xgb'
        random_state: Random seed for reproducibility
        pos_weight: Weight for positive class (for XGBoost)
    
    Returns:
        Configured model instance
    """
    model_name = model_name.lower()
    
    if model_name == 'lr':
        return LogisticRegression(
            penalty='l2',
            C=1.0,
            class_weight='balanced',
            solver='lbfgs',
            max_iter=1000,
            random_state=random_state
        )
    
    elif model_name == 'rf':
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=3,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=-1
        )
    
    elif model_name == 'xgb':
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric='auc',
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
    
    else:
        raise ValueError(f"Unknown model: {model_name}. Use 'lr', 'rf', or 'xgb'")


def get_model_display_name(model_name: str) -> str:
    """Get display name for model."""
    names = {
        'lr': 'Logistic Regression',
        'rf': 'Random Forest',
        'xgb': 'XGBoost'
    }
    return names.get(model_name.lower(), model_name)


def compute_pos_weight(y: np.ndarray) -> float:
    """
    Compute scale_pos_weight for XGBoost.
    
    Args:
        y: Binary labels array
    
    Returns:
        Weight ratio (n_negative / n_positive)
    """
    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    
    if n_pos == 0:
        return 1.0
    
    return n_neg / n_pos


def get_model_config(model_name: str) -> Dict[str, Any]:
    """Get configuration details for a model."""
    configs = {
        'lr': {
            'name': 'Logistic Regression',
            'type': 'linear',
            'regularization': 'L2',
            'class_weighting': 'balanced',
            'interpretable': True
        },
        'rf': {
            'name': 'Random Forest',
            'type': 'ensemble',
            'n_estimators': 300,
            'class_weighting': 'balanced',
            'interpretable': False
        },
        'xgb': {
            'name': 'XGBoost',
            'type': 'boosting',
            'n_estimators': 200,
            'class_weighting': 'scale_pos_weight',
            'interpretable': False
        }
    }
    return configs.get(model_name.lower(), {})

