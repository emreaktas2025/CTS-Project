"""
Preprocessing pipeline for POAF DXL baseline.

Pipeline (applied identically for LR, RF, XGBoost):
1. Missingness filtering (>60% missing globally dropped before CV)
2. Variance filtering (near-zero variance, training fold only)
3. Z-score normalization (fit on training fold only)
4. Median imputation (training fold statistics only)

All preprocessing fitted on training fold, applied to validation fold.
"""

import logging
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Preprocessing pipeline for DXL features.
    
    Handles:
    - Global missingness filtering (before CV)
    - Per-fold variance filtering
    - Per-fold median imputation
    - Per-fold z-score normalization
    """
    
    def __init__(
        self,
        missing_threshold: float = 0.60,
        variance_threshold: float = 0.01,
        random_state: int = 42
    ):
        """
        Args:
            missing_threshold: Drop features with > this fraction missing (globally)
            variance_threshold: Drop features with variance < this (per fold)
            random_state: Random seed for reproducibility
        """
        self.missing_threshold = missing_threshold
        self.variance_threshold = variance_threshold
        self.random_state = random_state
        
        # Components fitted per fold
        self.imputer: Optional[SimpleImputer] = None
        self.variance_selector: Optional[VarianceThreshold] = None
        self.scaler: Optional[StandardScaler] = None
        
        # Track feature names
        self.feature_names_in_: Optional[List[str]] = None
        self.feature_names_after_variance_: Optional[List[str]] = None
        
        # Global missingness mask (computed once before CV)
        self.global_keep_mask_: Optional[np.ndarray] = None
        self.features_after_global_filter_: Optional[List[str]] = None
    
    def global_missingness_filter(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Filter features with >60% missing values globally (before CV).
        
        This step is applied once to the entire dataset before cross-validation
        to remove features that are too sparse to be useful.
        
        Args:
            X: Full feature DataFrame
        
        Returns:
            DataFrame with high-missingness features removed
        """
        self.feature_names_in_ = list(X.columns)
        
        # Calculate missingness per feature
        missing_fracs = X.isnull().mean()
        
        # Keep features with <= threshold missing
        keep_mask = missing_fracs <= self.missing_threshold
        self.global_keep_mask_ = keep_mask.values
        
        X_filtered = X.loc[:, keep_mask]
        self.features_after_global_filter_ = list(X_filtered.columns)
        
        n_dropped = (~keep_mask).sum()
        if n_dropped > 0:
            logger.info("Global missingness filter: dropped %d features (>%s missing)",
                        n_dropped, f"{self.missing_threshold:.0%}")
        logger.info("Features after global filter: %d", len(self.features_after_global_filter_))
        
        return X_filtered
    
    def fit(self, X: pd.DataFrame) -> 'Preprocessor':
        """
        Fit preprocessing pipeline on training fold.
        
        Pipeline:
        1. Median imputation (fit on training)
        2. Variance filtering (fit on training)
        3. Z-score normalization (fit on training)
        
        Args:
            X: Training fold features (after global missingness filter)
        
        Returns:
            Fitted Preprocessor
        """
        X_work = X.copy()
        
        # Store input feature names
        feature_names = list(X_work.columns)
        
        # Step 1: Fit median imputer
        self.imputer = SimpleImputer(strategy='median')
        X_imputed = self.imputer.fit_transform(X_work)
        
        # Step 2: Fit variance filter
        self.variance_selector = VarianceThreshold(threshold=self.variance_threshold)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_var_filtered = self.variance_selector.fit_transform(X_imputed)
        
        # Track features after variance filter
        variance_mask = self.variance_selector.get_support()
        self.feature_names_after_variance_ = [
            f for f, keep in zip(feature_names, variance_mask) if keep
        ]
        
        # Step 3: Fit scaler
        self.scaler = StandardScaler()
        self.scaler.fit(X_var_filtered)
        
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform data using fitted preprocessing pipeline.
        
        Args:
            X: Features to transform (after global missingness filter)
        
        Returns:
            Preprocessed feature array
        """
        if self.imputer is None:
            raise RuntimeError("Preprocessor not fitted. Call fit() first.")
        
        X_work = X.copy()
        
        # Step 1: Impute missing values
        X_imputed = self.imputer.transform(X_work)
        
        # Step 2: Apply variance filter
        X_var_filtered = self.variance_selector.transform(X_imputed)
        
        # Step 3: Apply scaling
        X_scaled = self.scaler.transform(X_var_filtered)
        
        return X_scaled
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit and transform training data.
        
        Args:
            X: Training fold features
        
        Returns:
            Preprocessed feature array
        """
        self.fit(X)
        return self.transform(X)
    
    def get_feature_names(self) -> List[str]:
        """Get names of features after all preprocessing."""
        if self.feature_names_after_variance_ is None:
            raise RuntimeError("Preprocessor not fitted.")
        return self.feature_names_after_variance_
    
    def get_preprocessing_stats(self) -> dict:
        """Get statistics about preprocessing steps."""
        return {
            'n_features_input': len(self.feature_names_in_) if self.feature_names_in_ else 0,
            'n_features_after_global_filter': len(self.features_after_global_filter_) if self.features_after_global_filter_ else 0,
            'n_features_after_variance_filter': len(self.feature_names_after_variance_) if self.feature_names_after_variance_ else 0,
            'missing_threshold': self.missing_threshold,
            'variance_threshold': self.variance_threshold
        }

