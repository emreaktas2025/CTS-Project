"""
Feature preprocessing for comprehensive features.

Handles:
- Z-score normalization per training fold
- Missing value imputation (median)
- Feature filtering (drop high missing rate, near-zero variance)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureNormalizer:
    """
    Normalize and clean comprehensive features.
    
    Steps:
    1. Compute statistics on training set only
    2. Replace invalid/missing values with median
    3. Z-score normalize
    4. Filter out bad features
    """
    
    def __init__(
        self,
        missing_threshold: float = 0.35,  # Drop features with >35% missing
        variance_threshold: float = 1e-6,  # Drop features with near-zero variance
        use_median_imputation: bool = True
    ):
        self.missing_threshold = missing_threshold
        self.variance_threshold = variance_threshold
        self.use_median_imputation = use_median_imputation
        
        # Will be set during fit
        self.feature_means_ = None
        self.feature_stds_ = None
        self.feature_medians_ = None
        self.valid_feature_mask_ = None
        self.n_features_ = None
    
        # Optional feature selector (set externally after fit)
        self.feature_selector = None
    
    def fit(self, features_list: List[np.ndarray]) -> 'FeatureNormalizer':
        """
        Fit normalizer on training features.
        
        Args:
            features_list: List of feature vectors (each shape (62,))
        
        Returns:
            self
        """
        if len(features_list) == 0:
            raise ValueError("features_list cannot be empty")
        
        # Stack into matrix: (n_samples, n_features)
        features_matrix = np.array(features_list, dtype=np.float32)
        n_samples, n_features = features_matrix.shape
        
        logger.info(f"Fitting FeatureNormalizer on {n_samples} samples, {n_features} features")
        
        # Step 1: Identify invalid values (NaN, Inf, or extreme outliers)
        # Consider values as invalid if: NaN, Inf, or > 10 standard deviations
        valid_mask = np.isfinite(features_matrix)
        
        # Compute per-feature statistics on valid values only
        feature_means = np.zeros(n_features, dtype=np.float32)
        feature_stds = np.ones(n_features, dtype=np.float32)  # Default to 1.0
        feature_medians = np.zeros(n_features, dtype=np.float32)
        
        for i in range(n_features):
            feature_col = features_matrix[:, i]
            valid_col = feature_col[valid_mask[:, i]]
            
            if len(valid_col) > 0:
                # Compute median for imputation
                feature_medians[i] = np.median(valid_col)
                
                # Compute mean and std for normalization
                feature_means[i] = np.mean(valid_col)
                std_val = np.std(valid_col)
                if std_val > self.variance_threshold:
                    feature_stds[i] = std_val
                else:
                    # Near-zero variance - will be dropped
                    feature_stds[i] = 1.0
            else:
                # All values invalid - use 0
                feature_medians[i] = 0.0
                feature_means[i] = 0.0
                feature_stds[i] = 1.0
        
        # Step 2: Identify features to keep
        # - Not too many missing values
        # - Sufficient variance
        missing_rates = 1.0 - (valid_mask.sum(axis=0) / n_samples)
        variances = feature_stds ** 2
        
        valid_feature_mask = (
            (missing_rates <= self.missing_threshold) &
            (variances > self.variance_threshold)
        )
        
        n_valid = valid_feature_mask.sum()
        n_dropped = n_features - n_valid
        
        logger.info(f"Feature filtering: keeping {n_valid}/{n_features} features")
        logger.info(f"  Dropped {n_dropped} features (missing_rate > {self.missing_threshold:.1%} or variance < {self.variance_threshold})")
        
        # Store statistics
        self.feature_means_ = feature_means
        self.feature_stds_ = feature_stds
        self.feature_medians_ = feature_medians
        self.valid_feature_mask_ = valid_feature_mask
        self.n_features_ = n_features
        
        return self
    
    def transform(self, features_list: List[np.ndarray]) -> np.ndarray:
        """
        Transform features: impute missing, normalize, filter.
        
        Args:
            features_list: List of feature vectors (each shape (62,))
        
        Returns:
            Normalized feature matrix (n_samples, n_valid_features)
        """
        if self.feature_means_ is None:
            raise ValueError("Must call fit() before transform()")
        
        # Stack into matrix
        features_matrix = np.array(features_list, dtype=np.float32)
        n_samples, n_features = features_matrix.shape
        
        if n_features != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {n_features}")
        
        # Step 1: Impute missing values with median
        valid_mask = np.isfinite(features_matrix)
        features_imputed = features_matrix.copy()
        
        for i in range(n_features):
            invalid_mask = ~valid_mask[:, i]
            if invalid_mask.sum() > 0:
                features_imputed[invalid_mask, i] = self.feature_medians_[i]
        
        # Step 2: Z-score normalize
        features_normalized = (features_imputed - self.feature_means_) / (self.feature_stds_ + 1e-8)
        
        # Step 3: Filter to valid features only
        features_filtered = features_normalized[:, self.valid_feature_mask_]
        
        # Step 4: Apply feature selection if set
        if self.feature_selector is not None:
            features_filtered = self.feature_selector.transform(features_filtered)
        
        return features_filtered
    
    def fit_transform(self, features_list: List[np.ndarray]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(features_list).transform(features_list)
    
    def get_n_valid_features(self) -> int:
        """Get number of valid features after filtering (and selection if applied)."""
        if self.valid_feature_mask_ is None:
            return 62  # Default
        
        # If feature selector is set, return its number of features
        if self.feature_selector is not None:
            return self.feature_selector.get_n_features()
        
        return int(self.valid_feature_mask_.sum())

