"""
Feature selection for comprehensive ECG features.

Reduces noise and overfitting by selecting top-K most predictive features.
"""

import numpy as np
from typing import List, Tuple, Optional
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


def select_features_mutual_info(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int = 30,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select top-K features using mutual information with target.
    
    Mutual information captures non-linear relationships and is
    robust to class imbalance.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target labels (n_samples,)
        n_features: Number of features to select
        random_state: Random seed
        
    Returns:
        Tuple of (selected_indices, mutual_info_scores)
    """
    # Handle missing values
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Compute mutual information
    mi_scores = mutual_info_classif(X_clean, y, random_state=random_state, n_neighbors=5)
    
    # Get top-K indices
    top_indices = np.argsort(mi_scores)[::-1][:n_features]
    
    logger.info(f"Selected {n_features} features by mutual information")
    logger.info(f"Top 10 feature indices: {top_indices[:10]}")
    logger.info(f"Top 10 MI scores: {mi_scores[top_indices[:10]]}")
    
    return top_indices, mi_scores


def select_features_anova(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select top-K features using ANOVA F-test.
    
    ANOVA captures linear relationships and is fast.
    Good for preliminary screening.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target labels (n_samples,)
        n_features: Number of features to select
        
    Returns:
        Tuple of (selected_indices, f_scores)
    """
    # Handle missing values
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Compute F-scores
    f_scores, p_values = f_classif(X_clean, y)
    
    # Handle nan scores (constant features)
    f_scores = np.nan_to_num(f_scores, nan=0.0)
    
    # Get top-K indices
    top_indices = np.argsort(f_scores)[::-1][:n_features]
    
    logger.info(f"Selected {n_features} features by ANOVA F-test")
    logger.info(f"Top 10 feature indices: {top_indices[:10]}")
    
    return top_indices, f_scores


def select_features_lasso(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int = 30,
    C: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select features using L1-regularized logistic regression (LASSO).
    
    LASSO performs automatic feature selection by shrinking
    coefficients of less important features to zero.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target labels (n_samples,)
        n_features: Number of features to select
        C: Inverse regularization strength (smaller = more regularization)
        random_state: Random seed
        
    Returns:
        Tuple of (selected_indices, coefficient_magnitudes)
    """
    # Handle missing values and scale
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    # Fit LASSO logistic regression
    # Use balanced class weights for imbalanced data
    lr = LogisticRegression(
        penalty='l1',
        C=C,
        solver='saga',
        class_weight='balanced',
        random_state=random_state,
        max_iter=1000
    )
    lr.fit(X_scaled, y)
    
    # Get coefficient magnitudes
    coef_magnitudes = np.abs(lr.coef_).ravel()
    
    # Get top-K indices
    top_indices = np.argsort(coef_magnitudes)[::-1][:n_features]
    
    # Count non-zero coefficients
    n_nonzero = np.sum(coef_magnitudes > 1e-6)
    logger.info(f"LASSO found {n_nonzero} non-zero coefficients")
    logger.info(f"Selected {n_features} features by LASSO")
    
    return top_indices, coef_magnitudes


def combined_feature_selection(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int = 25,
    random_state: int = 42
) -> Tuple[np.ndarray, dict]:
    """
    Combined feature selection using multiple methods.
    
    Features are ranked by combining scores from:
    1. Mutual Information (captures non-linear relationships)
    2. ANOVA F-test (captures linear relationships)
    3. LASSO (captures multivariate relationships)
    
    This is more robust than any single method.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target labels (n_samples,)
        n_features: Number of features to select
        random_state: Random seed
        
    Returns:
        Tuple of (selected_indices, scores_dict)
    """
    n_total_features = X.shape[1]
    
    # Get rankings from each method
    mi_indices, mi_scores = select_features_mutual_info(X, y, n_features=n_total_features, random_state=random_state)
    anova_indices, f_scores = select_features_anova(X, y, n_features=n_total_features)
    lasso_indices, coef_mags = select_features_lasso(X, y, n_features=n_total_features, random_state=random_state)
    
    # Convert indices to ranks (0 = best)
    mi_ranks = np.zeros(n_total_features)
    anova_ranks = np.zeros(n_total_features)
    lasso_ranks = np.zeros(n_total_features)
    
    for rank, idx in enumerate(mi_indices):
        mi_ranks[idx] = rank
    for rank, idx in enumerate(anova_indices):
        anova_ranks[idx] = rank
    for rank, idx in enumerate(lasso_indices):
        lasso_ranks[idx] = rank
    
    # Combine ranks (average rank, lower = better)
    # Weight MI higher as it captures non-linear relationships
    combined_ranks = 0.4 * mi_ranks + 0.3 * anova_ranks + 0.3 * lasso_ranks
    
    # Get top-K by combined rank
    top_indices = np.argsort(combined_ranks)[:n_features]
    
    logger.info(f"Combined feature selection: {n_features} features selected")
    logger.info(f"Selected indices: {sorted(top_indices)}")
    
    scores_dict = {
        'mi_scores': mi_scores,
        'f_scores': f_scores,
        'lasso_coefs': coef_mags,
        'combined_ranks': combined_ranks
    }
    
    return top_indices, scores_dict


class FeatureSelector:
    """
    Stateful feature selector that can be fitted on training data
    and applied to transform new data.
    """
    
    def __init__(
        self,
        n_features: int = 25,
        method: str = 'combined',
        random_state: int = 42
    ):
        """
        Args:
            n_features: Number of features to select
            method: 'combined', 'mutual_info', 'anova', or 'lasso'
            random_state: Random seed
        """
        self.n_features = n_features
        self.method = method
        self.random_state = random_state
        self.selected_indices_ = None
        self.scores_ = None
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'FeatureSelector':
        """
        Fit the selector on training data.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
            
        Returns:
            self
        """
        if self.method == 'combined':
            self.selected_indices_, self.scores_ = combined_feature_selection(
                X, y, self.n_features, self.random_state
            )
        elif self.method == 'mutual_info':
            self.selected_indices_, self.scores_ = select_features_mutual_info(
                X, y, self.n_features, self.random_state
            )
        elif self.method == 'anova':
            self.selected_indices_, self.scores_ = select_features_anova(
                X, y, self.n_features
            )
        elif self.method == 'lasso':
            self.selected_indices_, self.scores_ = select_features_lasso(
                X, y, self.n_features, random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data by selecting fitted features.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Transformed feature matrix (n_samples, n_selected_features)
        """
        if self.selected_indices_ is None:
            raise ValueError("FeatureSelector must be fitted before transform")
        
        return X[:, self.selected_indices_]
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X, y)
        return self.transform(X)
    
    def get_n_features(self) -> int:
        """Return number of selected features."""
        return len(self.selected_indices_) if self.selected_indices_ is not None else 0

