"""
Feature selection pipeline for POAF DXL baseline.

Two-stage selection (applied per fold, no leakage):

Stage 1 - Univariate Filter:
- Compute Mutual Information between each feature and POAF outcome
- Retain top 150 features
- Purpose: Remove clearly uninformative features

Stage 2 - Embedded Selection (Random Forest):
- Train RF on training fold
- Rank features by importance
- Select top K features where K ∈ {10, 25, 50, 100}

Selection sweep evaluates all K values to find optimal for each model/cohort.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.ensemble import RandomForestClassifier
from typing import Tuple, List, Optional, Dict
import warnings


class FeatureSelector:
    """
    Two-stage feature selection pipeline.
    
    Stage 1: Mutual Information filter (top 150)
    Stage 2: Random Forest importance ranking (top K)
    """
    
    def __init__(
        self,
        mi_top_k: int = 150,
        rf_n_estimators: int = 200,
        random_state: int = 42
    ):
        """
        Args:
            mi_top_k: Number of features to keep after MI filter (Stage 1)
            rf_n_estimators: Number of trees in RF for importance ranking
            random_state: Random seed for reproducibility
        """
        self.mi_top_k = mi_top_k
        self.rf_n_estimators = rf_n_estimators
        self.random_state = random_state
        
        # Fitted components
        self.mi_selector_: Optional[SelectKBest] = None
        self.rf_model_: Optional[RandomForestClassifier] = None
        
        # Feature tracking
        self.feature_names_in_: Optional[List[str]] = None
        self.feature_names_after_mi_: Optional[List[str]] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.feature_ranking_: Optional[List[Tuple[str, float]]] = None
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        feature_names: List[str]
    ) -> 'FeatureSelector':
        """
        Fit two-stage feature selection on training fold.
        
        Args:
            X: Training features (preprocessed)
            y: Training labels
            feature_names: Names of input features
        
        Returns:
            Fitted FeatureSelector
        """
        self.feature_names_in_ = feature_names
        
        # Determine actual k for MI selection (handle case where we have fewer features)
        actual_mi_k = min(self.mi_top_k, X.shape[1])
        
        # Stage 1: Mutual Information filter
        self.mi_selector_ = SelectKBest(
            score_func=mutual_info_classif,
            k=actual_mi_k
        )
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_mi_filtered = self.mi_selector_.fit_transform(X, y)
        
        # Track features after MI filter
        mi_mask = self.mi_selector_.get_support()
        self.feature_names_after_mi_ = [
            f for f, keep in zip(feature_names, mi_mask) if keep
        ]
        
        # Stage 2: Random Forest for importance ranking
        self.rf_model_ = RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            class_weight='balanced',
            max_depth=10,  # Limit depth to prevent overfitting
            min_samples_leaf=5,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.rf_model_.fit(X_mi_filtered, y)
        
        # Store feature importances
        self.feature_importances_ = self.rf_model_.feature_importances_
        
        # Create ranking
        importance_pairs = list(zip(
            self.feature_names_after_mi_, 
            self.feature_importances_
        ))
        self.feature_ranking_ = sorted(
            importance_pairs, 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return self
    
    def transform(self, X: np.ndarray, top_k: int) -> np.ndarray:
        """
        Transform data by selecting top K features.
        
        Args:
            X: Features to transform (preprocessed)
            top_k: Number of top features to select
        
        Returns:
            Selected feature array
        """
        if self.mi_selector_ is None:
            raise RuntimeError("FeatureSelector not fitted. Call fit() first.")
        
        # Stage 1: Apply MI filter
        X_mi_filtered = self.mi_selector_.transform(X)
        
        # Stage 2: Select top K by RF importance
        top_k_actual = min(top_k, X_mi_filtered.shape[1])
        
        # Get indices of top K features
        importance_order = np.argsort(self.feature_importances_)[::-1]
        top_k_indices = importance_order[:top_k_actual]
        
        X_selected = X_mi_filtered[:, top_k_indices]
        
        return X_selected
    
    def get_top_k_features(self, top_k: int) -> List[str]:
        """Get names of top K features after selection."""
        if self.feature_ranking_ is None:
            raise RuntimeError("FeatureSelector not fitted.")
        
        top_k_actual = min(top_k, len(self.feature_ranking_))
        return [name for name, _ in self.feature_ranking_[:top_k_actual]]
    
    def get_top_k_indices(self, top_k: int) -> np.ndarray:
        """Get indices of top K features in MI-filtered space."""
        if self.feature_importances_ is None:
            raise RuntimeError("FeatureSelector not fitted.")
        
        top_k_actual = min(top_k, len(self.feature_importances_))
        importance_order = np.argsort(self.feature_importances_)[::-1]
        return importance_order[:top_k_actual]
    
    def get_feature_ranking(self) -> List[Tuple[str, float]]:
        """Get full feature ranking with importances."""
        if self.feature_ranking_ is None:
            raise RuntimeError("FeatureSelector not fitted.")
        return self.feature_ranking_.copy()
    
    def get_selection_stats(self, top_k: int) -> dict:
        """Get statistics about feature selection."""
        return {
            'n_features_input': len(self.feature_names_in_) if self.feature_names_in_ else 0,
            'n_features_after_mi': len(self.feature_names_after_mi_) if self.feature_names_after_mi_ else 0,
            'mi_top_k_setting': self.mi_top_k,
            'n_features_selected': min(top_k, len(self.feature_names_after_mi_) if self.feature_names_after_mi_ else 0),
            'top_5_features': self.get_top_k_features(5) if self.feature_ranking_ else []
        }


def select_features_for_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    feature_names: List[str],
    top_k: int,
    mi_top_k: int = 150,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str], FeatureSelector]:
    """
    Convenience function to perform feature selection for a single fold.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        feature_names: Feature names
        top_k: Number of features to select
        mi_top_k: Number of features after MI filter
        random_state: Random seed
    
    Returns:
        Tuple of (X_train_selected, X_val_selected, selected_feature_names, selector)
    """
    selector = FeatureSelector(
        mi_top_k=mi_top_k,
        random_state=random_state
    )
    
    selector.fit(X_train, y_train, feature_names)
    
    X_train_selected = selector.transform(X_train, top_k)
    X_val_selected = selector.transform(X_val, top_k)
    
    selected_features = selector.get_top_k_features(top_k)
    
    return X_train_selected, X_val_selected, selected_features, selector

