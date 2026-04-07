"""
Evaluation metrics for POAF Smart ECG baseline.

Metrics aligned with CNN pipeline outputs:
- Per-fold AUCs
- Mean CV AUC ± SD
- Pooled AUC + 95% CI (bootstrap)
- Sensitivity / Specificity at Youden's J
- Sensitivity @ 70% and 80% specificity
- F1 score, Precision, Accuracy
- Brier score (calibration metric)
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, 
    roc_curve, 
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings


class Evaluator:
    """
    Evaluation class for POAF prediction models.
    
    Computes all metrics required for comparison with CNN pipeline.
    """
    
    def __init__(self, n_bootstrap: int = 1000, random_state: int = 42):
        """
        Args:
            n_bootstrap: Number of bootstrap samples for CI estimation
            random_state: Random seed for reproducibility
        """
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
    
    @staticmethod
    def compute_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float]:
        """
        Compute optimal threshold using Youden's J statistic.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
        
        Returns:
            Tuple of (optimal_threshold, sensitivity, specificity)
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        
        # Youden's J = Sensitivity + Specificity - 1 = TPR - FPR
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        
        optimal_threshold = thresholds[optimal_idx]
        sensitivity = tpr[optimal_idx]
        specificity = 1 - fpr[optimal_idx]
        
        return optimal_threshold, sensitivity, specificity
    
    @staticmethod
    def sensitivity_at_specificity(
        y_true: np.ndarray, 
        y_prob: np.ndarray, 
        target_specificity: float
    ) -> Tuple[float, float]:
        """
        Compute sensitivity at a fixed specificity level.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            target_specificity: Target specificity (e.g., 0.70, 0.80)
        
        Returns:
            Tuple of (sensitivity, threshold)
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        specificities = 1 - fpr
        
        # Find index where specificity >= target
        valid_indices = np.where(specificities >= target_specificity)[0]
        
        if len(valid_indices) == 0:
            return 0.0, 1.0
        
        # Take the one with highest sensitivity among valid
        best_idx = valid_indices[np.argmax(tpr[valid_indices])]
        
        return tpr[best_idx], thresholds[best_idx]
    
    def compute_fold_metrics(
        self, 
        y_true: np.ndarray, 
        y_prob: np.ndarray
    ) -> Dict:
        """
        Compute all metrics for a single fold.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
        
        Returns:
            Dictionary of metrics
        """
        # AUC
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5
        
        # Optimal threshold (Youden's J)
        threshold, sensitivity, specificity = self.compute_youden_threshold(y_true, y_prob)
        
        # Binary predictions at optimal threshold
        y_pred = (y_prob >= threshold).astype(int)
        
        # Classification metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Handle edge cases
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            precision = precision_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # PR AUC
        try:
            prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
            auc_pr = np.trapz(prec_curve, rec_curve)
        except:
            auc_pr = 0.0
        
        # Sensitivity at fixed specificities
        sens_at_70_spec, thresh_at_70_spec = self.sensitivity_at_specificity(y_true, y_prob, 0.70)
        sens_at_80_spec, thresh_at_80_spec = self.sensitivity_at_specificity(y_true, y_prob, 0.80)
        
        # Brier score (calibration metric, lower is better)
        try:
            brier = brier_score_loss(y_true, y_prob)
        except:
            brier = 1.0
        
        return {
            'auc_roc': auc,
            'auc_pr': auc_pr,
            'accuracy': accuracy,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1': f1,
            'brier_score': brier,
            'threshold': threshold,
            'sensitivity_at_70pct_specificity': sens_at_70_spec,
            'threshold_at_70pct_specificity': thresh_at_70_spec,
            'sensitivity_at_80pct_specificity': sens_at_80_spec,
            'threshold_at_80pct_specificity': thresh_at_80_spec
        }
    
    def compute_pooled_metrics(
        self,
        y_true_all: np.ndarray,
        y_prob_all: np.ndarray
    ) -> Dict:
        """
        Compute metrics on pooled predictions across all folds.
        
        Args:
            y_true_all: Concatenated true labels from all folds
            y_prob_all: Concatenated predicted probabilities from all folds
        
        Returns:
            Dictionary of pooled metrics
        """
        metrics = self.compute_fold_metrics(y_true_all, y_prob_all)
        
        # Add bootstrap CI for pooled AUC
        ci_lower, ci_upper = self.bootstrap_auc_ci(y_true_all, y_prob_all)
        metrics['auc_ci_lower'] = ci_lower
        metrics['auc_ci_upper'] = ci_upper
        
        return metrics
    
    def bootstrap_auc_ci(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute bootstrap confidence interval for AUC.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            confidence: Confidence level (default 0.95 for 95% CI)
        
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        rng = np.random.RandomState(self.random_state)
        n_samples = len(y_true)
        
        aucs = []
        for _ in range(self.n_bootstrap):
            # Bootstrap sample
            indices = rng.randint(0, n_samples, n_samples)
            y_true_boot = y_true[indices]
            y_prob_boot = y_prob[indices]
            
            # Need both classes in bootstrap sample
            if len(np.unique(y_true_boot)) < 2:
                continue
            
            try:
                auc = roc_auc_score(y_true_boot, y_prob_boot)
                aucs.append(auc)
            except:
                continue
        
        if len(aucs) < 100:
            # Not enough valid bootstrap samples
            return 0.0, 1.0
        
        alpha = 1 - confidence
        lower = np.percentile(aucs, 100 * alpha / 2)
        upper = np.percentile(aucs, 100 * (1 - alpha / 2))
        
        return lower, upper


def compute_cv_summary(
    fold_aucs: List[float],
    y_true_pooled: np.ndarray,
    y_prob_pooled: np.ndarray,
    positives_per_fold: List[int],
    evaluator: Optional[Evaluator] = None
) -> Dict:
    """
    Compute cross-validation summary statistics.
    
    Args:
        fold_aucs: List of AUC values per fold
        y_true_pooled: Concatenated true labels
        y_prob_pooled: Concatenated predicted probabilities
        positives_per_fold: Number of positive samples per fold
        evaluator: Evaluator instance (creates new if None)
    
    Returns:
        Dictionary with CV summary (matching CNN output format)
    """
    if evaluator is None:
        evaluator = Evaluator()
    
    # Mean and std of fold AUCs
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    
    # Pooled metrics
    pooled_metrics = evaluator.compute_pooled_metrics(y_true_pooled, y_prob_pooled)
    
    return {
        'per_fold_aucs': fold_aucs,
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'pooled_auc': pooled_metrics['auc_roc'],
        'pooled_auc_ci_lower': pooled_metrics['auc_ci_lower'],
        'pooled_auc_ci_upper': pooled_metrics['auc_ci_upper'],
        'positives_per_fold': positives_per_fold,
        'pooled_metrics': {
            'accuracy': pooled_metrics['accuracy'],
            'sensitivity': pooled_metrics['sensitivity'],
            'specificity': pooled_metrics['specificity'],
            'precision': pooled_metrics['precision'],
            'f1': pooled_metrics['f1'],
            'auc_roc': pooled_metrics['auc_roc'],
            'auc_pr': pooled_metrics['auc_pr'],
            'brier_score': pooled_metrics['brier_score'],
            'sensitivity_at_70pct_specificity': pooled_metrics['sensitivity_at_70pct_specificity'],
            'threshold_at_70pct_specificity': pooled_metrics['threshold_at_70pct_specificity'],
            'sensitivity_at_80pct_specificity': pooled_metrics['sensitivity_at_80pct_specificity'],
            'threshold_at_80pct_specificity': pooled_metrics['threshold_at_80pct_specificity']
        }
    }


def format_auc_with_ci(mean_auc: float, std_auc: float, ci_lower: float, ci_upper: float) -> str:
    """Format AUC with standard deviation and CI for display."""
    return f"{mean_auc:.3f} ± {std_auc:.3f} (95% CI: {ci_lower:.3f}-{ci_upper:.3f})"


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return convert_to_serializable(obj.tolist())
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj

