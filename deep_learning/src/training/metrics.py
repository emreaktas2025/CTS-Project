"""
Evaluation metrics for POAF prediction.

Provides journal-standard metrics:
- AUC-ROC with bootstrap 95% CI
- Youden's J statistic for threshold selection
- Standard classification metrics (accuracy, sensitivity, specificity, precision, F1)
"""

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    f1_score
)
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Optional, List
import os
import logging

logger = logging.getLogger(__name__)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """
    Compute bootstrap 95% confidence interval for AUC-ROC.
    
    Args:
        y_true: True binary labels
        y_proba: Predicted probabilities
        n_bootstrap: Number of bootstrap samples (default: 1000)
        confidence_level: Confidence level (default: 0.95)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (auc, lower_ci, upper_ci)
    """
    np.random.seed(random_state)
    
    n_samples = len(y_true)
    aucs = []
    
    for _ in range(n_bootstrap):
        # Bootstrap sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_proba_boot = y_proba[indices]
        
        # Skip if only one class in bootstrap sample
        if len(np.unique(y_true_boot)) < 2:
            continue
        
        try:
            auc = roc_auc_score(y_true_boot, y_proba_boot)
            aucs.append(auc)
        except ValueError:
            continue
    
    if len(aucs) < 100:
        logger.warning(f"Only {len(aucs)} valid bootstrap samples (target: {n_bootstrap})")
    
    # Calculate point estimate and CI
    point_estimate = roc_auc_score(y_true, y_proba)
    
    if len(aucs) > 0:
        alpha = 1 - confidence_level
        lower_percentile = alpha / 2 * 100
        upper_percentile = (1 - alpha / 2) * 100
        lower_ci = np.percentile(aucs, lower_percentile)
        upper_ci = np.percentile(aucs, upper_percentile)
    else:
        lower_ci = point_estimate
        upper_ci = point_estimate
    
    return point_estimate, lower_ci, upper_ci


def find_youden_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Find optimal threshold using Youden's J statistic.
    
    J = Sensitivity + Specificity - 1
    
    This is clinically interpretable and widely accepted for medical diagnostics.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        
    Returns:
        Tuple of (optimal_threshold, youden_j, sensitivity_at_threshold, specificity_at_threshold)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    
    # Youden's J = TPR - FPR = Sensitivity + Specificity - 1
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    
    optimal_threshold = thresholds[optimal_idx]
    best_sensitivity = tpr[optimal_idx]
    best_specificity = 1 - fpr[optimal_idx]
    best_j = youden_j[optimal_idx]
    
    return optimal_threshold, best_j, best_sensitivity, best_specificity


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Find optimal classification threshold based on a metric.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        metric: Metric to optimize ('f1', 'youden', 'balanced_accuracy')
        
    Returns:
        Tuple of (optimal_threshold, best_score)
    """
    if metric == 'youden':
        # Youden's J statistic: maximize sensitivity + specificity - 1
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        youden_scores = tpr - fpr
        optimal_idx = np.argmax(youden_scores)
        return thresholds[optimal_idx], youden_scores[optimal_idx]
    elif metric == 'f1':
        # Find threshold that maximizes F1 score
        best_threshold = 0.5
        best_f1 = 0.0
        for threshold in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_proba >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        return best_threshold, best_f1
    else:  # balanced_accuracy
        best_threshold = 0.5
        best_score = 0.0
        for threshold in np.arange(0.1, 0.9, 0.01):
            y_pred = (y_proba >= threshold).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                balanced_acc = (sensitivity + specificity) / 2.0
                if balanced_acc > best_score:
                    best_score = balanced_acc
                    best_threshold = threshold
        return best_threshold, best_score


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    optimize_threshold: bool = False,
    use_youden: bool = True,
    compute_bootstrap_ci: bool = False,
    n_bootstrap: int = 1000
) -> Dict[str, float]:
    """
    Calculate classification metrics (journal-standard).
    
    Primary metrics:
    - AUC-ROC (with optional bootstrap 95% CI)
    - Accuracy, Sensitivity, Specificity, Precision, F1
    
    Threshold selection:
    - Youden's J statistic (default, clinically interpretable)
    - F1 optimization (alternative)
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        y_proba: Predicted probabilities (optional, for AUC)
        optimize_threshold: Whether to find optimal threshold
        use_youden: Use Youden's J for threshold (default: True)
        compute_bootstrap_ci: Whether to compute bootstrap 95% CI for AUC
        n_bootstrap: Number of bootstrap samples
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        # Handle edge case where only one class is predicted
        tn, fp, fn, tp = 0, 0, 0, 0
        if cm.size == 1:
            if y_pred[0] == 0:
                tn = cm[0, 0]
            else:
                tp = cm[0, 0]
    
    # Sensitivity (Recall)
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Specificity
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # Precision (PPV)
    metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # F1 score
    metrics['f1'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    
    # AUC-ROC
    if y_proba is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['auc_roc'] = 0.0
        
        # Bootstrap 95% CI for AUC (journal-standard)
        if compute_bootstrap_ci and len(np.unique(y_true)) > 1:
            try:
                auc, lower_ci, upper_ci = bootstrap_auc_ci(y_true, y_proba, n_bootstrap=n_bootstrap)
                metrics['auc_roc_lower_ci'] = lower_ci
                metrics['auc_roc_upper_ci'] = upper_ci
            except Exception as e:
                logger.warning(f"Bootstrap CI failed: {e}")
                metrics['auc_roc_lower_ci'] = metrics['auc_roc']
                metrics['auc_roc_upper_ci'] = metrics['auc_roc']
        
        # AUC-PR
        try:
            metrics['auc_pr'] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics['auc_pr'] = 0.0
        
        # Calculate sensitivity at fixed specificity (secondary metrics)
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_proba)
            # Find threshold that gives specificity closest to 0.70 (FPR = 0.30)
            target_fpr = 0.30
            closest_idx = np.argmin(np.abs(fpr - target_fpr))
            metrics['sensitivity_at_70pct_specificity'] = float(tpr[closest_idx])
            metrics['threshold_at_70pct_specificity'] = float(thresholds[closest_idx])
            
            # Find threshold that gives specificity closest to 0.80 (FPR = 0.20)
            target_fpr_80 = 0.20
            closest_idx_80 = np.argmin(np.abs(fpr - target_fpr_80))
            metrics['sensitivity_at_80pct_specificity'] = float(tpr[closest_idx_80])
            metrics['threshold_at_80pct_specificity'] = float(thresholds[closest_idx_80])
        except Exception:
            metrics['sensitivity_at_70pct_specificity'] = 0.0
            metrics['threshold_at_70pct_specificity'] = 0.5
            metrics['sensitivity_at_80pct_specificity'] = 0.0
            metrics['threshold_at_80pct_specificity'] = 0.5
        
        # Find optimal threshold using Youden's J (primary) or F1 (alternative)
        if optimize_threshold:
            if use_youden:
                # Youden's J statistic (clinically interpretable)
                try:
                    optimal_threshold, youden_j, youden_sens, youden_spec = find_youden_threshold(y_true, y_proba)
                    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
                    cm_opt = confusion_matrix(y_true, y_pred_optimal)
                    if cm_opt.size == 4:
                        tn, fp, fn, tp = cm_opt.ravel()
                        metrics['optimal_threshold'] = optimal_threshold
                        metrics['youden_j'] = youden_j
                        metrics['optimal_sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                        metrics['optimal_specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                        metrics['optimal_precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                        metrics['optimal_f1'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
                        metrics['optimal_accuracy'] = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
                except Exception as e:
                    logger.warning(f"Youden threshold failed: {e}")
                    metrics['optimal_threshold'] = 0.5
            else:
                # F1 optimization (alternative)
                optimal_threshold, optimal_f1 = find_optimal_threshold(y_true, y_proba, metric='f1')
                y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
                cm_opt = confusion_matrix(y_true, y_pred_optimal)
                if cm_opt.size == 4:
                    tn, fp, fn, tp = cm_opt.ravel()
                    metrics['optimal_threshold'] = optimal_threshold
                    metrics['optimal_sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    metrics['optimal_specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                    metrics['optimal_f1'] = optimal_f1
    else:
        metrics['auc_roc'] = 0.0
        metrics['auc_pr'] = 0.0
    
    return metrics


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "ROC Curve"
):
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        save_path: Path to save figure
        title: Plot title
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Precision-Recall Curve"
):
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        save_path: Path to save figure
        title: Plot title
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    auc_pr = average_precision_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR curve (AUC = {auc_pr:.3f})', linewidth=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold: Optional[float] = None,
    optimize_threshold: bool = True,
    use_youden: bool = True,
    compute_bootstrap_ci: bool = False
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataloader.
    
    Supports multiple batch formats:
    - Standard: (ecg, labels)
    - FinalFusionCNN: (ecg, age, sex, features, labels)
    - DualWindow: (ecg_p, ecg_qrst, age, sex, labels)
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: Device to run on
        threshold: Classification threshold (None = use Youden's J)
        optimize_threshold: Whether to find optimal threshold
        use_youden: Use Youden's J for threshold selection
        compute_bootstrap_ci: Whether to compute bootstrap 95% CI
        
    Returns:
        Tuple of (metrics_dict, y_true, y_pred, y_proba)
    """
    model.eval()
    all_probas = []
    all_labels = []
    
    # Check if this is a DualWindowFusionCNN model
    is_dual_window = hasattr(model, 'p_branch') and hasattr(model, 'qrst_branch')
    
    with torch.no_grad():
        for batch in dataloader:
            # Handle DualWindow format: (ecg_p, ecg_qrst, age, sex, labels)
            if is_dual_window and len(batch) == 5:
                ecg_p, ecg_qrst, age, sex, labels = batch
                ecg_p = ecg_p.to(device)
                ecg_qrst = ecg_qrst.to(device)
                age = age.to(device)
                sex = sex.to(device)
                labels_np = labels.cpu().numpy()
                
                logits = model(ecg_p, ecg_qrst, age=age, sex=sex)
                if logits.dim() > 1:
                    logits = logits.squeeze()
                probas = torch.sigmoid(logits).cpu().numpy()
                if probas.ndim == 0:
                    probas = probas.reshape(1)
                
                all_probas.extend(probas.tolist() if probas.ndim > 0 else [probas.item()])
                all_labels.extend(labels_np.tolist() if labels_np.size > 1 else [labels_np.item()])
                
                del ecg_p, ecg_qrst, logits, probas
                continue
            
            # Handle different batch formats
            if len(batch) == 2:
                # Standard: (ecg, labels)
                ecg, labels = batch
                ecg = ecg.to(device)
                labels_np = labels.cpu().numpy()  # Move to CPU early
                pwave_features = None
                fiducial_features = None
                clinical_features = None
            elif len(batch) == 3:
                # With P-wave features or clinical features: (ecg, features, labels)
                ecg, features, labels = batch
                ecg = ecg.to(device)
                labels_np = labels.cpu().numpy()  # Move to CPU early
                if features.shape[-1] == 7:
                    # P-wave features
                    pwave_features = features.to(device)
                    fiducial_features = None
                    clinical_features = None
                else:
                    # Clinical features
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = features.to(device)
            elif len(batch) == 4:
                # Check if FinalFusionCNN format or legacy format
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    # FinalFusionCNN format: (ecg, age, sex, labels)
                    ecg, age, sex, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    labels_np = labels.cpu().numpy()
                    pwave_features = None
                    fiducial_features = None
                    comprehensive_features = None
            elif len(batch) == 5:
                # FinalFusionCNN with comprehensive features: (ecg, age, sex, comprehensive_features, labels)
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    ecg, age, sex, comprehensive_features, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    comprehensive_features = comprehensive_features.to(device)
                    labels_np = labels.cpu().numpy()
                    quality_signals = None
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                else:
                    # Legacy format: (ecg, fiducial_features, clinical_features, labels)
                    ecg, fiducial_features, clinical_features, labels = batch
                    ecg = ecg.to(device)
                    fiducial_features = fiducial_features.to(device)
                    clinical_features = clinical_features.to(device) if clinical_features is not None else None
                    labels_np = labels.cpu().numpy()
                    pwave_features = None
                    age = None
                    sex = None
                    comprehensive_features = None
                    quality_signals = None
            elif len(batch) == 6:
                # FinalFusionCNN with comprehensive features + quality signals: (ecg, age, sex, comprehensive_features, quality_signals, labels)
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    ecg, age, sex, comprehensive_features, quality_signals, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    comprehensive_features = comprehensive_features.to(device)
                    quality_signals = quality_signals.to(device)
                    labels_np = labels.cpu().numpy()
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                else:
                    raise ValueError(f"Unexpected batch format: 6 elements but model doesn't support quality signals")
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
            
            # Forward pass based on batch format
            # Check if using FinalFusionCNN (age, sex format)
            if len(batch) == 6 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN with comprehensive features + quality signals
                logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features, quality_signals=quality_signals)
            elif len(batch) == 5 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN with comprehensive features
                logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features)
            elif len(batch) == 4 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN format: (ecg, age, sex, labels)
                # age and sex should already be extracted above
                if 'age' not in locals() or 'sex' not in locals():
                    ecg, age, sex, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    labels_np = labels.cpu().numpy()
                logits = model(ecg, age=age, sex=sex)
            elif fiducial_features is not None:
                logits = model(ecg, engineered_features=fiducial_features, clinical_features=clinical_features)
            elif pwave_features is not None:
                logits = model(ecg, pwave_features)
            elif clinical_features is not None:
                logits = model(ecg, clinical_features=clinical_features)
            else:
                logits = model(ecg)
            if logits.dim() > 1:
                logits = logits.squeeze()
            probas = torch.sigmoid(logits).cpu().numpy()
            if probas.ndim == 0:
                probas = probas.reshape(1)
            
            # Store as lists (more memory efficient than accumulating arrays)
            all_probas.extend(probas.tolist() if probas.ndim > 0 else [probas.item()])
            all_labels.extend(labels_np.tolist() if labels_np.size > 1 else [labels_np.item()])
    
            # Clear batch from GPU memory immediately
            del ecg, logits, probas
            if pwave_features is not None:
                del pwave_features
    
    # Convert to arrays only at the end
    y_true = np.array(all_labels)
    y_proba = np.array(all_probas)
    
    # Validate probabilities are in valid range [0, 1]
    y_proba = np.clip(y_proba, 0.0, 1.0)
    
    # Check for degenerate predictions (all 0s or all 1s)
    unique_probas = np.unique(y_proba)
    if len(unique_probas) == 1:
        logger.warning(f"WARNING: All predictions are the same value: {unique_probas[0]:.6f}")
        logger.warning(f"  This may indicate a model issue. Check model outputs.")
    elif len(unique_probas) < 10:
        logger.warning(f"WARNING: Only {len(unique_probas)} unique probability values. Model may be underconfident.")
    
    # Log probability statistics
    logger.info(f"Prediction statistics: min={y_proba.min():.4f}, max={y_proba.max():.4f}, "
                f"mean={y_proba.mean():.4f}, std={y_proba.std():.4f}")
    logger.info(f"Label distribution: {np.bincount(y_true.astype(int))}")
    
    # Find optimal threshold if requested (using Youden's J by default)
    if optimize_threshold and threshold is None:
        if use_youden:
            try:
                threshold, youden_j, youden_sens, youden_spec = find_youden_threshold(y_true, y_proba)
                logger.info(f"Youden's J threshold: {threshold:.4f} (J={youden_j:.4f}, Sens={youden_sens:.4f}, Spec={youden_spec:.4f})")
            except Exception as e:
                logger.warning(f"Youden threshold failed: {e}, falling back to F1")
                threshold, _ = find_optimal_threshold(y_true, y_proba, metric='f1')
        else:
            threshold, optimal_f1 = find_optimal_threshold(y_true, y_proba, metric='f1')
            logger.info(f"F1-optimal threshold: {threshold:.4f} (F1: {optimal_f1:.4f})")
    elif threshold is None:
        threshold = 0.5
    
    y_pred = (y_proba >= threshold).astype(int)
    
    # Validate predictions are not all the same
    unique_preds = np.unique(y_pred)
    if len(unique_preds) == 1:
        logger.warning(f"WARNING: All predictions are {unique_preds[0]}. Threshold may be too extreme.")
        logger.warning(f"  Probability range: [{y_proba.min():.4f}, {y_proba.max():.4f}], threshold: {threshold:.4f}")
    
    # Calculate metrics with Youden's J and optional bootstrap CI
    metrics = calculate_metrics(
        y_true, y_pred, y_proba,
        optimize_threshold=optimize_threshold,
        use_youden=use_youden,
        compute_bootstrap_ci=compute_bootstrap_ci
    )
    metrics['threshold'] = threshold  # Include threshold in metrics
    
    return metrics, y_true, y_pred, y_proba

