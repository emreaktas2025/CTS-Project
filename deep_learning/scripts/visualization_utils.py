"""
Visualization utilities for POAF cross-validation results.

Generates plots matching the notebook outputs:
- ROC curves (per-fold and pooled)
- PR curves (per-fold and pooled)
- Prediction distribution
- Confusion matrices
- Calibration curves
- Training history
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, brier_score_loss
)
from sklearn.calibration import calibration_curve
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_roc_curves_multi_fold(
    fold_results: List[Dict],
    pooled_predictions: np.ndarray,
    pooled_targets: np.ndarray,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> None:
    """
    Plot ROC curves for all folds and pooled results.
    
    Args:
        fold_results: List of fold result dictionaries containing predictions and targets
        pooled_predictions: All validation predictions combined
        pooled_targets: All validation targets combined
        cohort_name: Name of the cohort (CABG/Valve)
        save_path: Path to save the figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results) + 1))
    
    # Plot each fold
    aucs = []
    for i, fold_result in enumerate(fold_results):
        y_true = fold_result.get('y_true', fold_result.get('val_targets'))
        y_proba = fold_result.get('y_proba', fold_result.get('val_predictions'))
        
        if y_true is None or y_proba is None:
            continue
            
        y_true = np.array(y_true)
        y_proba = np.array(y_proba)
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        aucs.append(auc)
        
        ax.plot(fpr, tpr, color=colors[i], alpha=0.5, linewidth=1.5,
                label=f'Fold {i+1} (AUC = {auc:.3f})')
    
    # Plot pooled ROC
    fpr_pooled, tpr_pooled, _ = roc_curve(pooled_targets, pooled_predictions)
    pooled_auc = roc_auc_score(pooled_targets, pooled_predictions)
    
    ax.plot(fpr_pooled, tpr_pooled, color='black', linewidth=2.5,
            label=f'Pooled (AUC = {pooled_auc:.3f})')
    
    # Reference line
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
    
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title(f'{cohort_name} - ROC Curves (5-Fold CV)\n'
                f'Mean AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ROC curves to {save_path}")
    
    plt.close()


def plot_pr_curves_multi_fold(
    fold_results: List[Dict],
    pooled_predictions: np.ndarray,
    pooled_targets: np.ndarray,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> None:
    """
    Plot Precision-Recall curves for all folds and pooled results.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results) + 1))
    
    # Plot each fold
    aps = []
    for i, fold_result in enumerate(fold_results):
        y_true = fold_result.get('y_true', fold_result.get('val_targets'))
        y_proba = fold_result.get('y_proba', fold_result.get('val_predictions'))
        
        if y_true is None or y_proba is None:
            continue
            
        y_true = np.array(y_true)
        y_proba = np.array(y_proba)
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        aps.append(ap)
        
        ax.plot(recall, precision, color=colors[i], alpha=0.5, linewidth=1.5,
                label=f'Fold {i+1} (AP = {ap:.3f})')
    
    # Plot pooled PR
    precision_pooled, recall_pooled, _ = precision_recall_curve(pooled_targets, pooled_predictions)
    pooled_ap = average_precision_score(pooled_targets, pooled_predictions)
    
    ax.plot(recall_pooled, precision_pooled, color='black', linewidth=2.5,
            label=f'Pooled (AP = {pooled_ap:.3f})')
    
    # Baseline (no skill)
    baseline = np.sum(pooled_targets) / len(pooled_targets)
    ax.axhline(baseline, color='gray', linestyle='--', alpha=0.5,
               label=f'No skill ({baseline:.3f})')
    
    ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
    ax.set_ylabel('Precision (PPV)', fontsize=12)
    ax.set_title(f'{cohort_name} - Precision-Recall Curves (5-Fold CV)\n'
                f'Mean AP = {np.mean(aps):.3f} ± {np.std(aps):.3f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved PR curves to {save_path}")
    
    plt.close()


def plot_prediction_distribution(
    predictions: np.ndarray,
    targets: np.ndarray,
    optimal_threshold: float,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> None:
    """
    Plot prediction distribution by class.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram by class
    ax1 = axes[0]
    ax1.hist(predictions[targets == 0], bins=50, alpha=0.7, label='No POAF', color='blue', density=True)
    ax1.hist(predictions[targets == 1], bins=50, alpha=0.7, label='POAF', color='red', density=True)
    ax1.axvline(0.5, color='black', linestyle='--', label='Default (0.5)')
    ax1.axvline(optimal_threshold, color='green', linestyle='--', 
                label=f'Optimal ({optimal_threshold:.3f})')
    ax1.set_xlabel('Predicted Probability', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title(f'{cohort_name} - Prediction Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Box plot by class
    ax2 = axes[1]
    data_to_plot = [predictions[targets == 0], predictions[targets == 1]]
    bp = ax2.boxplot(data_to_plot, labels=['No POAF', 'POAF'], patch_artist=True)
    bp['boxes'][0].set_facecolor('blue')
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor('red')
    bp['boxes'][1].set_alpha(0.7)
    ax2.axhline(0.5, color='black', linestyle='--', alpha=0.5, label='Default (0.5)')
    ax2.axhline(optimal_threshold, color='green', linestyle='--', alpha=0.5, 
                label=f'Optimal ({optimal_threshold:.3f})')
    ax2.set_ylabel('Predicted Probability', fontsize=12)
    ax2.set_title(f'{cohort_name} - Prediction by Class', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved prediction distribution to {save_path}")
    
    plt.close()


def plot_confusion_matrix(
    predictions: np.ndarray,
    targets: np.ndarray,
    optimal_threshold: float,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> None:
    """
    Plot confusion matrix at optimal threshold.
    """
    # Compute confusion matrix
    pred_binary = (predictions >= optimal_threshold).astype(int)
    cm = confusion_matrix(targets, pred_binary)
    
    # Normalize
    cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Counts
    ax1 = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['No POAF', 'POAF'],
                yticklabels=['No POAF', 'POAF'],
                annot_kws={'size': 14})
    ax1.set_xlabel('Predicted', fontsize=12)
    ax1.set_ylabel('Actual', fontsize=12)
    ax1.set_title(f'{cohort_name} - Confusion Matrix (Counts)\nThreshold: {optimal_threshold:.3f}',
                  fontsize=14, fontweight='bold')
    
    # Percentages
    ax2 = axes[1]
    sns.heatmap(cm_normalized, annot=True, fmt='.1%', cmap='Blues', ax=ax2,
                xticklabels=['No POAF', 'POAF'],
                yticklabels=['No POAF', 'POAF'],
                annot_kws={'size': 14})
    ax2.set_xlabel('Predicted', fontsize=12)
    ax2.set_ylabel('Actual', fontsize=12)
    ax2.set_title(f'{cohort_name} - Confusion Matrix (Percentages)\nThreshold: {optimal_threshold:.3f}',
                  fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.close()


def plot_calibration_curve(
    predictions: np.ndarray,
    targets: np.ndarray,
    cohort_name: str,
    n_bins: int = 10,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 8)
) -> None:
    """
    Plot calibration curve (reliability diagram).
    """
    # Compute calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        targets, predictions, n_bins=n_bins, strategy='uniform'
    )
    
    # Brier score
    brier = brier_score_loss(targets, predictions)
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Plot calibration curve
    ax.plot(mean_predicted_value, fraction_of_positives, 's-', 
            label='Model', linewidth=2, markersize=8, color='blue')
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
    
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Fraction of Positives', fontsize=12)
    ax.set_title(f'{cohort_name} - Calibration Curve\n(Brier Score: {brier:.4f})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved calibration curve to {save_path}")
    
    plt.close()


def plot_training_history(
    fold_results: List[Dict],
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> None:
    """
    Plot training history for all folds.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results)))
    
    # Loss curves
    ax1 = axes[0]
    for i, fold_result in enumerate(fold_results):
        history = fold_result.get('history', {})
        train_loss = history.get('train_loss', [])
        val_loss = history.get('val_loss', [])
        
        if train_loss:
            epochs = range(1, len(train_loss) + 1)
            ax1.plot(epochs, train_loss, color=colors[i], linestyle='-', alpha=0.7,
                    label=f'Fold {i+1} Train')
        if val_loss:
            epochs = range(1, len(val_loss) + 1)
            ax1.plot(epochs, val_loss, color=colors[i], linestyle='--', alpha=0.7,
                    label=f'Fold {i+1} Val')
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title(f'{cohort_name} - Training Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # AUC curves
    ax2 = axes[1]
    for i, fold_result in enumerate(fold_results):
        history = fold_result.get('history', {})
        val_auc = history.get('val_auc', [])
        
        if val_auc:
            epochs = range(1, len(val_auc) + 1)
            ax2.plot(epochs, val_auc, color=colors[i], linewidth=2, alpha=0.7,
                    label=f'Fold {i+1}')
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation AUC', fontsize=12)
    ax2.set_title(f'{cohort_name} - Validation AUC', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    
    plt.close()


def plot_subgroup_performance(
    subgroup_df: pd.DataFrame,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> None:
    """
    Plot subgroup performance comparison.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    x = np.arange(len(subgroup_df))
    width = 0.2
    
    ax.bar(x - width, subgroup_df['AUC'], width, label='AUC', color='blue', alpha=0.7)
    ax.bar(x, subgroup_df['Sensitivity'], width, label='Sensitivity', color='green', alpha=0.7)
    ax.bar(x + width, subgroup_df['Specificity'], width, label='Specificity', color='orange', alpha=0.7)
    
    ax.set_xlabel('Subgroup', fontsize=12)
    ax.set_ylabel('Metric Value', fontsize=12)
    ax.set_title(f'{cohort_name} - Performance by Subgroup', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(subgroup_df['Subgroup'], rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved subgroup performance to {save_path}")
    
    plt.close()


def plot_fold_metrics_summary(
    cv_results: Dict,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> None:
    """
    Plot summary of per-fold metrics when raw predictions aren't available.
    """
    fold_results = cv_results.get('fold_results', cv_results.get('fold_metrics', []))
    
    if not fold_results:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Extract metrics for each fold
    folds = []
    aucs = []
    sensitivities = []
    specificities = []
    f1_scores = []
    
    for fr in fold_results:
        fold = fr.get('fold', len(folds) + 1)
        metrics = fr.get('val_metrics', {})
        
        folds.append(f"Fold {fold}")
        aucs.append(metrics.get('auc_roc', 0))
        sensitivities.append(metrics.get('sensitivity', 0))
        specificities.append(metrics.get('specificity', 0))
        f1_scores.append(metrics.get('f1', 0))
    
    x = np.arange(len(folds))
    width = 0.6
    
    # AUC by fold
    ax1 = axes[0, 0]
    bars = ax1.bar(x, aucs, width, color='steelblue', alpha=0.8)
    ax1.axhline(np.mean(aucs), color='red', linestyle='--', 
                label=f'Mean: {np.mean(aucs):.3f}')
    ax1.set_ylabel('AUC', fontsize=11)
    ax1.set_title(f'{cohort_name} - AUC by Fold', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(folds)
    ax1.legend()
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Sensitivity by fold
    ax2 = axes[0, 1]
    bars = ax2.bar(x, sensitivities, width, color='green', alpha=0.8)
    ax2.axhline(np.mean(sensitivities), color='red', linestyle='--',
                label=f'Mean: {np.mean(sensitivities):.3f}')
    ax2.set_ylabel('Sensitivity', fontsize=11)
    ax2.set_title(f'{cohort_name} - Sensitivity by Fold', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(folds)
    ax2.legend()
    ax2.set_ylim([0, 1])
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Specificity by fold
    ax3 = axes[1, 0]
    bars = ax3.bar(x, specificities, width, color='orange', alpha=0.8)
    ax3.axhline(np.mean(specificities), color='red', linestyle='--',
                label=f'Mean: {np.mean(specificities):.3f}')
    ax3.set_ylabel('Specificity', fontsize=11)
    ax3.set_title(f'{cohort_name} - Specificity by Fold', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(folds)
    ax3.legend()
    ax3.set_ylim([0, 1])
    ax3.grid(True, alpha=0.3, axis='y')
    
    # F1 Score by fold
    ax4 = axes[1, 1]
    bars = ax4.bar(x, f1_scores, width, color='purple', alpha=0.8)
    ax4.axhline(np.mean(f1_scores), color='red', linestyle='--',
                label=f'Mean: {np.mean(f1_scores):.3f}')
    ax4.set_ylabel('F1 Score', fontsize=11)
    ax4.set_title(f'{cohort_name} - F1 Score by Fold', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(folds)
    ax4.legend()
    ax4.set_ylim([0, 1])
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved fold metrics summary to {save_path}")
    
    plt.close()


def plot_pooled_metrics_summary(
    cv_results: Dict,
    cohort_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> None:
    """
    Plot summary of pooled metrics.
    """
    pooled = cv_results.get('pooled_metrics', {})
    
    if not pooled:
        return
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Metrics to display
    metrics = {
        'AUC': pooled.get('auc_roc', 0),
        'Sens@70%Spec': pooled.get('sensitivity_at_70pct_specificity', 0),
        'Sens@80%Spec': pooled.get('sensitivity_at_80pct_specificity', 0),
        'AUC-PR': pooled.get('auc_pr', 0),
    }
    
    colors = ['steelblue', 'green', 'orange', 'purple']
    x = np.arange(len(metrics))
    bars = ax.bar(x, list(metrics.values()), color=colors, alpha=0.8)
    
    # Add value labels
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Metric Value', fontsize=12)
    ax.set_title(f'{cohort_name} - Pooled Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()), rotation=15, ha='right')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved pooled metrics summary to {save_path}")
    
    plt.close()


def generate_all_visualizations(
    cv_results: Dict,
    cohort_name: str,
    output_dir: str
) -> None:
    """
    Generate all visualizations for a cohort's CV results.
    
    Args:
        cv_results: Dictionary with CV results
        cohort_name: Name of the cohort
        output_dir: Directory to save figures
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Extract data from results
    fold_results = cv_results.get('fold_results', cv_results.get('fold_metrics', []))
    all_predictions = np.array(cv_results.get('all_val_predictions', []))
    all_targets = np.array(cv_results.get('all_val_targets', []))
    
    # If predictions/targets not in results, try to reconstruct from fold results
    if len(all_predictions) == 0 and fold_results:
        all_predictions = []
        all_targets = []
        for fr in fold_results:
            preds = fr.get('val_predictions', fr.get('y_proba', []))
            targs = fr.get('val_targets', fr.get('y_true', []))
            if preds is not None and len(preds) > 0:
                all_predictions.extend(preds)
            if targs is not None and len(targs) > 0:
                all_targets.extend(targs)
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
    
    has_raw_predictions = len(all_predictions) > 0 and len(all_targets) > 0
    
    # Get optimal threshold
    optimal_threshold = cv_results.get('pooled_optimal_threshold', 0.5)
    
    # Generate plots
    print(f"\nGenerating visualizations for {cohort_name}...")
    
    if has_raw_predictions:
        # Full visualizations with raw predictions
        
        # 1. ROC Curves
        try:
            plot_roc_curves_multi_fold(
                fold_results, all_predictions, all_targets, cohort_name,
                save_path=f"{output_dir}/roc_curves.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate ROC curves: {e}")
        
        # 2. PR Curves
        try:
            plot_pr_curves_multi_fold(
                fold_results, all_predictions, all_targets, cohort_name,
                save_path=f"{output_dir}/pr_curves.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate PR curves: {e}")
        
        # 3. Prediction Distribution
        try:
            plot_prediction_distribution(
                all_predictions, all_targets, optimal_threshold, cohort_name,
                save_path=f"{output_dir}/prediction_distribution.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate prediction distribution: {e}")
        
        # 4. Confusion Matrix
        try:
            plot_confusion_matrix(
                all_predictions, all_targets, optimal_threshold, cohort_name,
                save_path=f"{output_dir}/confusion_matrix.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate confusion matrix: {e}")
        
        # 5. Calibration Curve
        try:
            plot_calibration_curve(
                all_predictions, all_targets, cohort_name,
                save_path=f"{output_dir}/calibration_curve.png"
            )
        except Exception as e:
            print(f"Warning: Could not generate calibration curve: {e}")
    else:
        print(f"Note: Raw predictions not available for {cohort_name}, generating summary plots")
    
    # Always generate these metric summaries (work with aggregated metrics only)
    
    # 6. Fold Metrics Summary
    try:
        plot_fold_metrics_summary(
            cv_results, cohort_name,
            save_path=f"{output_dir}/fold_metrics_summary.png"
        )
    except Exception as e:
        print(f"Warning: Could not generate fold metrics summary: {e}")
    
    # 7. Pooled Metrics Summary
    try:
        plot_pooled_metrics_summary(
            cv_results, cohort_name,
            save_path=f"{output_dir}/pooled_metrics_summary.png"
        )
    except Exception as e:
        print(f"Warning: Could not generate pooled metrics summary: {e}")
    
    # 8. Training History (if available)
    try:
        if fold_results and any('history' in fr for fr in fold_results):
            plot_training_history(
                fold_results, cohort_name,
                save_path=f"{output_dir}/training_history.png"
            )
    except Exception as e:
        print(f"Warning: Could not generate training history: {e}")
    
    print(f"Visualizations saved to {output_dir}")

