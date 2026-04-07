"""
Analysis utilities for POAF cross-validation results.

Generates analysis outputs matching the notebook:
- Summary tables
- JSON exports
- Statistical comparison
- Subgroup analysis
- Text reports
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, brier_score_loss, f1_score,
    precision_score, recall_score, accuracy_score
)
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime


def compute_metrics_at_threshold(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float
) -> Dict:
    """
    Compute classification metrics at a specific threshold.
    """
    pred_binary = (predictions >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(targets, pred_binary, labels=[0, 1]).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    
    try:
        auc = roc_auc_score(targets, predictions)
    except ValueError:
        auc = 0.5
    
    brier = brier_score_loss(targets, predictions)
    
    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'npv': npv,
        'f1': f1,
        'auc': auc,
        'brier': brier,
        'threshold': threshold,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


def find_optimal_threshold(predictions: np.ndarray, targets: np.ndarray) -> Tuple[float, float]:
    """
    Find optimal threshold by maximizing F1 score.
    """
    thresholds = np.arange(0.01, 0.99, 0.01)
    best_f1 = 0
    best_threshold = 0.5
    
    for thresh in thresholds:
        pred_binary = (predictions >= thresh).astype(int)
        f1 = f1_score(targets, pred_binary, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    return best_threshold, best_f1


def generate_summary_table(cv_results: Dict, cohort_name: str) -> pd.DataFrame:
    """
    Generate summary table with per-fold and mean±std metrics.
    """
    rows = []
    fold_results = cv_results.get('fold_results', cv_results.get('fold_metrics', []))
    
    for fold_result in fold_results:
        fold = fold_result.get('fold', len(rows) + 1)
        metrics = fold_result.get('val_metrics_optimal', fold_result.get('val_metrics', {}))
        
        rows.append({
            'Fold': fold,
            'AUC': metrics.get('auc', metrics.get('auc_roc', 0)),
            'Sensitivity': metrics.get('sensitivity', 0),
            'Specificity': metrics.get('specificity', 0),
            'Accuracy': metrics.get('accuracy', 0),
            'PPV': metrics.get('precision', metrics.get('ppv', 0)),
            'NPV': metrics.get('npv', 0),
            'F1': metrics.get('f1', 0),
            'Brier': metrics.get('brier', 0),
            'Threshold': metrics.get('threshold', 0.5)
        })
    
    df = pd.DataFrame(rows)
    
    # Add mean ± std row
    mean_row = {
        'Fold': 'Mean ± Std',
        'AUC': f"{df['AUC'].mean():.4f} ± {df['AUC'].std():.4f}",
        'Sensitivity': f"{df['Sensitivity'].mean():.3f} ± {df['Sensitivity'].std():.3f}",
        'Specificity': f"{df['Specificity'].mean():.3f} ± {df['Specificity'].std():.3f}",
        'Accuracy': f"{df['Accuracy'].mean():.3f} ± {df['Accuracy'].std():.3f}",
        'PPV': f"{df['PPV'].mean():.3f} ± {df['PPV'].std():.3f}",
        'NPV': f"{df['NPV'].mean():.3f} ± {df['NPV'].std():.3f}",
        'F1': f"{df['F1'].mean():.3f} ± {df['F1'].std():.3f}",
        'Brier': f"{df['Brier'].mean():.4f} ± {df['Brier'].std():.4f}",
        'Threshold': f"{df['Threshold'].mean():.4f} ± {df['Threshold'].std():.4f}"
    }
    
    # Convert to string for display
    df_str = df.copy()
    for col in df_str.columns:
        if col != 'Fold':
            df_str[col] = df_str[col].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))
    
    df_str = pd.concat([df_str, pd.DataFrame([mean_row])], ignore_index=True)
    
    return df_str


def compare_cohorts(
    results_cabg: Dict,
    results_valve: Dict
) -> Dict:
    """
    Compare CABG vs Valve performance using statistical tests.
    """
    # Extract fold-level AUCs
    cabg_fold_results = results_cabg.get('fold_results', results_cabg.get('fold_metrics', []))
    valve_fold_results = results_valve.get('fold_results', results_valve.get('fold_metrics', []))
    
    cabg_aucs = [r.get('val_metrics', {}).get('auc_roc', r.get('val_auc', 0)) for r in cabg_fold_results]
    valve_aucs = [r.get('val_metrics', {}).get('auc_roc', r.get('val_auc', 0)) for r in valve_fold_results]
    
    # Remove zeros if any
    cabg_aucs = [a for a in cabg_aucs if a > 0]
    valve_aucs = [a for a in valve_aucs if a > 0]
    
    if len(cabg_aucs) == 0 or len(valve_aucs) == 0:
        return {
            'error': 'Insufficient data for comparison'
        }
    
    # Paired t-test (if same number of folds)
    if len(cabg_aucs) == len(valve_aucs):
        t_stat, p_value = stats.ttest_rel(cabg_aucs, valve_aucs)
        test_type = "Paired t-test"
    else:
        t_stat, p_value = stats.ttest_ind(cabg_aucs, valve_aucs)
        test_type = "Independent t-test"
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt((np.std(cabg_aucs)**2 + np.std(valve_aucs)**2) / 2)
    cohens_d = (np.mean(cabg_aucs) - np.mean(valve_aucs)) / pooled_std if pooled_std > 0 else 0
    
    # Interpretation
    if abs(cohens_d) < 0.2:
        effect_size = "Negligible"
    elif abs(cohens_d) < 0.5:
        effect_size = "Small"
    elif abs(cohens_d) < 0.8:
        effect_size = "Medium"
    else:
        effect_size = "Large"
    
    return {
        'cabg_auc_mean': float(np.mean(cabg_aucs)),
        'cabg_auc_std': float(np.std(cabg_aucs)),
        'valve_auc_mean': float(np.mean(valve_aucs)),
        'valve_auc_std': float(np.std(valve_aucs)),
        'test_type': test_type,
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'cohens_d': float(cohens_d),
        'effect_size_interpretation': effect_size,
        'significant': bool(p_value < 0.05)  # Convert numpy bool to Python bool
    }


def analyze_subgroup_performance(
    predictions: np.ndarray,
    targets: np.ndarray,
    ages: Optional[np.ndarray],
    sexes: Optional[np.ndarray],
    optimal_threshold: float,
    cohort_name: str
) -> pd.DataFrame:
    """
    Analyze performance stratified by age groups and sex.
    """
    rows = []
    
    if ages is not None and len(ages) == len(predictions):
        # Age groups
        age_groups = []
        for age in ages:
            if age < 60:
                age_groups.append('<60')
            elif age < 70:
                age_groups.append('60-70')
            else:
                age_groups.append('≥70')
        age_groups = np.array(age_groups)
        
        for age_group in ['<60', '60-70', '≥70']:
            mask = age_groups == age_group
            if mask.sum() > 10:  # Need minimum samples
                metrics = compute_metrics_at_threshold(
                    predictions[mask], targets[mask], optimal_threshold
                )
                rows.append({
                    'Subgroup': f'Age {age_group}',
                    'N': int(mask.sum()),
                    'AUC': metrics['auc'],
                    'Sensitivity': metrics['sensitivity'],
                    'Specificity': metrics['specificity'],
                    'Accuracy': metrics['accuracy']
                })
    
    if sexes is not None and len(sexes) == len(predictions):
        # Sex groups
        sex_labels = np.array(['Male' if s == 0 else 'Female' for s in sexes])
        
        for sex_group in ['Male', 'Female']:
            mask = sex_labels == sex_group
            if mask.sum() > 10:  # Need minimum samples
                metrics = compute_metrics_at_threshold(
                    predictions[mask], targets[mask], optimal_threshold
                )
                rows.append({
                    'Subgroup': f'Sex {sex_group}',
                    'N': int(mask.sum()),
                    'AUC': metrics['auc'],
                    'Sensitivity': metrics['sensitivity'],
                    'Specificity': metrics['specificity'],
                    'Accuracy': metrics['accuracy']
                })
    
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def analyze_prediction_errors(
    predictions: np.ndarray,
    targets: np.ndarray,
    optimal_threshold: float,
    ages: Optional[np.ndarray] = None,
    sexes: Optional[np.ndarray] = None,
    cohort_name: str = ""
) -> Dict:
    """
    Analyze false positives and false negatives.
    """
    pred_binary = (predictions >= optimal_threshold).astype(int)
    
    # Identify errors
    fp_idx = np.where((targets == 0) & (pred_binary == 1))[0]
    fn_idx = np.where((targets == 1) & (pred_binary == 0))[0]
    tp_idx = np.where((targets == 1) & (pred_binary == 1))[0]
    tn_idx = np.where((targets == 0) & (pred_binary == 0))[0]
    
    result = {
        'cohort': cohort_name,
        'threshold': optimal_threshold,
        'fp_count': len(fp_idx),
        'fn_count': len(fn_idx),
        'tp_count': len(tp_idx),
        'tn_count': len(tn_idx),
        'fp_mean_prediction': float(predictions[fp_idx].mean()) if len(fp_idx) > 0 else None,
        'fn_mean_prediction': float(predictions[fn_idx].mean()) if len(fn_idx) > 0 else None
    }
    
    # Add demographics if available
    if ages is not None and len(ages) == len(predictions):
        if len(fp_idx) > 0:
            result['fp_mean_age'] = float(ages[fp_idx].mean())
            result['fp_std_age'] = float(ages[fp_idx].std())
        if len(fn_idx) > 0:
            result['fn_mean_age'] = float(ages[fn_idx].mean())
            result['fn_std_age'] = float(ages[fn_idx].std())
    
    if sexes is not None and len(sexes) == len(predictions):
        if len(fp_idx) > 0:
            result['fp_female_pct'] = float(np.mean(sexes[fp_idx]))
        if len(fn_idx) > 0:
            result['fn_female_pct'] = float(np.mean(sexes[fn_idx]))
    
    return result


def export_results_json(cv_results: Dict, cohort_name: str, save_path: str) -> None:
    """
    Export complete results dictionary to JSON.
    """
    # Create exportable dictionary
    export_dict = {
        'cohort': cohort_name,
        'timestamp': datetime.now().isoformat(),
        'n_folds': cv_results.get('n_folds', 5),
        'mean_auc': cv_results.get('mean_auc', 0),
        'std_auc': cv_results.get('std_auc', 0),
        'pooled_auc': cv_results.get('pooled_auc', 0),
        'per_fold_aucs': cv_results.get('per_fold_aucs', []),
        'positives_per_fold': cv_results.get('positives_per_fold', []),
        'pooled_metrics': {},
        'fold_results': []
    }
    
    # Convert pooled metrics
    pooled_metrics = cv_results.get('pooled_metrics', {})
    for k, v in pooled_metrics.items():
        if isinstance(v, (np.integer, np.floating)):
            export_dict['pooled_metrics'][k] = float(v)
        elif isinstance(v, (int, float)):
            export_dict['pooled_metrics'][k] = v
    
    # Convert fold results
    fold_results = cv_results.get('fold_results', cv_results.get('fold_metrics', []))
    for fold_result in fold_results:
        fold_export = {
            'fold': fold_result.get('fold', 0),
            'val_auc': fold_result.get('val_auc', fold_result.get('val_metrics', {}).get('auc_roc', 0)),
            'val_metrics': {}
        }
        
        val_metrics = fold_result.get('val_metrics', {})
        for k, v in val_metrics.items():
            if isinstance(v, (np.integer, np.floating)):
                fold_export['val_metrics'][k] = float(v)
            elif isinstance(v, (int, float)):
                fold_export['val_metrics'][k] = v
        
        export_dict['fold_results'].append(fold_export)
    
    # Save to JSON
    with open(save_path, 'w') as f:
        json.dump(export_dict, f, indent=2)
    
    print(f"Exported results to {save_path}")


def generate_text_report(
    results_cabg: Optional[Dict],
    results_valve: Optional[Dict],
    comparison: Optional[Dict],
    save_path: str
) -> str:
    """
    Generate comprehensive text report.
    """
    lines = []
    lines.append("=" * 80)
    lines.append("POAF PREDICTION - FINAL CROSS-VALIDATION REPORT")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Model Architecture
    lines.append("MODEL ARCHITECTURE")
    lines.append("-" * 80)
    lines.append("Model Type: FinalFusionCNN (Median-Beat CNN)")
    lines.append("  - 12-lead ECG input (median beat)")
    lines.append("  - Multi-scale convolutional encoding")
    lines.append("  - Clinical features: Age, Sex")
    lines.append("  - Comprehensive ECG features (62 extracted)")
    lines.append("")
    
    # Training Configuration
    lines.append("TRAINING CONFIGURATION")
    lines.append("-" * 80)
    lines.append("  - Cross-Validation: 5-fold stratified, patient-level")
    lines.append("  - Loss Function: BCE / Focal Loss")
    lines.append("  - Optimizer: AdamW with cosine annealing")
    lines.append("  - Early Stopping: Based on validation AUC")
    lines.append("")
    
    # CABG Results
    if results_cabg:
        lines.append("CABG COHORT RESULTS")
        lines.append("-" * 80)
        
        n_pos = sum(results_cabg.get('positives_per_fold', [0]))
        n_total = len(results_cabg.get('all_val_targets', []))
        
        if n_total > 0:
            lines.append(f"  Total Samples: {n_total}")
            lines.append(f"  POAF Positive: {n_pos} ({100*n_pos/n_total:.1f}%)")
        else:
            lines.append(f"  POAF Positives (across folds): {n_pos}")
        lines.append("")
        
        lines.append("  Performance Metrics:")
        lines.append(f"    - Mean AUC: {results_cabg.get('mean_auc', 0):.4f} ± {results_cabg.get('std_auc', 0):.4f}")
        lines.append(f"    - Pooled AUC: {results_cabg.get('pooled_auc', 0):.4f}")
        
        pooled = results_cabg.get('pooled_metrics', {})
        lines.append(f"    - Sensitivity @ 70% Specificity: {pooled.get('sensitivity_at_70pct_specificity', 0):.3f}")
        lines.append(f"    - Sensitivity @ 80% Specificity: {pooled.get('sensitivity_at_80pct_specificity', 0):.3f}")
        lines.append("")
        
        lines.append("  Per-Fold AUCs:")
        for i, auc in enumerate(results_cabg.get('per_fold_aucs', [])):
            pos = results_cabg.get('positives_per_fold', [0]*(i+1))[i]
            lines.append(f"    Fold {i+1}: {auc:.4f} (positives: {pos})")
        lines.append("")
    
    # Valve Results
    if results_valve:
        lines.append("VALVE COHORT RESULTS")
        lines.append("-" * 80)
        
        n_pos = sum(results_valve.get('positives_per_fold', [0]))
        n_total = len(results_valve.get('all_val_targets', []))
        
        if n_total > 0:
            lines.append(f"  Total Samples: {n_total}")
            lines.append(f"  POAF Positive: {n_pos} ({100*n_pos/n_total:.1f}%)")
        else:
            lines.append(f"  POAF Positives (across folds): {n_pos}")
        lines.append("")
        
        lines.append("  Performance Metrics:")
        lines.append(f"    - Mean AUC: {results_valve.get('mean_auc', 0):.4f} ± {results_valve.get('std_auc', 0):.4f}")
        lines.append(f"    - Pooled AUC: {results_valve.get('pooled_auc', 0):.4f}")
        
        pooled = results_valve.get('pooled_metrics', {})
        lines.append(f"    - Sensitivity @ 70% Specificity: {pooled.get('sensitivity_at_70pct_specificity', 0):.3f}")
        lines.append(f"    - Sensitivity @ 80% Specificity: {pooled.get('sensitivity_at_80pct_specificity', 0):.3f}")
        lines.append("")
        
        lines.append("  Per-Fold AUCs:")
        for i, auc in enumerate(results_valve.get('per_fold_aucs', [])):
            pos = results_valve.get('positives_per_fold', [0]*(i+1))[i]
            lines.append(f"    Fold {i+1}: {auc:.4f} (positives: {pos})")
        lines.append("")
    
    # Statistical Comparison
    if comparison and 'error' not in comparison:
        lines.append("STATISTICAL COMPARISON: CABG vs VALVE")
        lines.append("-" * 80)
        lines.append(f"  CABG AUC: {comparison['cabg_auc_mean']:.4f} ± {comparison['cabg_auc_std']:.4f}")
        lines.append(f"  Valve AUC: {comparison['valve_auc_mean']:.4f} ± {comparison['valve_auc_std']:.4f}")
        lines.append("")
        lines.append(f"  {comparison['test_type']}:")
        lines.append(f"    - t-statistic: {comparison['t_statistic']:.4f}")
        lines.append(f"    - p-value: {comparison['p_value']:.4f}")
        lines.append(f"    - Significant (α=0.05): {'Yes' if comparison['significant'] else 'No'}")
        lines.append("")
        lines.append(f"  Effect Size (Cohen's d): {comparison['cohens_d']:.4f}")
        lines.append(f"    - Interpretation: {comparison['effect_size_interpretation']}")
        lines.append("")
    
    # Limitations
    lines.append("LIMITATIONS")
    lines.append("-" * 80)
    lines.append("  - Single-center retrospective study")
    lines.append("  - Requires external validation")
    lines.append("  - Class imbalance (POAF ~15-18% prevalence)")
    lines.append("")
    
    lines.append("=" * 80)
    
    report_text = "\n".join(lines)
    
    # Save to file
    with open(save_path, 'w') as f:
        f.write(report_text)
    
    print(f"Report saved to {save_path}")
    
    return report_text


def generate_all_analysis_outputs(
    cv_results: Dict,
    cohort_name: str,
    output_dir: str,
    ages: Optional[np.ndarray] = None,
    sexes: Optional[np.ndarray] = None
) -> Dict:
    """
    Generate all analysis outputs for a cohort's CV results.
    
    Returns dictionary with generated outputs.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    outputs = {}
    
    # 1. Summary table
    summary_table = generate_summary_table(cv_results, cohort_name)
    summary_path = f"{output_dir}/{cohort_name.lower()}_results_summary.csv"
    summary_table.to_csv(summary_path, index=False)
    print(f"Saved summary table to {summary_path}")
    outputs['summary_table'] = summary_table
    
    # 2. JSON export
    json_path = f"{output_dir}/{cohort_name.lower()}_results.json"
    export_results_json(cv_results, cohort_name, json_path)
    outputs['json_path'] = json_path
    
    # 3. Subgroup analysis (if demographics available)
    all_predictions = np.array(cv_results.get('all_val_predictions', []))
    all_targets = np.array(cv_results.get('all_val_targets', []))
    optimal_threshold = cv_results.get('pooled_optimal_threshold', 0.5)
    
    if len(all_predictions) > 0 and (ages is not None or sexes is not None):
        subgroup_df = analyze_subgroup_performance(
            all_predictions, all_targets, ages, sexes, optimal_threshold, cohort_name
        )
        if len(subgroup_df) > 0:
            subgroup_path = f"{output_dir}/{cohort_name.lower()}_subgroup_analysis.csv"
            subgroup_df.to_csv(subgroup_path, index=False)
            print(f"Saved subgroup analysis to {subgroup_path}")
            outputs['subgroup_df'] = subgroup_df
    
    # 4. Error analysis
    if len(all_predictions) > 0:
        error_analysis = analyze_prediction_errors(
            all_predictions, all_targets, optimal_threshold, ages, sexes, cohort_name
        )
        error_path = f"{output_dir}/{cohort_name.lower()}_error_analysis.json"
        with open(error_path, 'w') as f:
            json.dump(error_analysis, f, indent=2)
        print(f"Saved error analysis to {error_path}")
        outputs['error_analysis'] = error_analysis
    
    return outputs

