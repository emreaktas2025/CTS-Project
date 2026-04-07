#!/usr/bin/env python3
"""
POAF Smart ECG Traditional ML Baseline Pipeline

Method 3 in three-method comparison:
- Method 1: CNN on raw ECG + demographics
- Method 2: Traditional ML on DXL features
- Method 3: Traditional ML on Nate/Smart ECG features (this script)

Usage:
    python run_smart_ecg_baseline.py --cohort cabg
    python run_smart_ecg_baseline.py --cohort all
    # XGBoost only on Features_new.csv (same steps as dxl):
    python run_smart_ecg_baseline.py --data data/Features_new.csv --model xgb --cohort all

Output (DXL-style layout):
    - outputs/{cohort}/{model}/cv_results.json (e.g. outputs/cabg/xgb/cv_results.json)
    - outputs/summary.csv
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

from sklearn.model_selection import StratifiedKFold

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import (
    load_data,
    load_data_features_new,
    load_data_features_new_full,
    get_cohort_data,
    get_feature_columns,
)
from src.preprocessing import Preprocessor
from src.feature_selection import FeatureSelector, select_features_for_fold
from src.models import get_model, get_model_display_name, compute_pos_weight
from src.evaluation import Evaluator, compute_cv_summary, convert_to_serializable


# Configuration
RANDOM_STATE = 42
N_FOLDS = 5
K_VALUES = [10, 25, 50, 100]  # Feature selection sweep
MODELS = ['lr', 'rf', 'xgb']


def run_cv_for_k(
    X: pd.DataFrame,
    y: pd.Series,
    k_features: int,
    model_name: str,
    preprocessor: Preprocessor,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE
) -> Tuple[float, Dict]:
    """
    Run cross-validation for a specific K value and model.
    """
    evaluator = Evaluator(random_state=random_state)
    
    fold_aucs = []
    fold_metrics = []
    y_true_all = []
    y_prob_all = []
    positives_per_fold = []
    selected_features_all = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
        # Split data
        X_train_raw = X.iloc[train_idx]
        X_val_raw = X.iloc[val_idx]
        y_train = y.iloc[train_idx].values
        y_val = y.iloc[val_idx].values
        
        positives_per_fold.append(int(np.sum(y_val)))
        
        # Preprocessing (fit on train, transform both)
        fold_preprocessor = Preprocessor(
            missing_threshold=preprocessor.missing_threshold,
            variance_threshold=preprocessor.variance_threshold,
            random_state=random_state
        )
        
        X_train_prep = fold_preprocessor.fit_transform(X_train_raw)
        X_val_prep = fold_preprocessor.transform(X_val_raw)
        
        feature_names = fold_preprocessor.get_feature_names()
        
        # Feature selection (fit on train, transform both); mi_top_k=150 to match dxl
        X_train_sel, X_val_sel, selected_features, selector = select_features_for_fold(
            X_train_prep, y_train, X_val_prep,
            feature_names=feature_names,
            top_k=k_features,
            mi_top_k=150,
            random_state=random_state
        )
        
        selected_features_all.append(selected_features)
        
        # Get model with appropriate weighting
        if model_name == 'xgb':
            pos_weight = compute_pos_weight(y_train)
            model = get_model(model_name, random_state=random_state, pos_weight=pos_weight)
        else:
            model = get_model(model_name, random_state=random_state)
        
        # Train model
        model.fit(X_train_sel, y_train)
        
        # Predict probabilities
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_val_sel)[:, 1]
        else:
            y_prob = model.predict(X_val_sel)
        
        # Compute fold metrics
        fold_metric = evaluator.compute_fold_metrics(y_val, y_prob)
        fold_aucs.append(fold_metric['auc_roc'])
        fold_metrics.append({
            'fold': fold_idx + 1,
            'val_auc': fold_metric['auc_roc'],
            'val_metrics': fold_metric
        })
        
        # Collect for pooled metrics
        y_true_all.extend(y_val.tolist())
        y_prob_all.extend(y_prob.tolist())
    
    # Compute CV summary
    y_true_all = np.array(y_true_all)
    y_prob_all = np.array(y_prob_all)
    
    cv_summary = compute_cv_summary(
        fold_aucs=fold_aucs,
        y_true_pooled=y_true_all,
        y_prob_pooled=y_prob_all,
        positives_per_fold=positives_per_fold,
        evaluator=evaluator
    )
    
    # Build full results
    results = {
        'n_folds': N_FOLDS,
        'k_features': k_features,
        'model': model_name,
        'model_display_name': get_model_display_name(model_name),
        **cv_summary,
        'fold_metrics': fold_metrics,
        'selected_features': selected_features_all[0]  # Features from fold 1 (representative)
    }
    
    return cv_summary['mean_auc'], results


def run_feature_selection_sweep(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    preprocessor: Preprocessor,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    k_values: List[int] = K_VALUES,
    random_state: int = RANDOM_STATE
) -> Tuple[int, Dict]:
    """
    Run feature selection sweep to find optimal K.
    """
    print(f"\n  Feature selection sweep for {get_model_display_name(model_name)}:")
    
    best_k = None
    best_auc = -1
    best_results = None
    
    for k in k_values:
        mean_auc, results = run_cv_for_k(
            X, y, k, model_name, preprocessor, cv_splits, random_state
        )
        
        print(f"    K={k:3d}: Mean AUC = {mean_auc:.4f} ± {results['std_auc']:.4f}")
        
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_k = k
            best_results = results
    
    print(f"    → Best K = {best_k} (AUC = {best_auc:.4f})")
    
    return best_k, best_results


def run_cohort_pipeline(
    cohort: str,
    df: pd.DataFrame,
    output_dir: str,
    random_state: int = RANDOM_STATE,
    use_features_new: bool = False,
    models: Optional[List[str]] = None,
    use_dxl_layout: bool = True,
) -> Dict[str, Dict]:
    """
    Run full pipeline for a single cohort.

    Args:
        cohort: 'cabg' or 'valve'
        df: Loaded DataFrame (from load_data or load_data_features_new)
        output_dir: Output directory
        use_features_new: If True, get_cohort_data uses Features_new feature columns
        models: List of model names (e.g. ['xgb']). If None, use MODELS.
        use_dxl_layout: If True, save to output_dir/cohort/model/ (DXL style).
    """
    print(f"\n{'='*60}")
    print(f"Running pipeline for {cohort.upper()} cohort")
    print(f"{'='*60}")

    # Get cohort data
    X, y = get_cohort_data(df, cohort, use_features_new=use_features_new)

    # Global missingness filter (before CV)
    preprocessor = Preprocessor(
        missing_threshold=0.60,
        variance_threshold=0.01,
        random_state=random_state
    )
    X_filtered = preprocessor.global_missingness_filter(X)

    # Create CV splits (same for all models)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)
    cv_splits = list(cv.split(X_filtered, y))

    print(f"\nCross-validation setup:")
    print(f"  Folds: {N_FOLDS}")
    print(f"  Total samples: {len(y)}")
    print(f"  Positive rate: {y.mean():.1%}")

    model_list = models if models is not None else MODELS
    results = {}

    for model_name in model_list:
        best_k, best_results = run_feature_selection_sweep(
            X_filtered, y, model_name, preprocessor, cv_splits,
            k_values=K_VALUES, random_state=random_state
        )

        best_results['cohort'] = cohort

        # DXL-style: output_dir/cohort/model_name/ ; else legacy output_dir/cohort_model_name/
        if use_dxl_layout:
            output_subdir = Path(output_dir) / cohort / model_name
        else:
            output_subdir = Path(output_dir) / f"{cohort}_{model_name}"
        output_subdir.mkdir(parents=True, exist_ok=True)

        results_path = output_subdir / "cv_results.json"
        with open(results_path, 'w') as f:
            json.dump(convert_to_serializable(best_results), f, indent=2)

        print(f"\n  Saved: {results_path}")

        results[model_name] = best_results

    return results


def generate_summary_table(
    all_results: Dict[str, Dict[str, Dict]],
    output_path: str,
    dxl_style: bool = True,
):
    """
    Generate comparison summary table.
    If dxl_style=True, columns match dxl: Cohort, Model, Mean CV AUC, Pooled AUC,
    95% CI, Sensitivity, Specificity, F1, Brier Score, N Features.
    """
    rows = []

    for cohort, cohort_results in all_results.items():
        for model_name, results in cohort_results.items():
            if dxl_style:
                row = {
                    'Cohort': cohort.upper(),
                    'Model': results['model_display_name'],
                    'Mean CV AUC': f"{results['mean_auc']:.3f} ± {results['std_auc']:.3f}",
                    'Pooled AUC': f"{results['pooled_auc']:.3f}",
                    '95% CI': f"({results['pooled_auc_ci_lower']:.3f}, {results['pooled_auc_ci_upper']:.3f})",
                    'Sensitivity': f"{results['pooled_metrics']['sensitivity']:.3f}",
                    'Specificity': f"{results['pooled_metrics']['specificity']:.3f}",
                    'F1': f"{results['pooled_metrics']['f1']:.3f}",
                    'Brier Score': f"{results['pooled_metrics']['brier_score']:.3f}",
                    'N Features': results['k_features']
                }
            else:
                row = {
                    'Cohort': cohort.upper(),
                    'Model': results['model_display_name'],
                    'Mean CV AUC': f"{results['mean_auc']:.3f} ± {results['std_auc']:.3f}",
                    'Pooled AUC': f"{results['pooled_auc']:.3f}",
                    '95% CI': f"({results['pooled_auc_ci_lower']:.3f}, {results['pooled_auc_ci_upper']:.3f})",
                    'Sensitivity @ 70% Spec': f"{results['pooled_metrics']['sensitivity_at_70pct_specificity']:.3f}",
                    'Sensitivity @ 80% Spec': f"{results['pooled_metrics']['sensitivity_at_80pct_specificity']:.3f}",
                    'Sensitivity (Youden)': f"{results['pooled_metrics']['sensitivity']:.3f}",
                    'Specificity (Youden)': f"{results['pooled_metrics']['specificity']:.3f}",
                    'F1': f"{results['pooled_metrics']['f1']:.3f}",
                    'Brier Score': f"{results['pooled_metrics']['brier_score']:.3f}",
                    'N Features': results['k_features']
                }
            rows.append(row)

    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(output_path, index=False)

    print(f"\n{'='*60}")
    print("SUMMARY COMPARISON TABLE")
    print(f"{'='*60}")
    print(df_summary.to_string(index=False))
    print(f"\nSaved to: {output_path}")

    return df_summary


def main():
    parser = argparse.ArgumentParser(
        description='Run POAF Smart ECG Traditional ML Baseline'
    )
    parser.add_argument(
        '--cohort',
        type=str,
        choices=['cabg', 'valve', 'all', 'full'],
        default='all',
        help='Cohort to run: cabg, valve, all (cabg+valve separately), or full (all patients combined)'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='merged_ecg_medical_data_reordered.csv',
        help='Path to data CSV (merged CSV or data/Features_new.csv for updated features)'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['lr', 'rf', 'xgb', 'all'],
        default='all',
        help='Model to run: lr, rf, xgb, or all (use xgb for Features_new pipeline to match dxl)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs',
        help='Output directory'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    data_path = script_dir / args.data
    output_dir = script_dir / args.output_dir

    # Detect Features_new.csv: use load_data_features_new and merge with labels
    use_features_new = Path(args.data).name == 'Features_new.csv'

    if use_features_new:
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        # Full cohort: merge with cohort_all.csv (5k+ subjects) to match CNN full dataset
        if args.cohort == 'full':
            df = load_data_features_new_full(str(data_path), repo_root=script_dir.parent)
        else:
            df = load_data_features_new(str(data_path))
    else:
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        df = load_data(str(data_path))

    models = [args.model] if args.model != 'all' else None  # None => use MODELS

    print(f"POAF Smart ECG Traditional ML Baseline Pipeline")
    print(f"=" * 60)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Random seed: {args.seed}")
    print(f"Data: {data_path}" + (" (Features_new)" if use_features_new else ""))
    print(f"Output dir: {output_dir}")
    if models:
        print(f"Models: {models}")
    else:
        print(f"Models: {MODELS}")

    all_results = {}
    if args.cohort == 'all':
        cohorts_to_run = ['cabg', 'valve']
    elif args.cohort == 'full':
        cohorts_to_run = ['full']
    else:
        cohorts_to_run = [args.cohort]

    for cohort in cohorts_to_run:
        all_results[cohort] = run_cohort_pipeline(
            cohort=cohort,
            df=df,
            output_dir=str(output_dir),
            random_state=args.seed,
            use_features_new=use_features_new,
            models=models,
            use_dxl_layout=True,
        )

    # DXL-style summary: output_dir/summary.csv
    summary_path = output_dir / "summary.csv"
    generate_summary_table(all_results, str(summary_path), dxl_style=True)

    print(f"\n{'='*60}")
    print("Pipeline completed successfully!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

