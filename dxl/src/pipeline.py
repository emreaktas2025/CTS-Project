"""
POAF DXL baseline pipeline: load data, run CV per cohort/model, save results.

Single entry point run_pipeline(config) used by run_dxl_baseline.py.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .data_loader import load_data, get_cohort_data
from .preprocessing import Preprocessor
from .feature_selection import select_features_for_fold
from .models import get_model, get_model_display_name, compute_pos_weight
from .evaluation import Evaluator, compute_cv_summary, convert_to_serializable

logger = logging.getLogger(__name__)


def run_cv_for_k(
    X: pd.DataFrame,
    y: pd.Series,
    k_features: int,
    model_name: str,
    preprocessor: Preprocessor,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_folds: int,
    random_state: int,
) -> Tuple[float, Dict[str, Any]]:
    """Run cross-validation for one K and one model. Returns (mean_auc, results_dict)."""
    evaluator = Evaluator(random_state=random_state)
    fold_aucs = []
    fold_metrics = []
    y_true_all = []
    y_prob_all = []
    positives_per_fold = []
    selected_features_all = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
        X_train_raw = X.iloc[train_idx]
        X_val_raw = X.iloc[val_idx]
        y_train = y.iloc[train_idx].values
        y_val = y.iloc[val_idx].values
        positives_per_fold.append(int(np.sum(y_val)))

        fold_preprocessor = Preprocessor(
            missing_threshold=preprocessor.missing_threshold,
            variance_threshold=preprocessor.variance_threshold,
            random_state=random_state,
        )
        X_train_prep = fold_preprocessor.fit_transform(X_train_raw)
        X_val_prep = fold_preprocessor.transform(X_val_raw)
        feature_names = fold_preprocessor.get_feature_names()

        X_train_sel, X_val_sel, selected_features, _ = select_features_for_fold(
            X_train_prep, y_train, X_val_prep,
            feature_names=feature_names,
            top_k=k_features,
            random_state=random_state,
        )
        selected_features_all.append(selected_features)

        if model_name == 'xgb':
            pos_weight = compute_pos_weight(y_train)
            model = get_model(model_name, random_state=random_state, pos_weight=pos_weight)
        else:
            model = get_model(model_name, random_state=random_state)
        model.fit(X_train_sel, y_train)

        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_val_sel)[:, 1]
        else:
            y_prob = model.predict(X_val_sel)

        fold_metric = evaluator.compute_fold_metrics(y_val, y_prob)
        fold_aucs.append(fold_metric['auc_roc'])
        fold_metrics.append({
            'fold': fold_idx + 1,
            'val_auc': fold_metric['auc_roc'],
            'val_metrics': fold_metric,
        })
        y_true_all.extend(y_val.tolist())
        y_prob_all.extend(y_prob.tolist())

    y_true_all = np.array(y_true_all)
    y_prob_all = np.array(y_prob_all)
    cv_summary = compute_cv_summary(
        fold_aucs=fold_aucs,
        y_true_pooled=y_true_all,
        y_prob_pooled=y_prob_all,
        positives_per_fold=positives_per_fold,
        evaluator=evaluator,
    )
    results = {
        'n_folds': n_folds,
        'k_features': k_features,
        'model': model_name,
        'model_display_name': get_model_display_name(model_name),
        **cv_summary,
        'fold_metrics': fold_metrics,
        'selected_features': selected_features_all[0],
    }
    return cv_summary['mean_auc'], results


def run_feature_selection_sweep(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    preprocessor: Preprocessor,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    config: Config,
) -> Tuple[int, Dict[str, Any]]:
    """Sweep K values for one model; return (best_k, best_results)."""
    logger.info("Feature selection sweep for %s", get_model_display_name(model_name))
    best_k = None
    best_auc = -1
    best_results = None

    for k in config.k_values:
        mean_auc, results = run_cv_for_k(
            X, y, k, model_name, preprocessor, cv_splits,
            n_folds=config.n_folds,
            random_state=config.seed,
        )
        logger.info("  K=%d: Mean AUC = %.4f ± %.4f", k, mean_auc, results['std_auc'])
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_k = k
            best_results = results

    logger.info("  Best K = %s (AUC = %.4f)", best_k, best_auc)
    return best_k, best_results


def run_cohort_pipeline(config: Config, df: pd.DataFrame, cohort: str) -> Dict[str, Dict]:
    """Run full pipeline for one cohort: filter, preprocess, CV, save per model."""
    logger.info("Running pipeline for %s cohort", cohort.upper())
    X, y = get_cohort_data(df, cohort, cnn_labels_dir=None)

    preprocessor = Preprocessor(
        missing_threshold=config.missing_threshold,
        variance_threshold=config.variance_threshold,
        random_state=config.seed,
    )
    X_filtered = preprocessor.global_missingness_filter(X)
    cv = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.seed)
    cv_splits = list(cv.split(X_filtered, y))

    logger.info("CV setup: %d folds, %d samples, POAF rate %.1f%%",
                config.n_folds, len(y), y.mean() * 100)

    results = {}
    output_dir = Path(config.output_dir)
    for model_name in config.models:
        best_k, best_results = run_feature_selection_sweep(
            X_filtered, y, model_name, preprocessor, cv_splits, config,
        )
        best_results['cohort'] = cohort
        out_sub = output_dir / cohort / model_name
        out_sub.mkdir(parents=True, exist_ok=True)
        results_path = out_sub / "cv_results.json"
        with open(results_path, 'w') as f:
            json.dump(convert_to_serializable(best_results), f, indent=2)
        logger.info("Saved %s", results_path)
        results[model_name] = best_results
    return results


def generate_summary_table(all_results: Dict[str, Dict[str, Dict]], output_path: str) -> pd.DataFrame:
    """Write summary CSV and return the DataFrame."""
    rows = []
    for cohort, cohort_results in all_results.items():
        for model_name, res in cohort_results.items():
            rows.append({
                'Cohort': cohort.upper(),
                'Model': res['model_display_name'],
                'Mean CV AUC': f"{res['mean_auc']:.3f} ± {res['std_auc']:.3f}",
                'Pooled AUC': f"{res['pooled_auc']:.3f}",
                '95% CI': f"({res['pooled_auc_ci_lower']:.3f}, {res['pooled_auc_ci_upper']:.3f})",
                'Sensitivity': f"{res['pooled_metrics']['sensitivity']:.3f}",
                'Specificity': f"{res['pooled_metrics']['specificity']:.3f}",
                'F1': f"{res['pooled_metrics']['f1']:.3f}",
                'Brier Score': f"{res['pooled_metrics']['brier_score']:.3f}",
                'N Features': res['k_features'],
            })
    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(output_path, index=False)
    logger.info("Summary saved to %s", output_path)
    return df_summary


def run_pipeline(config: Config) -> Dict[str, Dict[str, Dict]]:
    """
    Load data, run cohort pipelines, write summary.
    Returns all_results[cohort][model] for callers that need it.
    """
    df = load_data(
        data_source=config.data_source,
        data_path=config.data_path or None,
        data_dir=config.data_dir or None,
        labels_path=config.labels_path or None,
        include_global=False,
    )

    if config.cohort == 'all':
        cohorts_to_run = ['cabg', 'valve']
    elif config.cohort == 'full':
        cohorts_to_run = ['full']
    else:
        cohorts_to_run = [config.cohort]
    all_results = {}
    for cohort in cohorts_to_run:
        all_results[cohort] = run_cohort_pipeline(config, df, cohort)

    summary_path = Path(config.output_dir) / "summary.csv"
    generate_summary_table(all_results, str(summary_path))
    return all_results
