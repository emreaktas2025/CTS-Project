#!/usr/bin/env python3
"""
Full Cross-Validation Pipeline for POAF Prediction.

Runs patient-level 5-fold stratified CV for CABG and Valve cohorts,
generating all outputs matching the notebook results.

Usage:
    # Run both cohorts with full outputs
    python scripts/run_cv_full_pipeline.py --cohorts cabg valve --output_dir output_cv_full
    
    # Run single cohort
    python scripts/run_cv_full_pipeline.py --cohorts cabg --output_dir output_cv_cabg
    
    # Load existing results and regenerate outputs only
    python scripts/run_cv_full_pipeline.py --cohorts cabg valve --load_existing --output_dir output_cv_full
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.patient_level_cv import patient_level_median_beat_cv
from src.data_utils import load_cohort_data
from scripts.visualization_utils import generate_all_visualizations
from scripts.analysis_utils import (
    generate_all_analysis_outputs,
    compare_cohorts,
    generate_text_report
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_existing_results(results_dir: str, cohort_name: str) -> dict:
    """Load existing CV results from a directory."""
    cv_results_path = Path(results_dir) / f"crossval_median_beat_{cohort_name}" / "cv_results.json"
    
    if not cv_results_path.exists():
        # Try alternate path structure
        cv_results_path = Path(results_dir) / "cv_results.json"
    
    if not cv_results_path.exists():
        raise FileNotFoundError(f"Could not find cv_results.json in {results_dir}")
    
    with open(cv_results_path, 'r') as f:
        cv_results = json.load(f)
    
    logger.info(f"Loaded existing results from {cv_results_path}")
    return cv_results


def run_cohort_cv(
    cohort_name: str,
    labels_csv: str,
    xml_dir: str,
    output_dir: str,
    n_folds: int = 5,
    batch_size: int = 16,
    num_epochs: int = 50,
    lr: float = 2e-4,
    weight_decay: float = 5e-4,
    use_comprehensive_features: bool = True
) -> dict:
    """
    Run patient-level cross-validation for a single cohort.
    
    Returns CV results dictionary with predictions and metrics.
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Running CV for {cohort_name.upper()} cohort")
    logger.info(f"{'='*80}")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Configure window based on cohort
    if cohort_name.lower() == 'valve':
        pre_ms = 600.0  # Better P-wave capture for Valve
        post_ms = 400.0
    else:
        pre_ms = 400.0
        post_ms = 400.0
    
    # Run cross-validation
    cv_results = patient_level_median_beat_cv(
        labels_csv_path=labels_csv,
        cohort_name=cohort_name.lower(),
        n_folds=n_folds,
        batch_size=batch_size,
        num_epochs=num_epochs,
        lr=lr,
        weight_decay=weight_decay,
        xml_dir=xml_dir,
        pre_ms=pre_ms,
        post_ms=post_ms,
        target_sampling_rate=500.0,
        device=device,
        output_dir=output_dir,
        random_seed=42,
        use_fiducial_features=True,
        use_clinical_features=True,
        use_comprehensive_features=use_comprehensive_features
    )
    
    return cv_results


def generate_outputs(
    cv_results: dict,
    cohort_name: str,
    output_dir: str,
    labels_csv: str
) -> None:
    """Generate all visualizations and analysis outputs for a cohort."""
    
    # Create output directories
    figures_dir = Path(output_dir) / f"{cohort_name.lower()}_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Try to load demographic data for subgroup analysis
    ages = None
    sexes = None
    try:
        df = load_cohort_data(labels_csv, cohort_name.lower(), validate_xml=False)
        if 'age_at_surgery' in df.columns:
            ages = df['age_at_surgery'].values
        if 'gender' in df.columns:
            sexes = df['gender'].values
    except Exception as e:
        logger.warning(f"Could not load demographics: {e}")
    
    # Generate visualizations
    logger.info(f"Generating visualizations for {cohort_name}...")
    generate_all_visualizations(
        cv_results=cv_results,
        cohort_name=cohort_name.upper(),
        output_dir=str(figures_dir)
    )
    
    # Generate analysis outputs
    logger.info(f"Generating analysis outputs for {cohort_name}...")
    generate_all_analysis_outputs(
        cv_results=cv_results,
        cohort_name=cohort_name.upper(),
        output_dir=str(output_dir),
        ages=ages,
        sexes=sexes
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run POAF Cross-Validation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--cohorts',
        nargs='+',
        choices=['cabg', 'valve', 'both'],
        default=['cabg', 'valve'],
        help='Cohorts to run (default: cabg valve)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='output_cv_final',
        help='Base output directory (default: output_cv_final)'
    )
    
    parser.add_argument(
        '--labels_dir',
        type=str,
        default='data',
        help='Directory containing labels CSV files (default: data)'
    )
    
    parser.add_argument(
        '--xml_dir',
        type=str,
        default=None,
        help='Base directory for XML files (default: auto-detect from labels)'
    )
    
    parser.add_argument(
        '--n_folds',
        type=int,
        default=5,
        help='Number of CV folds (default: 5)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size (default: 16)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Max epochs per fold (default: 50)'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=2e-4,
        help='Learning rate (default: 2e-4)'
    )
    
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=5e-4,
        help='Weight decay (default: 5e-4)'
    )
    
    parser.add_argument(
        '--load_existing',
        action='store_true',
        help='Load existing results and regenerate outputs only'
    )
    
    parser.add_argument(
        '--existing_cabg_dir',
        type=str,
        default=None,
        help='Directory with existing CABG results (for --load_existing)'
    )
    
    parser.add_argument(
        '--existing_valve_dir',
        type=str,
        default=None,
        help='Directory with existing Valve results (for --load_existing)'
    )
    
    parser.add_argument(
        '--no_comprehensive_features',
        action='store_true',
        help='Ablation: use ECG + age + sex only (no 62 extracted features)'
    )
    
    args = parser.parse_args()
    
    # Resolve cohorts
    cohorts = args.cohorts
    if 'both' in cohorts:
        cohorts = ['cabg', 'valve']
    
    # Setup paths
    base_path = Path(__file__).parent.parent.parent
    labels_dir = base_path / args.labels_dir
    output_dir = base_path / 'deep_learning' / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Labels paths
    cabg_labels = str(base_path / 'data' / 'processed' / 'labels.csv')
    valve_labels = str(base_path / 'data' / 'processed' / 'labels.csv')
    
    logger.info(f"\n{'='*80}")
    logger.info("POAF Cross-Validation Pipeline")
    logger.info(f"{'='*80}")
    logger.info(f"Cohorts: {cohorts}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Load existing: {args.load_existing}")
    logger.info(f"Use comprehensive features: {not args.no_comprehensive_features}")
    
    results = {}
    
    # Process each cohort
    for cohort in cohorts:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing {cohort.upper()} cohort")
        logger.info(f"{'='*80}")
        
        cohort_output_dir = output_dir / f"{cohort}_results"
        cohort_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Labels file
        labels_csv = cabg_labels if cohort == 'cabg' else valve_labels
        
        if args.load_existing:
            # Load existing results
            existing_dir = (
                args.existing_cabg_dir if cohort == 'cabg' else args.existing_valve_dir
            )
            if existing_dir is None:
                # Try default paths
                existing_dir = str(base_path / 'deep_learning' / f'output_cv_{cohort}_final')
            
            try:
                cv_results = load_existing_results(existing_dir, cohort)
            except FileNotFoundError:
                logger.warning(f"Could not load existing results for {cohort}, skipping")
                continue
        else:
            # Run CV
            cv_results = run_cohort_cv(
                cohort_name=cohort,
                labels_csv=labels_csv,
                xml_dir=args.xml_dir,
                output_dir=str(cohort_output_dir),
                n_folds=args.n_folds,
                batch_size=args.batch_size,
                num_epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                use_comprehensive_features=not args.no_comprehensive_features
            )
        
        # Store results
        results[cohort] = cv_results
        
        # Generate outputs
        generate_outputs(
            cv_results=cv_results,
            cohort_name=cohort,
            output_dir=str(cohort_output_dir),
            labels_csv=labels_csv
        )
    
    # Generate comparison and final report if both cohorts were processed
    if 'cabg' in results and 'valve' in results:
        logger.info(f"\n{'='*80}")
        logger.info("Generating cohort comparison and final report")
        logger.info(f"{'='*80}")
        
        # Statistical comparison
        comparison = compare_cohorts(results['cabg'], results['valve'])
        
        # Print comparison
        if 'error' not in comparison:
            print(f"\n{'='*60}")
            print("Statistical Comparison: CABG vs Valve")
            print(f"{'='*60}")
            print(f"\nCABG AUC: {comparison['cabg_auc_mean']:.4f} ± {comparison['cabg_auc_std']:.4f}")
            print(f"Valve AUC: {comparison['valve_auc_mean']:.4f} ± {comparison['valve_auc_std']:.4f}")
            print(f"\n{comparison['test_type']}:")
            print(f"  t-statistic: {comparison['t_statistic']:.4f}")
            print(f"  p-value: {comparison['p_value']:.4f}")
            print(f"  Significant: {'Yes' if comparison['significant'] else 'No'} (α=0.05)")
            print(f"\nEffect Size (Cohen's d): {comparison['cohens_d']:.4f}")
            print(f"  Interpretation: {comparison['effect_size_interpretation']}")
            print(f"{'='*60}\n")
        
        # Save comparison
        comparison_path = output_dir / "cohort_comparison.json"
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        logger.info(f"Saved comparison to {comparison_path}")
        
        # Generate final report
        report_path = output_dir / "final_report.txt"
        generate_text_report(
            results_cabg=results['cabg'],
            results_valve=results['valve'],
            comparison=comparison,
            save_path=str(report_path)
        )
    
    # Print final summary
    print(f"\n{'='*80}")
    print("CROSS-VALIDATION COMPLETE")
    print(f"{'='*80}")
    
    for cohort, cv_results in results.items():
        mean_auc = cv_results.get('mean_auc', 0)
        std_auc = cv_results.get('std_auc', 0)
        pooled_auc = cv_results.get('pooled_auc', 0)
        
        print(f"\n{cohort.upper()} Cohort:")
        print(f"  Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"  Pooled AUC: {pooled_auc:.4f}")
        
        pooled_metrics = cv_results.get('pooled_metrics', {})
        sens_70 = pooled_metrics.get('sensitivity_at_70pct_specificity', 0)
        sens_80 = pooled_metrics.get('sensitivity_at_80pct_specificity', 0)
        print(f"  Sensitivity @ 70% Specificity: {sens_70:.4f}")
        print(f"  Sensitivity @ 80% Specificity: {sens_80:.4f}")
    
    print(f"\nResults saved to: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

