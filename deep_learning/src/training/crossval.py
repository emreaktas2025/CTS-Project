"""
K-fold cross-validation for POAF prediction.
"""

import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import List, Dict, Tuple, Optional
import os
import json
import logging
from datetime import datetime
import gc

from ..model.cnn_transformer import CNNTransformer
from ..model.ecg_cnn_encoder import ECGCNNEncoder
from ..model.median_beat_cnn import MedianBeatECGCNN, HybridMedianBeatECGCNN
from ..dataset import ECGDataset, MedianBeatECGDataset, create_dataloaders
from ..evaluation import evaluate_patient_level, evaluate_both_aggregations
from .train import train_model
from .metrics import evaluate_model, plot_roc_curve, plot_pr_curve, calculate_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def stratified_kfold_cv(
    xml_paths: List[str],
    labels: List[int],
    n_splits: int = 5,
    batch_size: int = 32,
    num_epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    xml_dir: Optional[str] = None,
    target_length: Optional[int] = None,
    normalize: bool = True,
    apply_filter: bool = True,
    device: Optional[torch.device] = None,
    output_dir: str = "output",
    random_seed: int = 42,
    use_windows: bool = True,
    window_size: int = 800,
    window_stride: int = 200,
    **model_kwargs
) -> Dict:
    """
    Perform stratified k-fold cross-validation.
    
    Args:
        xml_paths: List of XML file paths
        labels: List of labels
        n_splits: Number of folds
        batch_size: Batch size
        num_epochs: Number of epochs per fold
        lr: Learning rate
        weight_decay: Weight decay
        xml_dir: Base directory for XML files
        target_length: Target length for each lead
        normalize: Whether to normalize
        apply_filter: Whether to apply filter
        device: Device to train on
        output_dir: Output directory
        random_seed: Random seed
        **model_kwargs: Additional model arguments
        
    Returns:
        Dictionary with CV results
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Starting {n_splits}-fold stratified cross-validation")
    logger.info(f"Total samples: {len(xml_paths)}")
    logger.info(f"Label distribution: {np.bincount(np.array(labels))}")
    
    # Create output directories
    cv_output_dir = os.path.join(output_dir, "crossval")
    os.makedirs(cv_output_dir, exist_ok=True)
    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Stratified k-fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    
    fold_results = []
    all_test_probas = []
    all_test_labels = []
    
    for fold_idx, (train_indices, test_indices) in enumerate(skf.split(xml_paths, labels)):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{n_splits}")
        logger.info(f"{'='*60}")
        
        # Split data
        train_xmls = [xml_paths[i] for i in train_indices]
        train_labels = [labels[i] for i in train_indices]
        test_xmls = [xml_paths[i] for i in test_indices]
        test_labels = [labels[i] for i in test_indices]
        
        # Further split train into train/val
        n_train = len(train_xmls)
        n_val = int(n_train * 0.15)
        val_indices = np.random.choice(n_train, n_val, replace=False)
        train_indices_fold = np.setdiff1d(np.arange(n_train), val_indices)
        
        train_xmls_fold = [train_xmls[i] for i in train_indices_fold]
        train_labels_fold = [train_labels[i] for i in train_indices_fold]
        val_xmls_fold = [train_xmls[i] for i in val_indices]
        val_labels_fold = [train_labels[i] for i in val_indices]
        
        # Create datasets
        train_dataset = ECGDataset(
            xml_paths=train_xmls_fold,
            labels=train_labels_fold,
            xml_dir=xml_dir,
            target_length=target_length,
            normalize=normalize,
            apply_filter=apply_filter,
            augment=True,
            sampling_rate=500.0,
            use_windows=use_windows,
            window_size=window_size,
            window_stride=window_stride
        )
        
        val_dataset = ECGDataset(
            xml_paths=val_xmls_fold,
            labels=val_labels_fold,
            xml_dir=xml_dir,
            target_length=target_length,
            normalize=normalize,
            apply_filter=apply_filter,
            augment=False,
            sampling_rate=500.0,
            use_windows=use_windows,
            window_size=window_size,
            window_stride=window_stride
        )
        
        test_dataset = ECGDataset(
            xml_paths=test_xmls,
            labels=test_labels,
            xml_dir=xml_dir,
            target_length=target_length,
            normalize=normalize,
            apply_filter=apply_filter,
            augment=False,
            sampling_rate=500.0,
            use_windows=use_windows,
            window_size=window_size,
            window_stride=window_stride
        )
        
        # Create dataloaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        
        # Create model - adjust target_length based on windows
        model_kwargs_copy = model_kwargs.copy()
        if use_windows:
            model_kwargs_copy['target_length'] = window_size
        elif model_kwargs_copy.get('target_length') is None:
            model_kwargs_copy['target_length'] = target_length if target_length else 5000
        
        model = CNNTransformer(**model_kwargs_copy)
        
        # Train
        fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            save_dir=fold_save_dir,
            early_stopping_patience=10
        )
        
        # Evaluate on test set
        test_metrics, y_true, y_pred, y_proba = evaluate_model(model, test_loader, device)
        
        logger.info(f"\nFold {fold_idx + 1} Test Results:")
        for key, value in test_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Store results
        fold_results.append({
            'fold': fold_idx + 1,
            'test_metrics': test_metrics,
            'history': history
        })
        
        # Collect predictions for overall metrics (convert to list to save memory)
        all_test_probas.extend(y_proba.tolist())
        all_test_labels.extend(y_true.tolist())
        
        # Plot curves for this fold
        plot_roc_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"roc_curve_fold_{fold_idx + 1}.png"),
            title=f"ROC Curve - Fold {fold_idx + 1}"
        )
        plot_pr_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"pr_curve_fold_{fold_idx + 1}.png"),
            title=f"PR Curve - Fold {fold_idx + 1}"
        )
        
        # Clear model and data from memory after each fold
        del model, train_dataset, val_dataset, test_dataset
        del train_loader, val_loader, test_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    # Calculate overall metrics
    all_test_probas = np.array(all_test_probas)
    all_test_labels = np.array(all_test_labels)
    all_test_preds = (all_test_probas >= 0.5).astype(int)
    
    overall_metrics = calculate_metrics(all_test_labels, all_test_preds, all_test_probas)
    
    # Calculate mean and std across folds
    metric_names = ['auc_roc', 'auc_pr', 'accuracy', 'sensitivity', 'specificity', 'precision', 'f1']
    fold_metrics_summary = {metric: [] for metric in metric_names}
    
    for fold_result in fold_results:
        for metric in metric_names:
            if metric in fold_result['test_metrics']:
                fold_metrics_summary[metric].append(fold_result['test_metrics'][metric])
    
    cv_summary = {
        'n_splits': n_splits,
        'overall_metrics': overall_metrics,
        'fold_metrics': {metric: {
            'mean': np.mean(fold_metrics_summary[metric]),
            'std': np.std(fold_metrics_summary[metric]),
            'values': fold_metrics_summary[metric]
        } for metric in metric_names if len(fold_metrics_summary[metric]) > 0}
    }
    
    # Save results
    results_path = os.path.join(cv_output_dir, "cv_results.json")
    with open(results_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
        # Plot overall curves
    plot_roc_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "roc_curve_overall.png"),
        title="ROC Curve - Overall (All Folds)"
    )
    plot_pr_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "pr_curve_overall.png"),
        title="PR Curve - Overall (All Folds)"
    )
    
    # Memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("Cross-Validation Summary")
    logger.info(f"{'='*60}")
    logger.info(f"\nOverall Metrics (All Folds Combined):")
    for key, value in overall_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    logger.info(f"\nMean ± Std across {n_splits} folds:")
    for metric, stats in cv_summary['fold_metrics'].items():
        logger.info(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    return cv_summary


def patient_level_cv(
    train_val_df: pd.DataFrame,
    cv_splits: List[Dict[str, List[str]]],
    batch_size: int = 32,
    num_epochs: int = 50,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    xml_dir: Optional[str] = None,
    target_length: int = 1200,
    window_size: int = 600,
    window_stride: int = 200,
    normalize: bool = True,
    apply_filter: bool = True,
    device: Optional[torch.device] = None,
    output_dir: str = "output",
    model_type: str = "ecg_cnn_encoder",
    use_beat_windows: bool = False,
    beat_window_size: int = 600,
    use_patient_level_loss: bool = False
) -> Dict:
    """
    Perform patient-level cross-validation with window-to-patient aggregation.
    
    Args:
        train_val_df: DataFrame with columns: patient_id, label, xml_path
        cv_splits: List of CV split dictionaries from create_cv_splits()
        batch_size: Batch size
        num_epochs: Number of epochs per fold
        lr: Learning rate
        weight_decay: Weight decay
        xml_dir: Base directory for XML files
        target_length: Target ECG length
        window_size: Window size
        window_stride: Window stride
        normalize: Whether to normalize
        apply_filter: Whether to apply filter
        device: Device to train on
        output_dir: Output directory
        model_type: Model type ('ecg_cnn_encoder' or 'cnn_transformer')
        
    Returns:
        Dictionary with CV results (patient-level metrics)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Starting patient-level {len(cv_splits)}-fold cross-validation")
    logger.info(f"Total patients: {len(train_val_df['patient_id'].unique())}")
    
    # Create output directories
    cv_output_dir = os.path.join(output_dir, "crossval_patient_level")
    os.makedirs(cv_output_dir, exist_ok=True)
    metrics_dir = os.path.join(output_dir, "metrics_patient_level")
    os.makedirs(metrics_dir, exist_ok=True)
    
    fold_results = []
    all_test_patient_probs_mean = []
    all_test_patient_probs_max = []
    all_test_patient_labels = []
    
    for split in cv_splits:
        fold_idx = split['fold'] - 1
        train_patient_ids = split['train_patient_ids']
        val_patient_ids = split['val_patient_ids']
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{len(cv_splits)}")
        logger.info(f"{'='*60}")
        
        # Get data for this fold
        train_df = train_val_df[train_val_df['patient_id'].isin(train_patient_ids)].copy()
        val_df = train_val_df[train_val_df['patient_id'].isin(val_patient_ids)].copy()
        
        train_xmls = train_df['xml_path'].tolist()
        train_labels = train_df['label'].tolist()
        train_patient_ids_list = train_df['patient_id'].tolist()
        
        val_xmls = val_df['xml_path'].tolist()
        val_labels = val_df['label'].tolist()
        val_patient_ids_list = val_df['patient_id'].tolist()
        
        # Create datasets with enhanced preprocessing
        use_windows = not use_beat_windows
        train_dataset = ECGDataset(
            xml_paths=train_xmls,
            labels=train_labels,
            xml_dir=xml_dir,
            target_length=target_length,
            normalize=normalize,
            apply_filter=apply_filter,
            augment=True,
            sampling_rate=500.0,
            use_windows=use_windows,
            window_size=window_size,
            window_stride=window_stride,
            use_enhanced_preprocessing=True,
            use_beat_features=False,
            use_beat_windows=use_beat_windows,
            beat_window_size=beat_window_size
        )
        
        val_dataset = ECGDataset(
            xml_paths=val_xmls,
            labels=val_labels,
            xml_dir=xml_dir,
            target_length=target_length,
            normalize=normalize,
            apply_filter=apply_filter,
            augment=False,
            sampling_rate=500.0,
            use_windows=use_windows,
            window_size=window_size,
            window_stride=window_stride,
            use_enhanced_preprocessing=True,
            use_beat_features=False,
            use_beat_windows=use_beat_windows,
            beat_window_size=beat_window_size
        )
        
        # Create dataloaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        
        # Create model
        if model_type == "ecg_cnn_encoder":
            model = ECGCNNEncoder(in_channels=12, dropout=0.3)
        else:
            model = CNNTransformer(in_channels=12, target_length=window_size, use_transformer=False)
        
        # Train with focal loss
        fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            save_dir=fold_save_dir,
            early_stopping_patience=10,
            use_focal_loss=True,
            focal_alpha=0.3,  # Conservative alpha to prevent collapse
            focal_gamma=1.5,
            scheduler_type="plateau",  # Use plateau scheduler
            use_patient_level_loss=use_patient_level_loss
        )
        
        # Evaluate at patient level
        results = evaluate_both_aggregations(
            model, val_loader, device, patient_ids=val_patient_ids_list
        )
        
        # Mean aggregation metrics
        metrics_mean = results['mean']['metrics']
        probs_mean = results['mean']['patient_probs']
        labels_mean = results['mean']['patient_labels']
        
        # Max aggregation metrics
        metrics_max = results['max']['metrics']
        probs_max = results['max']['patient_probs']
        
        logger.info(f"\nFold {fold_idx + 1} Patient-Level Results (Mean Aggregation):")
        for key, value in metrics_mean.items():
            if isinstance(value, (int, float)):
                logger.info(f"  {key}: {value:.4f}")
        
        logger.info(f"\nFold {fold_idx + 1} Patient-Level Results (Max Aggregation):")
        for key, value in metrics_max.items():
            if isinstance(value, (int, float)):
                logger.info(f"  {key}: {value:.4f}")
        
        # Store results
        fold_results.append({
            'fold': fold_idx + 1,
            'test_metrics_mean': metrics_mean,
            'test_metrics_max': metrics_max,
            'history': history
        })
        
        # Collect predictions for overall metrics
        all_test_patient_probs_mean.extend(probs_mean.tolist())
        all_test_patient_probs_max.extend(probs_max.tolist())
        all_test_patient_labels.extend(labels_mean.tolist())
        
        # Clear model and data from memory after each fold
        del model, train_dataset, val_dataset, test_dataset
        del train_loader, val_loader, test_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        # Plot curves for this fold (mean aggregation)
        plot_roc_curve(
            labels_mean, probs_mean,
            save_path=os.path.join(metrics_dir, f"roc_curve_fold_{fold_idx + 1}_mean.png"),
            title=f"ROC Curve - Fold {fold_idx + 1} (Mean Aggregation)"
        )
        plot_pr_curve(
            labels_mean, probs_mean,
            save_path=os.path.join(metrics_dir, f"pr_curve_fold_{fold_idx + 1}_mean.png"),
            title=f"PR Curve - Fold {fold_idx + 1} (Mean Aggregation)"
        )
    
    # Calculate overall metrics (mean aggregation)
    all_test_patient_probs_mean = np.array(all_test_patient_probs_mean)
    all_test_patient_probs_max = np.array(all_test_patient_probs_max)
    all_test_patient_labels = np.array(all_test_patient_labels)
    all_test_preds_mean = (all_test_patient_probs_mean >= 0.5).astype(int)
    all_test_preds_max = (all_test_patient_probs_max >= 0.5).astype(int)
    
    overall_metrics_mean = calculate_metrics(
        all_test_patient_labels, all_test_preds_mean, all_test_patient_probs_mean
    )
    overall_metrics_max = calculate_metrics(
        all_test_patient_labels, all_test_preds_max, all_test_patient_probs_max
    )
    
    # Calculate mean and std across folds
    metric_names = ['auc_roc', 'auc_pr', 'accuracy', 'sensitivity', 'specificity', 'precision', 'f1']
    fold_metrics_summary_mean = {metric: [] for metric in metric_names}
    fold_metrics_summary_max = {metric: [] for metric in metric_names}
    
    for fold_result in fold_results:
        for metric in metric_names:
            if metric in fold_result['test_metrics_mean']:
                fold_metrics_summary_mean[metric].append(fold_result['test_metrics_mean'][metric])
            if metric in fold_result['test_metrics_max']:
                fold_metrics_summary_max[metric].append(fold_result['test_metrics_max'][metric])
    
    cv_summary = {
        'n_splits': len(cv_splits),
        'aggregation': 'patient_level',
        'overall_metrics_mean': overall_metrics_mean,
        'overall_metrics_max': overall_metrics_max,
        'fold_metrics_mean': {metric: {
            'mean': np.mean(fold_metrics_summary_mean[metric]),
            'std': np.std(fold_metrics_summary_mean[metric]),
            'values': fold_metrics_summary_mean[metric]
        } for metric in metric_names if len(fold_metrics_summary_mean[metric]) > 0},
        'fold_metrics_max': {metric: {
            'mean': np.mean(fold_metrics_summary_max[metric]),
            'std': np.std(fold_metrics_summary_max[metric]),
            'values': fold_metrics_summary_max[metric]
        } for metric in metric_names if len(fold_metrics_summary_max[metric]) > 0}
    }
    
    # Save results
    results_path = os.path.join(cv_output_dir, "cv_results_patient_level.json")
    with open(results_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
    # Plot overall curves
    plot_roc_curve(
        all_test_patient_labels, all_test_patient_probs_mean,
        save_path=os.path.join(metrics_dir, "roc_curve_overall_mean.png"),
        title="ROC Curve - Overall (Mean Aggregation, All Folds)"
    )
    plot_pr_curve(
        all_test_patient_labels, all_test_patient_probs_mean,
        save_path=os.path.join(metrics_dir, "pr_curve_overall_mean.png"),
        title="PR Curve - Overall (Mean Aggregation, All Folds)"
    )
    
    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("Patient-Level Cross-Validation Summary")
    logger.info(f"{'='*60}")
    logger.info(f"\nOverall Metrics - Mean Aggregation (All Folds Combined):")
    for key, value in overall_metrics_mean.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {key}: {value:.4f}")
    
    logger.info(f"\nMean ± Std across {len(cv_splits)} folds - Mean Aggregation:")
    for metric, stats in cv_summary['fold_metrics_mean'].items():
        logger.info(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    return cv_summary


def median_beat_cv(
    xml_paths: List[str],
    labels: List[int],
    patient_ids: Optional[List[str]] = None,
    n_splits: int = 5,
    batch_size: int = 32,
    num_epochs: int = 100,
    lr: float = 5e-4,  # Improved default
    weight_decay: float = 1e-4,
    xml_dir: Optional[str] = None,
    pre_ms: float = 300.0,
    post_ms: float = 500.0,
    target_sampling_rate: Optional[float] = 500.0,
    normalize: bool = True,
    emphasize_atrial_leads: bool = True,
    device: Optional[torch.device] = None,
    output_dir: str = "output",
    random_seed: int = 42,
    use_pwave_features: bool = False,
    cohort: str = "global",
    test_xml_paths: Optional[List[str]] = None,
    test_labels: Optional[List[int]] = None,
    test_patient_ids: Optional[List[str]] = None
) -> Dict:
    """
    Perform stratified patient-level k-fold cross-validation for median-beat CNN.
    
    Args:
        xml_paths: List of XML file paths
        labels: List of labels (0/1)
        patient_ids: List of patient IDs (for patient-level splitting)
        n_splits: Number of folds
        batch_size: Batch size
        num_epochs: Number of epochs per fold
        lr: Learning rate
        weight_decay: Weight decay
        xml_dir: Base directory for XML files
        pre_ms: Milliseconds before R-peak
        post_ms: Milliseconds after R-peak
        target_sampling_rate: Target sampling rate (None = use XML rate)
        normalize: Whether to normalize
        emphasize_atrial_leads: Whether to emphasize atrial leads
        device: Device to train on
        output_dir: Output directory
        random_seed: Random seed
        use_pwave_features: Whether to use P-wave features (hybrid model)
        cohort: Cohort name (for logging)
        
    Returns:
        Dictionary with CV results
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Starting {n_splits}-fold stratified cross-validation for median-beat CNN")
    logger.info(f"Cohort: {cohort}")
    logger.info(f"Total samples: {len(xml_paths)}")
    logger.info(f"Label distribution: {np.bincount(np.array(labels))}")
    logger.info(f"Window: {pre_ms}ms before R + {post_ms}ms after R")
    if target_sampling_rate:
        target_length = int((pre_ms + post_ms) * target_sampling_rate / 1000.0)
        logger.info(f"Target sampling rate: {target_sampling_rate} Hz")
        logger.info(f"Target window length: {target_length} samples")
    
    # Create output directories
    cv_output_dir = os.path.join(output_dir, f"crossval_median_beat_{cohort}")
    os.makedirs(cv_output_dir, exist_ok=True)
    metrics_dir = os.path.join(output_dir, f"metrics_median_beat_{cohort}")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Patient-level stratified k-fold
    # If patient_ids provided, use them for splitting; otherwise use indices
    if patient_ids is not None:
        # Group by patient_id and stratify by label
        df = pd.DataFrame({
            'patient_id': patient_ids,
            'label': labels,
            'xml_path': xml_paths
        })
        
        # Get unique patients with their labels
        patient_df = df.groupby('patient_id')['label'].first().reset_index()
        patient_ids_unique = patient_df['patient_id'].tolist()
        patient_labels_unique = patient_df['label'].tolist()
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        patient_splits = list(skf.split(patient_ids_unique, patient_labels_unique))
    else:
        # Use sample-level splitting (not ideal but works)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        patient_splits = list(skf.split(xml_paths, labels))
        patient_ids_unique = None
    
    fold_results = []
    all_test_probas = []
    all_test_labels = []
    
    for fold_idx, (train_indices, test_indices) in enumerate(patient_splits):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{n_splits}")
        logger.info(f"{'='*60}")
        
        # Split data
        if patient_ids_unique is not None:
            # Patient-level splitting
            train_patient_ids = [patient_ids_unique[i] for i in train_indices]
            test_patient_ids = [patient_ids_unique[i] for i in test_indices]
            
            train_df = df[df['patient_id'].isin(train_patient_ids)].copy()
            test_df = df[df['patient_id'].isin(test_patient_ids)].copy()
            
            train_xmls = train_df['xml_path'].tolist()
            train_labels = train_df['label'].tolist()
            test_xmls = test_df['xml_path'].tolist()
            test_labels = test_df['label'].tolist()
        else:
            # Sample-level splitting
            train_xmls = [xml_paths[i] for i in train_indices]
            train_labels = [labels[i] for i in train_indices]
            test_xmls = [xml_paths[i] for i in test_indices]
            test_labels = [labels[i] for i in test_indices]
        
        # Further split train into train/val (15% for validation)
        n_train = len(train_xmls)
        n_val = int(n_train * 0.15)
        val_indices = np.random.choice(n_train, n_val, replace=False)
        train_indices_fold = np.setdiff1d(np.arange(n_train), val_indices)
        
        train_xmls_fold = [train_xmls[i] for i in train_indices_fold]
        train_labels_fold = [train_labels[i] for i in train_indices_fold]
        val_xmls_fold = [train_xmls[i] for i in val_indices]
        val_labels_fold = [train_labels[i] for i in val_indices]
        
        # Create datasets
        train_dataset = MedianBeatECGDataset(
            xml_paths=train_xmls_fold,
            labels=train_labels_fold,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=normalize,
            emphasize_atrial_leads=emphasize_atrial_leads,
            augment=True,
            use_pwave_features=use_pwave_features
        )
        
        val_dataset = MedianBeatECGDataset(
            xml_paths=val_xmls_fold,
            labels=val_labels_fold,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=normalize,
            emphasize_atrial_leads=emphasize_atrial_leads,
            augment=False,
            use_pwave_features=use_pwave_features
        )
        
        test_dataset = MedianBeatECGDataset(
            xml_paths=test_xmls,
            labels=test_labels,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=normalize,
            emphasize_atrial_leads=emphasize_atrial_leads,
            augment=False,
            use_pwave_features=use_pwave_features
        )
        
        # Create dataloaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        
        # Create model
        if use_pwave_features:
            cnn_model = MedianBeatECGCNN()
            model = HybridMedianBeatECGCNN(cnn_model=cnn_model, pwave_feature_dim=7)
            logger.info("Using HybridMedianBeatECGCNN with P-wave features")
        else:
            model = MedianBeatECGCNN()
            logger.info("Using MedianBeatECGCNN (CNN only)")
        
        # Train with improved hyperparameters
        fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=lr,  # Will use 5e-4 for better convergence
            weight_decay=weight_decay,
            device=device,
            save_dir=fold_save_dir,
            early_stopping_patience=10,  # Increased from 8
            use_focal_loss=False,  # Use BCEWithLogitsLoss with pos_weight
            scheduler_type="plateau"
        )
        
        # Evaluate on test set
        test_metrics, y_true, y_pred, y_proba = evaluate_model(model, test_loader, device)
        
        logger.info(f"\nFold {fold_idx + 1} Test Results:")
        for key, value in test_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Store results
        fold_results.append({
            'fold': fold_idx + 1,
            'test_metrics': test_metrics,
            'history': history
        })
        
        # Collect predictions for overall metrics (convert to list to save memory)
        all_test_probas.extend(y_proba.tolist())
        all_test_labels.extend(y_true.tolist())
        
        # Plot curves for this fold
        plot_roc_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"roc_curve_fold_{fold_idx + 1}.png"),
            title=f"ROC Curve - Fold {fold_idx + 1}"
        )
        plot_pr_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"pr_curve_fold_{fold_idx + 1}.png"),
            title=f"PR Curve - Fold {fold_idx + 1}"
        )
        
        # Clear model and data from memory after each fold
        del model, train_dataset, val_dataset, test_dataset
        del train_loader, val_loader, test_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    # Calculate overall metrics
    all_test_probas = np.array(all_test_probas)
    all_test_labels = np.array(all_test_labels)
    all_test_preds = (all_test_probas >= 0.5).astype(int)
    
    overall_metrics = calculate_metrics(all_test_labels, all_test_preds, all_test_probas)
    
    # Calculate mean and std across folds
    metric_names = ['auc_roc', 'auc_pr', 'accuracy', 'sensitivity', 'specificity', 'precision', 'f1']
    fold_metrics_summary = {metric: [] for metric in metric_names}
    
    for fold_result in fold_results:
        for metric in metric_names:
            if metric in fold_result['test_metrics']:
                fold_metrics_summary[metric].append(fold_result['test_metrics'][metric])
    
    cv_summary = {
        'cohort': cohort,
        'n_splits': n_splits,
        'use_pwave_features': use_pwave_features,
        'overall_metrics': overall_metrics,
        'fold_metrics': {metric: {
            'mean': np.mean(fold_metrics_summary[metric]),
            'std': np.std(fold_metrics_summary[metric]),
            'values': fold_metrics_summary[metric]
        } for metric in metric_names if len(fold_metrics_summary[metric]) > 0}
    }
    
    # Save results
    results_path = os.path.join(cv_output_dir, "cv_results.json")
    with open(results_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
    # Plot overall curves
    plot_roc_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "roc_curve_overall.png"),
        title=f"ROC Curve - Overall ({cohort}, All Folds)"
    )
    plot_pr_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "pr_curve_overall.png"),
        title=f"PR Curve - Overall ({cohort}, All Folds)"
    )
    
    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Cross-Validation Summary ({cohort})")
    logger.info(f"{'='*60}")
    logger.info(f"\nOverall Metrics (All Folds Combined):")
    for key, value in overall_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    logger.info(f"\nMean ± Std across {n_splits} folds:")
    for metric, stats in cv_summary['fold_metrics'].items():
        logger.info(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Evaluate on held-out test set if provided
    if test_xml_paths is not None and test_labels is not None:
        logger.info(f"\n{'='*60}")
        logger.info("Evaluating on Held-Out Test Set")
        logger.info(f"{'='*60}")
        
        # Create test dataset
        test_dataset = MedianBeatECGDataset(
            xml_paths=test_xml_paths,
            labels=test_labels,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=normalize,
            emphasize_atrial_leads=emphasize_atrial_leads,
            augment=False,
            use_pwave_features=use_pwave_features
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        
        # Load best model from each fold and evaluate
        all_test_probas_heldout = []
        all_test_labels_heldout = []
        
        for fold_idx in range(n_splits):
            fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
            model_path = os.path.join(fold_save_dir, "best_model.pt")
            
            if os.path.exists(model_path):
                # Load model
                if use_pwave_features:
                    cnn_model = MedianBeatECGCNN()
                    model = HybridMedianBeatECGCNN(cnn_model=cnn_model, pwave_feature_dim=7)
                else:
                    model = MedianBeatECGCNN()
                
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.to(device)
                model.eval()
                
                # Evaluate
                _, y_true_fold, _, y_proba_fold = evaluate_model(model, test_loader, device)
                all_test_probas_heldout.extend(y_proba_fold)
                all_test_labels_heldout.extend(y_true_fold)
        
        # Calculate metrics on held-out test set
        all_test_probas_heldout = np.array(all_test_probas_heldout)
        all_test_labels_heldout = np.array(all_test_labels_heldout)
        all_test_preds_heldout = (all_test_probas_heldout >= 0.5).astype(int)
        
        heldout_metrics = calculate_metrics(
            all_test_labels_heldout, all_test_preds_heldout, all_test_probas_heldout
        )
        
        logger.info(f"\nHeld-Out Test Set Metrics:")
        for key, value in heldout_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Save held-out test results
        cv_summary['heldout_test_metrics'] = heldout_metrics
        
        # Plot curves for held-out test
        plot_roc_curve(
            all_test_labels_heldout, all_test_probas_heldout,
            save_path=os.path.join(metrics_dir, "roc_curve_heldout_test.png"),
            title=f"ROC Curve - Held-Out Test Set ({cohort})"
        )
        plot_pr_curve(
            all_test_labels_heldout, all_test_probas_heldout,
            save_path=os.path.join(metrics_dir, "pr_curve_heldout_test.png"),
            title=f"PR Curve - Held-Out Test Set ({cohort})"
        )
        
        # Update results file
        results_path = os.path.join(cv_output_dir, "cv_results.json")
        with open(results_path, 'w') as f:
            json.dump(cv_summary, f, indent=2)
    
    return cv_summary

