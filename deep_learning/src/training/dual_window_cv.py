"""
Patient-level 5-fold stratified cross-validation for POAF prediction
using dual-window ECG representation (P-wave + QRS/T windows).

Outputs journal-standard metrics:
- AUC-ROC (per fold, mean ± SD, pooled with 95% CI)
- Threshold-dependent metrics using Youden's J
- ROC and PR curves
"""

import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import List, Dict, Tuple, Optional
import os
import json
import logging
import gc
import random

from ..model.dual_window_cnn import DualWindowFusionCNN
from ..dataset import DualWindowECGDataset
from ..splits import create_cv_splits
from .train import train_model
from .metrics import (
    evaluate_model, plot_roc_curve, plot_pr_curve, calculate_metrics,
    bootstrap_auc_ci, find_youden_threshold
)
from ..data_utils import load_cohort_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_all_seeds(seed: int):
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def dual_window_cv(
    labels_csv_path: str,
    cohort_name: str = 'cabg',
    n_folds: int = 5,
    batch_size: int = 16,
    num_epochs: int = 60,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    xml_dir: Optional[str] = None,
    device: Optional[torch.device] = None,
    output_dir: str = "output",
    random_seed: int = 42
) -> Dict:
    """
    Perform patient-level 5-fold stratified cross-validation with dual-window CNN.
    
    Args:
        labels_csv_path: Path to labels CSV
        cohort_name: Cohort name ('cabg' or 'valve')
        n_folds: Number of CV folds (default: 5)
        batch_size: Batch size (default: 16)
        num_epochs: Number of epochs per fold (default: 40)
        lr: Learning rate (default: 2e-4)
        weight_decay: Weight decay (default: 1e-4)
        xml_dir: Base directory for XML files
        device: Device to train on
        output_dir: Output directory
        random_seed: Random seed (default: 42)
        
    Returns:
        Dictionary with CV results including:
        - per_fold_aucs: List of AUCs for each fold
        - mean_auc: Mean AUC across folds
        - std_auc: Std AUC across folds
        - pooled_auc: AUC on all test predictions combined
        - pooled_auc_ci: 95% CI for pooled AUC
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Set seeds for reproducibility
    set_all_seeds(random_seed)
    logger.info(f"Set all random seeds: {random_seed}")
    
    logger.info(f"Starting dual-window {n_folds}-fold stratified cross-validation")
    logger.info(f"Cohort: {cohort_name.upper()}")
    logger.info(f"Device: {device}")
    
    # Load cohort data
    df = load_cohort_data(labels_csv_path, cohort_name, validate_xml=True)
    
    logger.info(f"Total patients: {len(df['patient_id'].unique())}")
    logger.info(f"Total ECGs: {len(df)}")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Extract clinical features
    clinical_features = None
    if 'gender' in df.columns and 'age_at_surgery' in df.columns:
        clinical_features = [
            {'gender': row.get('gender'), 'age_at_surgery': row.get('age_at_surgery')}
            for _, row in df.iterrows()
        ]
        logger.info(f"Loaded clinical features: {sum(1 for c in clinical_features if c.get('gender') is not None)}/{len(clinical_features)}")
    
    # Create patient-level CV splits
    cv_splits = create_cv_splits(df, n_splits=n_folds, random_seed=random_seed)
    
    # Create output directories
    cv_output_dir = os.path.join(output_dir, f"dual_window_cv_{cohort_name}")
    os.makedirs(cv_output_dir, exist_ok=True)
    metrics_dir = os.path.join(cv_output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    fold_results = []
    all_test_probas = []
    all_test_labels = []
    per_fold_aucs = []
    per_fold_metrics = []
    positives_per_fold = []
    
    for split in cv_splits:
        fold_idx = split['fold'] - 1
        train_patient_ids = split['train_patient_ids']
        val_patient_ids = split['val_patient_ids']
        
        # Set seeds before each fold
        set_all_seeds(random_seed + fold_idx)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{n_folds}")
        logger.info(f"{'='*60}")
        
        # Get data for this fold
        train_df = df[df['patient_id'].isin(train_patient_ids)].copy()
        val_df = df[df['patient_id'].isin(val_patient_ids)].copy()
        
        train_xmls = train_df['xml_path'].tolist()
        train_labels = train_df['label'].tolist()
        val_xmls = val_df['xml_path'].tolist()
        val_labels = val_df['label'].tolist()
        
        # Get clinical features for this fold
        train_clinical = None
        val_clinical = None
        if clinical_features is not None:
            train_indices = [df.index.get_loc(idx) for idx in train_df.index]
            val_indices = [df.index.get_loc(idx) for idx in val_df.index]
            train_clinical = [clinical_features[i] for i in train_indices if i < len(clinical_features)]
            val_clinical = [clinical_features[i] for i in val_indices if i < len(clinical_features)]
        
        logger.info(f"Train: {len(train_patient_ids)} patients ({len(train_xmls)} ECGs)")
        logger.info(f"  Positives: {sum(train_labels)}, Negatives: {len(train_labels) - sum(train_labels)}")
        logger.info(f"Val: {len(val_patient_ids)} patients ({len(val_xmls)} ECGs)")
        logger.info(f"  Positives: {sum(val_labels)}, Negatives: {len(val_labels) - sum(val_labels)}")
        
        # Calculate age statistics for z-scoring (training set only)
        age_mean, age_std = 0.0, 1.0
        if train_clinical:
            train_ages = [c.get('age_at_surgery') for c in train_clinical if c and c.get('age_at_surgery') is not None]
            if train_ages:
                age_mean = np.mean(train_ages)
                age_std = np.std(train_ages) if len(train_ages) > 1 else 1.0
        
        # Create dual-window datasets
        train_dataset = DualWindowECGDataset(
            xml_paths=train_xmls,
            labels=train_labels,
            xml_dir=xml_dir,
            target_sampling_rate=500.0,
            normalize=True,
            emphasize_atrial_leads=True,
            augment=True,
            clinical_features=train_clinical
        )
        train_dataset.age_mean = age_mean
        train_dataset.age_std = age_std
        
        val_dataset = DualWindowECGDataset(
            xml_paths=val_xmls,
            labels=val_labels,
            xml_dir=xml_dir,
            target_sampling_rate=500.0,
            normalize=True,
            emphasize_atrial_leads=True,
            augment=False,
            clinical_features=val_clinical
        )
        val_dataset.age_mean = age_mean
        val_dataset.age_std = age_std
        
        # Create balanced sampler for training
        from torch.utils.data import WeightedRandomSampler
        train_labels_arr = np.array(train_labels, dtype=np.int64)
        class_counts = np.bincount(train_labels_arr)
        class_weights = 1.0 / class_counts.astype(np.float32)
        sample_weights = class_weights[train_labels_arr]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        # Create dataloaders (CPU-optimized)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        
        # Create dual-window model (48 channels for more capacity)
        model = DualWindowFusionCNN(
            base_channels=48,
            num_blocks=3,
            ecg_dropout=0.2,
            fusion_dropout=0.3,
            clinical_dim=12
        )
        
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"DualWindowFusionCNN: {n_params:,} parameters")
        logger.info(f"  P-wave branch: 48 channels, 3 blocks → 128-D")
        logger.info(f"  QRS/T branch: 48 channels, 3 blocks → 128-D")
        logger.info(f"  Clinical: age + sex → 12-D")
        logger.info(f"  Fusion: [128 + 128 + 12] = 268-D → 96 → 1")
        
        # Training configuration (simple & stable)
        fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
        
        # Train model (longer training with patience=15)
        history = train_dual_window_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            save_dir=fold_save_dir,
            early_stopping_patience=15
        )
        
        # Evaluate on validation set using Youden's J threshold
        val_metrics, y_true, y_pred, y_proba = evaluate_model(
            model, val_loader, device,
            optimize_threshold=True,
            use_youden=True,
            compute_bootstrap_ci=False  # CI only for pooled
        )
        val_auc = val_metrics['auc_roc']
        
        logger.info(f"\nFold {fold_idx + 1} Validation Results:")
        logger.info(f"  AUC-ROC: {val_auc:.4f}")
        logger.info(f"  Threshold (Youden): {val_metrics.get('threshold', 0.5):.4f}")
        if 'optimal_sensitivity' in val_metrics:
            logger.info(f"  Sensitivity: {val_metrics['optimal_sensitivity']:.4f}")
            logger.info(f"  Specificity: {val_metrics['optimal_specificity']:.4f}")
            logger.info(f"  Precision: {val_metrics.get('optimal_precision', 0):.4f}")
            logger.info(f"  F1: {val_metrics.get('optimal_f1', 0):.4f}")
        
        # Store results
        fold_results.append({
            'fold': fold_idx + 1,
            'val_metrics': val_metrics,
            'history': history
        })
        
        # Collect for pooled metrics
        all_test_probas.extend(y_proba.tolist())
        all_test_labels.extend(y_true.tolist())
        per_fold_aucs.append(val_auc)
        per_fold_metrics.append(val_metrics)
        positives_per_fold.append(int(np.sum(y_true == 1)))
        
        # Plot curves for this fold
        plot_roc_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"roc_curve_fold_{fold_idx + 1}.png"),
            title=f"ROC Curve - Fold {fold_idx + 1} (AUC={val_auc:.3f})"
        )
        plot_pr_curve(
            y_true, y_proba,
            save_path=os.path.join(metrics_dir, f"pr_curve_fold_{fold_idx + 1}.png"),
            title=f"PR Curve - Fold {fold_idx + 1}"
        )
        
        # Clear memory
        del model, train_dataset, val_dataset
        del train_loader, val_loader
        gc.collect()
    
    # Calculate pooled metrics with bootstrap 95% CI
    all_test_probas = np.array(all_test_probas)
    all_test_labels = np.array(all_test_labels)
    
    # Bootstrap 95% CI for pooled AUC
    pooled_auc, lower_ci, upper_ci = bootstrap_auc_ci(
        all_test_labels, all_test_probas, n_bootstrap=1000, random_state=random_seed
    )
    
    # Find pooled threshold using Youden's J
    pooled_threshold, pooled_j, pooled_sens, pooled_spec = find_youden_threshold(
        all_test_labels, all_test_probas
    )
    
    # Calculate pooled metrics at Youden threshold
    pooled_preds = (all_test_probas >= pooled_threshold).astype(int)
    pooled_metrics = calculate_metrics(
        all_test_labels, pooled_preds, all_test_probas,
        optimize_threshold=True,
        use_youden=True,
        compute_bootstrap_ci=True,
        n_bootstrap=1000
    )
    
    # Mean ± SD across folds
    mean_auc = np.mean(per_fold_aucs)
    std_auc = np.std(per_fold_aucs)
    
    # Build summary
    cv_summary = {
        'cohort': cohort_name,
        'n_folds': n_folds,
        'model': 'DualWindowFusionCNN',
        'architecture': {
            'p_branch': '48ch x 3 blocks → 128-D',
            'qrst_branch': '48ch x 3 blocks → 128-D',
            'clinical': 'age + sex → 12-D',
            'fusion': '268-D → 96 → 1'
        },
        'per_fold_aucs': per_fold_aucs,
        'mean_auc': float(mean_auc),
        'std_auc': float(std_auc),
        'pooled_auc': float(pooled_auc),
        'pooled_auc_95ci': [float(lower_ci), float(upper_ci)],
        'pooled_threshold_youden': float(pooled_threshold),
        'pooled_youden_j': float(pooled_j),
        'positives_per_fold': positives_per_fold,
        'pooled_metrics': pooled_metrics,
        'fold_metrics': [
            {
                'fold': r['fold'],
                'val_auc': r['val_metrics']['auc_roc'],
                'threshold': r['val_metrics'].get('threshold', 0.5),
                'sensitivity': r['val_metrics'].get('optimal_sensitivity', r['val_metrics'].get('sensitivity', 0)),
                'specificity': r['val_metrics'].get('optimal_specificity', r['val_metrics'].get('specificity', 0)),
                'precision': r['val_metrics'].get('optimal_precision', r['val_metrics'].get('precision', 0)),
                'f1': r['val_metrics'].get('optimal_f1', r['val_metrics'].get('f1', 0))
            }
            for r in fold_results
        ]
    }
    
    # Save results
    results_path = os.path.join(cv_output_dir, "cv_results.json")
    with open(results_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
    # Plot pooled curves
    plot_roc_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "roc_curve_pooled.png"),
        title=f"ROC Curve - Pooled ({cohort_name.upper()}, AUC={pooled_auc:.3f}, 95% CI: {lower_ci:.3f}-{upper_ci:.3f})"
    )
    plot_pr_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "pr_curve_pooled.png"),
        title=f"PR Curve - Pooled ({cohort_name.upper()})"
    )
    
    # Print summary
    logger.info(f"\n{'='*80}")
    logger.info(f"DUAL-WINDOW CV SUMMARY ({cohort_name.upper()})")
    logger.info(f"{'='*80}")
    logger.info(f"\nPer-Fold AUCs:")
    for i, auc in enumerate(per_fold_aucs, 1):
        logger.info(f"  Fold {i}: {auc:.4f} (positives: {positives_per_fold[i-1]})")
    
    logger.info(f"\n{'='*40}")
    logger.info(f"PRIMARY METRICS (Journal-Standard)")
    logger.info(f"{'='*40}")
    logger.info(f"Mean ± SD AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    logger.info(f"Pooled AUC: {pooled_auc:.4f} (95% CI: {lower_ci:.4f} - {upper_ci:.4f})")
    
    logger.info(f"\n{'='*40}")
    logger.info(f"THRESHOLD-DEPENDENT METRICS (Youden's J)")
    logger.info(f"{'='*40}")
    logger.info(f"Optimal Threshold: {pooled_threshold:.4f} (J = {pooled_j:.4f})")
    logger.info(f"Accuracy: {pooled_metrics.get('optimal_accuracy', pooled_metrics.get('accuracy', 0)):.4f}")
    logger.info(f"Sensitivity (Recall): {pooled_metrics.get('optimal_sensitivity', pooled_metrics.get('sensitivity', 0)):.4f}")
    logger.info(f"Specificity: {pooled_metrics.get('optimal_specificity', pooled_metrics.get('specificity', 0)):.4f}")
    logger.info(f"Precision (PPV): {pooled_metrics.get('optimal_precision', pooled_metrics.get('precision', 0)):.4f}")
    logger.info(f"F1-Score: {pooled_metrics.get('optimal_f1', pooled_metrics.get('f1', 0)):.4f}")
    
    logger.info(f"\n{'='*40}")
    logger.info(f"SECONDARY METRICS (Fixed Specificity)")
    logger.info(f"{'='*40}")
    logger.info(f"Sensitivity @ 70% Specificity: {pooled_metrics.get('sensitivity_at_70pct_specificity', 0):.4f}")
    logger.info(f"Sensitivity @ 80% Specificity: {pooled_metrics.get('sensitivity_at_80pct_specificity', 0):.4f}")
    
    logger.info(f"\nResults saved to: {cv_output_dir}")
    
    return cv_summary


def train_dual_window_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_epochs: int = 40,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
    save_dir: str = "output/models",
    early_stopping_patience: int = 8
) -> Dict:
    """
    Train dual-window CNN model with BCE loss only.
    
    Simple, stable training without focal loss or MixUp.
    """
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from tqdm import tqdm
    
    if device is None:
        device = torch.device("cpu")
    
    logger.info(f"Training on device: {device}")
    model = model.to(device)
    
    # BCE loss with pos_weight=1.0 (using WeightedRandomSampler instead)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0).to(device))
    logger.info("Using BCEWithLogitsLoss (pos_weight=1.0)")
    
    # AdamW optimizer
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    logger.info(f"Using AdamW (lr={lr}, weight_decay={weight_decay})")
    
    # ReduceLROnPlateau scheduler (mode="max" for AUC)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=True
    )
    logger.info("Using ReduceLROnPlateau (mode='max', factor=0.5, patience=5)")
    
    # Early stopping
    best_val_auc = 0.0
    patience_counter = 0
    
    os.makedirs(save_dir, exist_ok=True)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_auc': []
    }
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            ecg_p, ecg_qrst, age, sex, labels = batch
            ecg_p = ecg_p.to(device)
            ecg_qrst = ecg_qrst.to(device)
            age = age.to(device)
            sex = sex.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            logits = model(ecg_p, ecg_qrst, age=age, sex=sex)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            preds = (torch.sigmoid(logits) >= 0.5).int()
            total_correct += (preds == labels.int()).sum().item()
            total_samples += labels.size(0)
            
            del ecg_p, ecg_qrst, logits, loss
        
        train_loss = total_loss / len(train_loader)
        train_acc = total_correct / total_samples
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_probas = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                ecg_p, ecg_qrst, age, sex, labels = batch
                ecg_p = ecg_p.to(device)
                ecg_qrst = ecg_qrst.to(device)
                age = age.to(device)
                sex = sex.to(device)
                labels_batch = labels.to(device).unsqueeze(1)
                
                logits = model(ecg_p, ecg_qrst, age=age, sex=sex)
                val_loss += criterion(logits, labels_batch).item()
                
                probas = torch.sigmoid(logits).cpu().numpy().flatten()
                all_probas.extend(probas)
                all_labels.extend(labels.numpy())
        
        val_loss /= len(val_loader)
        
        # Calculate AUC
        from sklearn.metrics import roc_auc_score
        try:
            val_auc = roc_auc_score(all_labels, all_probas)
        except ValueError:
            val_auc = 0.5
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_auc'].append(val_auc)
        
        # Update scheduler
        scheduler.step(val_auc)
        
        logger.info(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
                   f"Val Loss={val_loss:.4f}, Val AUC={val_auc:.4f}")
        
        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'history': history
            }, os.path.join(save_dir, "best_model.pt"))
            logger.info(f"  Saved best model (AUC={val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        gc.collect()
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, "best_model.pt"))
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded best model with Val AUC: {best_val_auc:.4f}")
    
    return history
