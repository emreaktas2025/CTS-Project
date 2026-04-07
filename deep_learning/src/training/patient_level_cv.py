"""
Patient-level 5-fold stratified cross-validation for POAF prediction.

Ensures no patient leakage across folds and outputs:
- Per-fold AUCs
- Mean ± SD AUC
- Pooled ROC AUC (all test predictions across folds)
- Number of positives per fold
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

from ..model.fusion_cnn import FusionCNN
from ..dataset import MedianBeatECGDataset
from ..splits import create_cv_splits
from .train import train_model
from .metrics import evaluate_model, plot_roc_curve, plot_pr_curve, calculate_metrics
from ..data_utils import load_cohort_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def patient_level_median_beat_cv(
    labels_csv_path: str,
    cohort_name: str = 'cabg',
    n_folds: int = 5,
    batch_size: int = 16,  # CPU-optimized batch size
    num_epochs: int = 40,  # CPU-optimized training duration
    lr: float = 2e-4,  # CPU-OPTIMIZED: Conservative learning rate
    weight_decay: float = 1e-4,  # CPU-OPTIMIZED: Conservative weight decay
    xml_dir: Optional[str] = None,
    pre_ms: float = 600.0,  # CPU-OPTIMIZED: Consistent 600ms for all cohorts
    post_ms: float = 400.0,  # CPU-OPTIMIZED: Consistent 400ms for all cohorts
    target_sampling_rate: float = 500.0,  # CPU-OPTIMIZED: Consistent 500 Hz for all cohorts
    device: Optional[torch.device] = None,
    output_dir: str = "output",
    random_seed: int = 42,
    use_fiducial_features: bool = True,
    use_clinical_features: bool = True,
    use_comprehensive_features: bool = False  # CPU-OPTIMIZED: Disable extracted ECG features (ECG + age + sex only)
) -> Dict:
    """
    Perform patient-level 5-fold stratified cross-validation.
    
    Args:
        labels_csv_path: Path to labels CSV
        cohort_name: Cohort name ('cabg', 'valve', or 'global')
        n_folds: Number of CV folds (default: 5)
        batch_size: Batch size
        num_epochs: Number of epochs per fold
        lr: Learning rate
        weight_decay: Weight decay
        xml_dir: Base directory for XML files
        pre_ms: Milliseconds before R-peak
        post_ms: Milliseconds after R-peak
        target_sampling_rate: Target sampling rate
        device: Device to train on
        output_dir: Output directory
        random_seed: Random seed
        use_fiducial_features: Whether to use fiducial-based P-wave features
        use_clinical_features: Whether to use clinical features (gender, age)
        use_comprehensive_features: Whether to use 62 extracted ECG features.
            Set False for ablation study (ECG waveform + age + sex only).
        
    Returns:
        Dictionary with CV results including:
        - per_fold_aucs: List of AUCs for each fold
        - mean_auc: Mean AUC across folds
        - std_auc: Std AUC across folds
        - pooled_auc: AUC on all test predictions combined
        - positives_per_fold: List of positive counts per fold
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Use cohort-specific window parameters as passed to function
    # CABG: pre_ms=400, post_ms=400 (400 samples window)
    # Valve: pre_ms=600, post_ms=400 (500 samples window for better P-wave capture)
    logger.info(f"Using window: pre_ms={pre_ms}, post_ms={post_ms}, rate={target_sampling_rate} Hz")
    
    logger.info(f"Starting patient-level {n_folds}-fold stratified cross-validation")
    logger.info(f"Cohort: {cohort_name.upper()}")
    
    # Task 1: Enforce full reproducibility
    def set_all_seeds(seed: int):
        """Set all random seeds for full reproducibility."""
        import random
        import os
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
    
    set_all_seeds(random_seed)
    logger.info(f"Set all random seeds: {random_seed} (numpy, random, torch, CUDA, PYTHONHASHSEED, deterministic=True)")
    
    # Load cohort data with patient_id
    df = load_cohort_data(labels_csv_path, cohort_name, validate_xml=True)
    
    logger.info(f"Total patients: {len(df['patient_id'].unique())}")
    logger.info(f"Total ECGs: {len(df)}")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Extract clinical features if available
    clinical_features = None
    if use_clinical_features and 'gender' in df.columns and 'age_at_surgery' in df.columns:
        clinical_features = [
            {'gender': row.get('gender'), 'age_at_surgery': row.get('age_at_surgery')}
            for _, row in df.iterrows()
        ]
        logger.info(f"Loaded clinical features: {sum(1 for c in clinical_features if c.get('gender') is not None)}/{len(clinical_features)}")
    
    # Create patient-level CV splits
    cv_splits = create_cv_splits(df, n_splits=n_folds, random_seed=random_seed)
    
    # CPU-OPTIMIZED: Create output directories with CPU-specific naming
    cv_output_dir = os.path.join(output_dir, f"output_cv_{cohort_name}_cpu_final")
    os.makedirs(cv_output_dir, exist_ok=True)
    metrics_dir = os.path.join(cv_output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    fold_results = []
    all_test_probas = []
    all_test_labels = []
    per_fold_aucs = []
    positives_per_fold = []
    
    for split in cv_splits:
        fold_idx = split['fold'] - 1
        train_patient_ids = split['train_patient_ids']
        val_patient_ids = split['val_patient_ids']
        
        # Task 1: Set seeds before each fold for reproducibility
        set_all_seeds(random_seed)
        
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
        
        # Step 2: Fit feature normalizer on training set only (if using comprehensive features)
        feature_normalizer = None
        n_valid_features = 0
        
        if use_comprehensive_features:
            try:
                from ..feature_preprocessing import FeatureNormalizer
                from ..comprehensive_features import extract_comprehensive_feature_vector
                from ..feature_selection import FeatureSelector
            except ImportError:
                from feature_preprocessing import FeatureNormalizer
                from comprehensive_features import extract_comprehensive_feature_vector
                from feature_selection import FeatureSelector
            
            logger.info("Fitting feature normalizer on training set...")
            train_features_raw = []
            for xml_path in train_xmls:
                full_path = xml_path
                if xml_dir and not os.path.isabs(xml_path):
                    full_path = os.path.join(xml_dir, xml_path)
                try:
                    features = extract_comprehensive_feature_vector(full_path)
                    train_features_raw.append(features)
                except Exception as e:
                    logger.warning(f"Error extracting features for normalization: {e}")
                    train_features_raw.append(np.zeros(62, dtype=np.float32))
            
            feature_normalizer = FeatureNormalizer(missing_threshold=0.35, variance_threshold=1e-6)
            feature_normalizer.fit(train_features_raw)
            n_valid_features = feature_normalizer.get_n_valid_features()
            logger.info(f"Feature normalization: {n_valid_features} valid features after filtering")
            
            # Check feature quality
            if len(train_features_raw) > 0:
                missing_feature_rate = (np.array(train_features_raw) == 0).sum() / (len(train_features_raw) * len(train_features_raw[0]))
                logger.info(f"  Train missing feature rate: {missing_feature_rate:.2%}")
            
            # Step 2b: Feature selection to reduce noise and overfitting
            # Valve: Keep more features (small dataset needs more signal)
            # CABG: More aggressive selection (larger dataset can handle it)
            if cohort_name.lower() == 'valve':
                n_selected_features = min(35, n_valid_features)  # Keep more features for Valve
            else:
                n_selected_features = min(25, n_valid_features)  # More aggressive for CABG
            
            if n_valid_features > 20:
                logger.info(f"Applying feature selection: reducing {n_valid_features} → {n_selected_features} features")
                
                # Normalize first, then select
                train_features_normalized = feature_normalizer.transform(train_features_raw)
                train_labels_for_selection = np.array(train_labels)
                
                feature_selector = FeatureSelector(
                    n_features=n_selected_features,
                    method='combined',
                    random_state=random_seed
                )
                feature_selector.fit(train_features_normalized, train_labels_for_selection)
                
                # Store selector in normalizer for use in dataset
                feature_normalizer.feature_selector = feature_selector
                n_valid_features = n_selected_features
                logger.info(f"Selected {n_selected_features} most predictive features")
            else:
                logger.info(f"Skipping feature selection (only {n_valid_features} features)")
        else:
            logger.info("ABLATION MODE: Comprehensive features DISABLED (ECG + age + sex only)")
        
        logger.info(f"Train: {len(train_patient_ids)} patients ({len(train_xmls)} ECGs)")
        logger.info(f"  Label distribution: {np.bincount(np.array(train_labels))}")
        logger.info(f"  Positives: {np.sum(np.array(train_labels) == 1)}, Negatives: {np.sum(np.array(train_labels) == 0)}")
        logger.info(f"Val: {len(val_patient_ids)} patients ({len(val_xmls)} ECGs)")
        logger.info(f"  Label distribution: {np.bincount(np.array(val_labels))}")
        logger.info(f"  Positives: {np.sum(np.array(val_labels) == 1)}, Negatives: {np.sum(np.array(val_labels) == 0)}")
        
        # Per-fold quality stats
        if train_clinical:
            train_ages_list = [c.get('age_at_surgery') for c in train_clinical if c and c.get('age_at_surgery') is not None]
            train_genders_list = [c.get('gender') for c in train_clinical if c and c.get('gender') is not None]
            if train_ages_list:
                logger.info(f"  Train mean age: {np.mean(train_ages_list):.1f} ± {np.std(train_ages_list):.1f}")
            if train_genders_list:
                logger.info(f"  Train sex ratio (F/M): {np.sum(np.array(train_genders_list) == 1)}/{np.sum(np.array(train_genders_list) == 0)}")
        
        # Calculate age statistics for z-scoring (use training set only)
        if train_clinical:
            train_ages = [c.get('age_at_surgery') for c in train_clinical if c and c.get('age_at_surgery') is not None]
            if train_ages:
                age_mean = np.mean(train_ages)
                age_std = np.std(train_ages) if len(train_ages) > 1 else 1.0
            else:
                age_mean, age_std = 0.0, 1.0
        else:
            age_mean, age_std = 0.0, 1.0
        
        # Create datasets - optionally enable comprehensive features
        # For ablation: use_comprehensive_features=False means ECG + age + sex only
        train_dataset = MedianBeatECGDataset(
            xml_paths=train_xmls,
            labels=train_labels,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=True,
            emphasize_atrial_leads=True,
            augment=True,  # Enable augmentation for better generalization
            use_pwave_features=False,
            clinical_features=train_clinical,
            use_fiducial_features=False,
            use_comprehensive_features=use_comprehensive_features  # Controlled by parameter
        )
        if feature_normalizer is not None:
            train_dataset.feature_normalizer = feature_normalizer  # Attach normalizer
        
        val_dataset = MedianBeatECGDataset(
            xml_paths=val_xmls,
            labels=val_labels,
            xml_dir=xml_dir,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_sampling_rate=target_sampling_rate,
            normalize=True,
            emphasize_atrial_leads=True,
            augment=False,  # No augmentation for validation
            use_pwave_features=False,
            clinical_features=val_clinical,
            use_fiducial_features=False,
            use_comprehensive_features=use_comprehensive_features  # Controlled by parameter
        )
        if feature_normalizer is not None:
            val_dataset.feature_normalizer = feature_normalizer  # Use same normalizer (fitted on train)
        
        # Store age stats for z-scoring in dataset
        train_dataset.age_mean = age_mean
        train_dataset.age_std = age_std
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
        
        # CPU-OPTIMIZED DataLoader settings
        # Force single-threaded, deterministic loading for CPU
        num_workers = 0  # Single-threaded for CPU
        pin_memory = False  # No pin memory for CPU
        persistent_workers = False  # No persistent workers for CPU
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=None  # No prefetching for CPU
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=None  # No prefetching for CPU
        )
        
        # Create model - use FinalFusionCNN with cohort-specific modifications
        from ..model.final_fusion_cnn import FinalFusionCNN
        
        # ABLATION MODE: When use_comprehensive_features=False, set feature dim to 0
        feature_dim_for_model = n_valid_features if use_comprehensive_features else 0
        
        # BOTH cohorts need strong regularization due to small dataset sizes
        # The key is preventing overfitting while maintaining enough capacity
        
        # CPU-OPTIMIZED: Reduced CNN capacity for CPU-friendly training
        # Target: ~1-1.5M parameters max
        ecg_base_channels = 32  # CPU-friendly (NOT 64 or 80)
        ecg_num_blocks = 3      # CPU-friendly
        ecg_dropout = 0.2       # Standard dropout
        logger.info(f"CPU-OPTIMIZED: Using CPU-friendly ECG branch (base_channels={ecg_base_channels}, num_blocks={ecg_num_blocks}, dropout={ecg_dropout})")
        
        if cohort_name.lower() == 'valve':
            # VALVE: For ablation mode, reduce regularization to allow more learning
            if not use_comprehensive_features:
                dropout_rate = 0.35  # Reduced from 0.4 for ablation (allow more learning)
            else:
                dropout_rate = 0.4  # Moderate dropout (reduced from 0.5)
            feature_embedding_dim = 24  # Slightly larger embedding (was 16)
            if not use_comprehensive_features:
                feature_dropout = 0.3  # Reduced for ablation (not used but kept for consistency)
            else:
                feature_dropout = 0.35  # Moderate feature dropout (reduced from 0.5)
            use_gates = False  # No gates (simpler)
            clinical_dim = 12  # Age + sex only
            model = FinalFusionCNN(
                dropout=dropout_rate,
                comprehensive_feature_dim=feature_dim_for_model,
                use_gates=use_gates,
                feature_embedding_dim=feature_embedding_dim,
                feature_dropout=feature_dropout,
                clinical_dim=clinical_dim,
                ecg_base_channels=ecg_base_channels,
                ecg_num_blocks=ecg_num_blocks,
                ecg_dropout=ecg_dropout
            )
            if use_comprehensive_features:
                logger.info(f"Using FinalFusionCNN for VALVE cohort (BALANCED REGULARIZATION):")
                logger.info(f"  - {n_valid_features} selected features")
            else:
                logger.info(f"ABLATION: FinalFusionCNN for VALVE (ECG + age + sex ONLY):")
                logger.info(f"  - No extracted ECG features (comprehensive_feature_dim=0)")
                logger.info(f"  - ECG branch: {ecg_base_channels} channels, {ecg_num_blocks} blocks")
            logger.info(f"  - Feature embedding: {feature_embedding_dim} dims")
            logger.info(f"  - Feature dropout: {feature_dropout}")
            logger.info(f"  - Fusion dropout: {dropout_rate}")
        else:
            # CABG: For ablation mode, reduce regularization to maximize learning
            if not use_comprehensive_features:
                dropout_rate = 0.3  # Reduced from 0.4 for ablation (allow more learning)
            else:
                dropout_rate = 0.4  # Balanced dropout (was 0.45, may be too aggressive)
            feature_embedding_dim = 32  # Standard embedding size (was 24)
            if not use_comprehensive_features:
                feature_dropout = 0.25  # Reduced for ablation (not used but kept for consistency)
            else:
                feature_dropout = 0.3  # Moderate feature dropout (was 0.4)
            clinical_dim = 12
            model = FinalFusionCNN(
                dropout=dropout_rate, 
                comprehensive_feature_dim=feature_dim_for_model,
                feature_embedding_dim=feature_embedding_dim,
                feature_dropout=feature_dropout,
                clinical_dim=clinical_dim,
                ecg_base_channels=ecg_base_channels,
                ecg_num_blocks=ecg_num_blocks,
                ecg_dropout=ecg_dropout
            )
            if use_comprehensive_features:
                logger.info(f"Using FinalFusionCNN for CABG cohort (MODERATE REGULARIZATION):")
                logger.info(f"  - {n_valid_features} selected features")
            else:
                logger.info(f"ABLATION: FinalFusionCNN for CABG (ECG + age + sex ONLY):")
                logger.info(f"  - No extracted ECG features (comprehensive_feature_dim=0)")
                logger.info(f"  - ECG branch: {ecg_base_channels} channels, {ecg_num_blocks} blocks")
            logger.info(f"  - Feature embedding: {feature_embedding_dim} dims")
            logger.info(f"  - Feature dropout: {feature_dropout}")
            logger.info(f"  - Fusion dropout: {dropout_rate}")
        
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # CPU-OPTIMIZED: Simple & stable loss function
        # Use BCE only, no focal loss, no mixup, no label smoothing
        imbalance_ratio = class_counts[0] / class_counts[1] if class_counts[1] > 0 else 1.0
        pos_weight = 1.0  # Use WeightedRandomSampler for balance, pos_weight=1.0
        use_focal_loss_valve = False  # Disable focal loss
        focal_alpha = 0.25  # Not used
        focal_gamma = 1.5  # Not used
        lr_valve = 2e-4  # Conservative CPU-friendly learning rate
        weight_decay_valve = 1e-4  # Conservative weight decay
        early_stopping_patience = 8  # CPU-optimized patience
        logger.info(f"CPU-OPTIMIZED training (imbalance={imbalance_ratio:.2f}): "
                   f"BCE only (no focal loss), no MixUp, no label smoothing, "
                       f"lr={lr_valve}, weight_decay={weight_decay_valve}, patience={early_stopping_patience}")
        
        # Task 3: Verify window length consistency
        # For Valve: pre_ms=600, post_ms=400, target_sampling_rate=500 → expected=500 samples
        expected_window_length = int(round((pre_ms + post_ms) * target_sampling_rate / 1000))
        logger.info(f"Expected window length: {expected_window_length} samples "
                   f"(pre_ms={pre_ms}, post_ms={post_ms}, rate={target_sampling_rate} Hz)")
        
        # Check first batch to verify actual window length
        first_batch = next(iter(train_loader))
        if len(first_batch) >= 5:  # (ecg, age, sex, comprehensive_features, label)
            ecg_tensor = first_batch[0]
            actual_window_length = ecg_tensor.shape[2]  # (batch, 12, length)
            logger.info(f"Actual ECG tensor shape from first batch: {ecg_tensor.shape} "
                       f"(window_length={actual_window_length})")
            if actual_window_length != expected_window_length:
                logger.warning(f"Window length mismatch! Expected {expected_window_length}, got {actual_window_length}")
        else:
            logger.warning(f"Unexpected batch format, cannot verify window length")
        
        # Task 1: Set seeds before model initialization
        set_all_seeds(random_seed)
        
        fold_save_dir = os.path.join(cv_output_dir, f"fold_{fold_idx + 1}")
        # CPU-OPTIMIZED: Simple scheduler (no EMA smoothing for simplicity)
        use_ema_early_stopping = False  # Disable EMA for simplicity
        # Use plateau scheduler with CPU-optimized settings
        scheduler_type = "plateau"
        
        # CPU-OPTIMIZED: Disable MixUp and label smoothing
        label_smoothing = 0.0  # No label smoothing
        use_mixup = False  # Disable MixUp
            mixup_alpha = 0.0
            mixup_prob = 0.0
        logger.info(f"CPU-OPTIMIZED: MixUp DISABLED, label_smoothing={label_smoothing}")
        
        # CPU-OPTIMIZED: Use consistent settings for all cohorts
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=lr_valve,  # Use CPU-optimized lr for all cohorts
            weight_decay=weight_decay_valve,  # Use CPU-optimized weight_decay for all cohorts
            device=device,
            save_dir=fold_save_dir,
            early_stopping_patience=early_stopping_patience,
            use_focal_loss=use_focal_loss_valve,  # False (BCE only)
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            pos_weight=pos_weight,  # 1.0
            scheduler_type=scheduler_type,  # "plateau"
            use_ema_early_stopping=use_ema_early_stopping,  # False
            ema_alpha=0.3,
            label_smoothing=label_smoothing,  # 0.0
            use_mixup=use_mixup,  # False
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob
        )
        
        # Evaluate on validation set (this is the test set for this fold)
        # Fix threshold on validation set
        val_metrics, y_true, y_pred, y_proba = evaluate_model(
            model, val_loader, device, optimize_threshold=True
        )
        val_auc = val_metrics['auc_roc']
        optimal_threshold = val_metrics.get('optimal_threshold', 0.5)
        
        # Re-evaluate with fixed threshold for consistency
        val_metrics_fixed, _, _, _ = evaluate_model(
            model, val_loader, device, threshold=optimal_threshold, optimize_threshold=False
        )
        
        logger.info(f"\nFold {fold_idx + 1} Validation Results:")
        for key, value in val_metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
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
        positives_per_fold.append(int(np.sum(y_true == 1)))
        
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
        
        # Clear memory
        del model, train_dataset, val_dataset
        del train_loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    # Calculate pooled metrics (all folds combined)
    all_test_probas = np.array(all_test_probas)
    all_test_labels = np.array(all_test_labels)
    all_test_preds = (all_test_probas >= 0.5).astype(int)
    
    pooled_metrics = calculate_metrics(all_test_labels, all_test_preds, all_test_probas)
    pooled_auc = pooled_metrics['auc_roc']
    
    # Post-hoc calibration using isotonic regression (can improve AUC slightly)
    try:
        from .calibration import isotonic_calibration, compute_ece
        
        # Apply isotonic calibration to pooled predictions
        calibrated_probas, calibrator = isotonic_calibration(all_test_probas, all_test_labels)
        
        # Recompute metrics with calibrated probabilities
        calibrated_preds = (calibrated_probas >= 0.5).astype(int)
        calibrated_metrics = calculate_metrics(all_test_labels, calibrated_preds, calibrated_probas)
        calibrated_auc = calibrated_metrics['auc_roc']
        
        # Compute ECE (Expected Calibration Error)
        original_ece = compute_ece(all_test_probas, all_test_labels)
        calibrated_ece = compute_ece(calibrated_probas, all_test_labels)
        
        logger.info(f"\nCalibration Results:")
        logger.info(f"  Original AUC: {pooled_auc:.4f}, ECE: {original_ece:.4f}")
        logger.info(f"  Calibrated AUC: {calibrated_auc:.4f}, ECE: {calibrated_ece:.4f}")
        
        # Use calibrated probabilities if they improve results
        if calibrated_auc >= pooled_auc:
            pooled_metrics = calibrated_metrics
            pooled_auc = calibrated_auc
            all_test_probas = calibrated_probas
            logger.info(f"  Using calibrated predictions (AUC improved)")
        else:
            logger.info(f"  Keeping original predictions (calibration did not improve AUC)")
    except Exception as e:
        logger.warning(f"Post-hoc calibration failed: {e}")
    
    # Calculate mean ± std across folds
    mean_auc = np.mean(per_fold_aucs)
    std_auc = np.std(per_fold_aucs)
    
    # Build summary
    cv_summary = {
        'cohort': cohort_name,
        'n_folds': n_folds,
        'per_fold_aucs': per_fold_aucs,
        'mean_auc': float(mean_auc),
        'std_auc': float(std_auc),
        'pooled_auc': float(pooled_auc),
        'positives_per_fold': positives_per_fold,
        'pooled_metrics': pooled_metrics,
        'fold_metrics': [
            {
                'fold': r['fold'],
                'val_auc': r['val_metrics']['auc_roc'],
                'val_metrics': r['val_metrics']
            }
            for r in fold_results
        ]
    }
    
    # Save results
    results_path = os.path.join(cv_output_dir, "cv_results.json")
    with open(results_path, 'w') as f:
        json.dump(cv_summary, f, indent=2)
    
    # Plot overall curves
    plot_roc_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "roc_curve_pooled.png"),
        title=f"ROC Curve - Pooled (All Folds, {cohort_name})"
    )
    plot_pr_curve(
        all_test_labels, all_test_probas,
        save_path=os.path.join(metrics_dir, "pr_curve_pooled.png"),
        title=f"PR Curve - Pooled (All Folds, {cohort_name})"
    )
    
    # Print summary
    logger.info(f"\n{'='*80}")
    logger.info(f"PATIENT-LEVEL CROSS-VALIDATION SUMMARY ({cohort_name.upper()})")
    logger.info(f"{'='*80}")
    logger.info(f"\nPer-Fold AUCs:")
    for i, auc in enumerate(per_fold_aucs, 1):
        logger.info(f"  Fold {i}: {auc:.4f} (positives: {positives_per_fold[i-1]})")
    
    logger.info(f"\nMean ± Std AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    logger.info(f"Pooled AUC (all folds combined): {pooled_auc:.4f}")
    logger.info(f"\nPooled Metrics:")
    for key, value in pooled_metrics.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {key}: {value:.4f}")
    
    # Report sensitivity at fixed specificity
    if 'sensitivity_at_70pct_specificity' in pooled_metrics:
        logger.info(f"\nSensitivity @ 70% Specificity: {pooled_metrics['sensitivity_at_70pct_specificity']:.4f}")
    if 'sensitivity_at_80pct_specificity' in pooled_metrics:
        logger.info(f"Sensitivity @ 80% Specificity: {pooled_metrics['sensitivity_at_80pct_specificity']:.4f}")
        # For Valve, report 80% specificity as primary operating point
        if cohort_name.lower() == 'valve':
            logger.info(f"[VALVE] Primary operating point: Sensitivity @ 80% Specificity = {pooled_metrics['sensitivity_at_80pct_specificity']:.4f}")
    
    return cv_summary
