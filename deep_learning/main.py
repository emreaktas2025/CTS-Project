"""
Main entry point for POAF Deep Learning Pipeline.

Supports training, cross-validation, and inference modes.
"""

import argparse
import sys
import os
import pandas as pd
import torch

from src.dataset import create_dataloaders, MedianBeatECGDataset
from src.model.cnn_transformer import CNNTransformer
from src.model.median_beat_cnn import MedianBeatECGCNN, HybridMedianBeatECGCNN
from src.model.lead_group_cnn import LeadGroupFusionCNN
from src.training.train import train_model
from src.training.crossval import stratified_kfold_cv, median_beat_cv
from src.inference import POAFPredictor, predict_from_directory
from src.data_utils import load_cohort_data


def train_mode(args):
    """Train a single model."""
    print("="*60)
    print("Training Mode")
    print("="*60)
    
    # Load data
    df = pd.read_csv(args.labels_csv)
    xml_paths = df['xml_path'].tolist()
    labels = df['label'].tolist()
    
    print(f"Loaded {len(xml_paths)} samples")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        xml_paths=xml_paths,
        labels=labels,
        xml_dir=args.xml_dir if args.xml_dir else None,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        target_length=args.target_length,
        normalize=True,
        apply_filter=True,
        augment_train=True,
        use_windows=args.use_windows,
        window_size=args.window_size,
        window_stride=args.window_stride
    )
    
    # Create model
    use_transformer = not args.no_transformer
    if use_transformer:
        print("Using CNN + Transformer model")
    else:
        print("Using CNN-only model (baseline)")
    
    # Determine model input length
    if args.use_windows:
        model_input_length = args.window_size
        print(f"Using windows: window_size={args.window_size}, stride={args.window_stride}")
    else:
        model_input_length = args.target_length if args.target_length else 5000
        print(f"Using full ECG: target_length={model_input_length}")
    
    model = CNNTransformer(
        in_channels=12,
        cnn_base_channels=args.cnn_channels,
        cnn_kernel_size=args.cnn_kernel_size,
        transformer_d_model=args.transformer_dim,
        transformer_nhead=args.n_heads,
        transformer_num_layers=args.n_layers,
        transformer_dim_feedforward=args.ff_dim,
        dropout=args.dropout,
        target_length=model_input_length,
        use_transformer=use_transformer
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        save_dir=args.output_dir,
        early_stopping_patience=args.patience
    )
    
    print("\nTraining complete!")


def cv_mode(args):
    """Run cross-validation."""
    print("="*60)
    print("Cross-Validation Mode")
    print("="*60)
    
    # Load data
    df = pd.read_csv(args.labels_csv)
    xml_paths = df['xml_path'].tolist()
    labels = df['label'].tolist()
    
    print(f"Loaded {len(xml_paths)} samples")
    
    # Run CV
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cv_results = stratified_kfold_cv(
        xml_paths=xml_paths,
        labels=labels,
        n_splits=args.n_folds,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        xml_dir=args.xml_dir if args.xml_dir else None,
        target_length=args.target_length,
        output_dir=args.output_dir,
        device=device,
        cnn_base_channels=args.cnn_channels,
        cnn_kernel_size=args.cnn_kernel_size,
        transformer_d_model=args.transformer_dim,
        transformer_nhead=args.n_heads,
        transformer_num_layers=args.n_layers,
        transformer_dim_feedforward=args.ff_dim,
        dropout=args.dropout
    )
    
    print("\nCross-validation complete!")


def inference_mode(args):
    """Run inference."""
    print("="*60)
    print("Inference Mode")
    print("="*60)
    
    if args.xml_path:
        # Single file
        predictor = POAFPredictor(args.model_path, device=args.device)
        result = predictor.predict_single(args.xml_path)
        print(f"\nPrediction: {result['prediction']}")
        print(f"Probability: {result['probability']:.4f}")
    elif args.xml_dir:
        # Directory
        results_df = predict_from_directory(
            args.model_path,
            args.xml_dir,
            output_path=args.output,
            batch_size=args.batch_size,
            device=args.device
        )
        print(f"\nPredictions summary:")
        print(results_df['prediction'].value_counts())
        if args.output:
            print(f"\nResults saved to {args.output}")


def train_median_beat_cnn_mode(args):
    """Train median-beat CNN model."""
    print("="*60)
    print("Training Median-Beat CNN")
    print("="*60)
    
    # Load data - use load_cohort_data for all cases to ensure path fixing
    if args.cohort and args.cohort.lower() != 'global':
        df = load_cohort_data(args.labels_csv, args.cohort.lower(), validate_xml=True)
    else:
        # For global cohort, still use load_cohort_data to fix paths
        df = load_cohort_data(args.labels_csv, 'global', validate_xml=True)
    
    xml_paths = df['xml_path'].tolist()
    labels = df['label'].tolist()
    patient_ids = df['patient_id'].tolist() if 'patient_id' in df.columns else None
    
    # Extract clinical features if available
    clinical_features = None
    if 'gender' in df.columns and 'age_at_surgery' in df.columns:
        clinical_features = [
            {'gender': row.get('gender'), 'age_at_surgery': row.get('age_at_surgery')}
            for _, row in df.iterrows()
        ]
        print(f"Loaded clinical features: {sum(1 for c in clinical_features if c.get('gender') is not None)}/{len(clinical_features)} with gender, "
              f"{sum(1 for c in clinical_features if c.get('age_at_surgery') is not None)}/{len(clinical_features)} with age")
    else:
        print("No clinical features found in data")
    
    print(f"Loaded {len(xml_paths)} samples")
    print(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
    
    # Calculate window length
    if args.target_sampling_rate:
        target_length = int((args.pre_ms + args.post_ms) * args.target_sampling_rate / 1000.0)
        print(f"Window: {args.pre_ms}ms before R + {args.post_ms}ms after R")
        print(f"Target sampling rate: {args.target_sampling_rate} Hz")
        print(f"Target window length: {target_length} samples")
    else:
        print(f"Window: {args.pre_ms}ms before R + {args.post_ms}ms after R")
        print("Using original sampling rate from XML")
    
    # Create datasets
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split
    
    # Split data
    train_xmls, temp_xmls, train_labels, temp_labels = train_test_split(
        xml_paths, labels, test_size=0.3, stratify=labels, random_state=42
    )
    val_xmls, test_xmls, val_labels, test_labels = train_test_split(
        temp_xmls, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42
    )
    
    # Split clinical features if available
    train_clinical = None
    val_clinical = None
    test_clinical = None
    if clinical_features is not None:
        train_indices = [xml_paths.index(x) for x in train_xmls]
        val_indices = [xml_paths.index(x) for x in val_xmls]
        test_indices = [xml_paths.index(x) for x in test_xmls]
        train_clinical = [clinical_features[i] for i in train_indices]
        val_clinical = [clinical_features[i] for i in val_indices]
        test_clinical = [clinical_features[i] for i in test_indices]
    
    train_dataset = MedianBeatECGDataset(
        xml_paths=train_xmls,
        labels=train_labels,
        xml_dir=args.xml_dir if args.xml_dir else None,
        pre_ms=args.pre_ms,
        post_ms=args.post_ms,
        target_sampling_rate=args.target_sampling_rate,
        normalize=True,
        emphasize_atrial_leads=args.emphasize_atrial_leads,
        augment=False,  # No augmentation for CPU stability
        use_pwave_features=False,  # Use fiducial features instead
        clinical_features=train_clinical,
        use_fiducial_features=True  # Enable fiducial feature extraction
    )
    
    val_dataset = MedianBeatECGDataset(
        xml_paths=val_xmls,
        labels=val_labels,
        xml_dir=args.xml_dir if args.xml_dir else None,
        pre_ms=args.pre_ms,
        post_ms=args.post_ms,
        target_sampling_rate=args.target_sampling_rate,
        normalize=True,
        emphasize_atrial_leads=args.emphasize_atrial_leads,
        augment=False,
        use_pwave_features=False,
        clinical_features=val_clinical,
        use_fiducial_features=True
    )
    
    test_dataset = MedianBeatECGDataset(
        xml_paths=test_xmls,
        labels=test_labels,
        xml_dir=args.xml_dir if args.xml_dir else None,
        pre_ms=args.pre_ms,
        post_ms=args.post_ms,
        target_sampling_rate=args.target_sampling_rate,
        normalize=True,
        emphasize_atrial_leads=args.emphasize_atrial_leads,
        augment=False,
        use_pwave_features=False,
        clinical_features=test_clinical,
        use_fiducial_features=True
    )
    
    # Create balanced sampler for training
    from torch.utils.data import WeightedRandomSampler
    import numpy as np
    
    train_labels_arr = np.array(train_labels, dtype=np.int64)
    class_counts = np.bincount(train_labels_arr)
    class_weights = 1.0 / class_counts.astype(np.float32)
    sample_weights = class_weights[train_labels_arr]
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Create dataloaders with CPU-optimized settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=False,  # Use sampler instead
        num_workers=0,  # CRITICAL: 0 for CPU
        pin_memory=False,  # CRITICAL: False for CPU
        persistent_workers=False  # CRITICAL: False for CPU
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # CRITICAL: 0 for CPU
        pin_memory=False,  # CRITICAL: False for CPU
        persistent_workers=False  # CRITICAL: False for CPU
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # CRITICAL: 0 for CPU
        pin_memory=False,  # CRITICAL: False for CPU
        persistent_workers=False  # CRITICAL: False for CPU
    )
    
    # Create model - use FusionCNN with fiducial features + clinical features
    from src.model.fusion_cnn import FusionCNN
    
    use_clinical = clinical_features is not None and any(
        (c and (c.get('gender') is not None or c.get('age_at_surgery') is not None))
        for c in clinical_features[:10] if c
    )
    
    model = FusionCNN(
        cnn_model=None,
        engineered_feature_dim=7,  # Fiducial-based P-wave features
        clinical_feature_dim=2 if use_clinical else 0,
        dropout=0.25
    )
    print("Using FusionCNN with:")
    print("  - InceptionTime-style multi-scale CNN backbone")
    print("  - Fiducial-based P-wave features (7 features)")
    if use_clinical:
        print("  - Clinical features (gender + age)")
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        save_dir=args.output_dir,
        early_stopping_patience=2,  # CRITICAL: patience=2 for faster iteration
        use_focal_loss=False,  # Use BCEWithLogitsLoss
        pos_weight=1.0,  # CRITICAL: Use balanced sampling instead of pos_weight
        scheduler_type="plateau"
    )
    
    # Evaluate on test set
    from src.training.metrics import evaluate_model
    test_metrics, y_true, y_pred, y_proba = evaluate_model(model, test_loader, device)
    
    print("\nTest Set Results:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\nTraining complete!")


def eval_median_beat_cnn_mode(args):
    """Run patient-level cross-validation for median-beat CNN."""
    from src.training.patient_level_cv import patient_level_median_beat_cv
    
    print("="*60)
    print("Patient-Level Cross-Validation: Median-Beat CNN")
    print("="*60)
    
    # Determine if ablation mode
    use_comprehensive_features = not getattr(args, 'no_comprehensive_features', False)
    if not use_comprehensive_features:
        print("="*60)
        print("ABLATION MODE: Using ECG + age + sex ONLY (no extracted features)")
        print("="*60)
    
    # Run patient-level CV
    cv_results = patient_level_median_beat_cv(
        labels_csv_path=args.labels_csv,
        cohort_name=args.cohort.lower() if args.cohort else 'global',
        n_folds=args.n_folds,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        xml_dir=args.xml_dir if args.xml_dir else None,
        pre_ms=args.pre_ms,
        post_ms=args.post_ms,
        target_sampling_rate=args.target_sampling_rate,
        device=torch.device(args.device if torch.cuda.is_available() else "cpu"),
        output_dir=args.output_dir,
        random_seed=42,
        use_fiducial_features=True,
        use_clinical_features=True,
        use_comprehensive_features=use_comprehensive_features  # Ablation flag
    )
    
    print("\nCross-validation complete!")
    print(f"Results saved to {args.output_dir}")
    
    # Function complete - patient_level_median_beat_cv handles everything
    return cv_results


def main():
    parser = argparse.ArgumentParser(description="POAF Deep Learning Pipeline")
    subparsers = parser.add_subparsers(dest='mode', help='Mode to run')
    
    # Common arguments
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    # Train parser
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--labels_csv', type=str, required=True, help='Path to labels CSV')
    train_parser.add_argument('--xml_dir', type=str, default='../data/raw/ecg_xml/deidentified', help='XML directory')
    train_parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    train_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    train_parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    train_parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    train_parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    train_parser.add_argument('--train_ratio', type=float, default=0.7, help='Train ratio')
    train_parser.add_argument('--val_ratio', type=float, default=0.15, help='Val ratio')
    train_parser.add_argument('--test_ratio', type=float, default=0.15, help='Test ratio')
    train_parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    train_parser.add_argument('--cnn_channels', type=int, default=64, help='CNN base channels')
    train_parser.add_argument('--cnn_kernel_size', type=int, default=15, help='CNN kernel size')
    train_parser.add_argument('--transformer_dim', type=int, default=512, help='Transformer dimension')
    train_parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads')
    train_parser.add_argument('--n_layers', type=int, default=4, help='Number of transformer layers')
    train_parser.add_argument('--ff_dim', type=int, default=2048, help='Feedforward dimension')
    train_parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    train_parser.add_argument('--target_length', type=int, default=None, help='Target ECG length (None = use full length)')
    train_parser.add_argument('--no_transformer', action='store_true', help='Use CNN-only model (no Transformer)')
    train_parser.add_argument('--use_windows', action='store_true', default=True, help='Extract multiple windows from each ECG')
    train_parser.add_argument('--no_windows', dest='use_windows', action='store_false', help='Disable window extraction (use full ECG)')
    train_parser.add_argument('--window_size', type=int, default=800, help='Size of each window (only if use_windows=True)')
    train_parser.add_argument('--window_stride', type=int, default=200, help='Stride between windows (only if use_windows=True)')
    
    # CV parser
    cv_parser = subparsers.add_parser('cv', help='Run cross-validation')
    cv_parser.add_argument('--labels_csv', type=str, required=True, help='Path to labels CSV')
    cv_parser.add_argument('--xml_dir', type=str, default='../data/raw/ecg_xml/deidentified', help='XML directory')
    cv_parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    cv_parser.add_argument('--n_folds', type=int, default=5, help='Number of folds')
    cv_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    cv_parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    cv_parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    cv_parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    cv_parser.add_argument('--cnn_channels', type=int, default=64, help='CNN base channels')
    cv_parser.add_argument('--cnn_kernel_size', type=int, default=15, help='CNN kernel size')
    cv_parser.add_argument('--transformer_dim', type=int, default=512, help='Transformer dimension')
    cv_parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads')
    cv_parser.add_argument('--n_layers', type=int, default=4, help='Number of transformer layers')
    cv_parser.add_argument('--ff_dim', type=int, default=2048, help='Feedforward dimension')
    cv_parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    cv_parser.add_argument('--target_length', type=int, default=None, help='Target ECG length (None = use full length)')
    
    # Inference parser
    inf_parser = subparsers.add_parser('infer', help='Run inference')
    inf_parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    inf_parser.add_argument('--xml_path', type=str, help='Path to single XML file')
    inf_parser.add_argument('--xml_dir', type=str, help='Directory containing XML files')
    inf_parser.add_argument('--output', type=str, help='Output CSV path')
    inf_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    
    # Train median-beat CNN parser
    train_mb_parser = subparsers.add_parser('train_median_beat_cnn', help='Train median-beat CNN')
    train_mb_parser.add_argument('--labels_csv', type=str, required=True, help='Path to labels CSV')
    train_mb_parser.add_argument('--xml_dir', type=str, default=None, help='XML directory')
    train_mb_parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    train_mb_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    train_mb_parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    train_mb_parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    train_mb_parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    train_mb_parser.add_argument('--patience', type=int, default=8, help='Early stopping patience')
    train_mb_parser.add_argument('--pre_ms', type=float, default=400.0, help='Milliseconds before R-peak')
    train_mb_parser.add_argument('--post_ms', type=float, default=400.0, help='Milliseconds after R-peak')
    train_mb_parser.add_argument('--target_sampling_rate', type=float, default=500.0, help='Target sampling rate (Hz)')
    train_mb_parser.add_argument('--emphasize_atrial_leads', action='store_true', default=True, help='Emphasize atrial leads')
    train_mb_parser.add_argument('--use_pwave_features', action='store_true', help='Use P-wave features (hybrid model)')
    train_mb_parser.add_argument('--cohort', type=str, default='global', help='Cohort name (global/cabg/valve)')
    
    # Eval median-beat CNN parser (cross-validation)
    eval_mb_parser = subparsers.add_parser('eval_median_beat_cnn', help='Cross-validate median-beat CNN')
    eval_mb_parser.add_argument('--labels_csv', type=str, required=True, help='Path to labels CSV')
    eval_mb_parser.add_argument('--xml_dir', type=str, default=None, help='XML directory')
    eval_mb_parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    eval_mb_parser.add_argument('--n_folds', type=int, default=5, help='Number of folds')
    eval_mb_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    eval_mb_parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    eval_mb_parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    eval_mb_parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    eval_mb_parser.add_argument('--pre_ms', type=float, default=400.0, help='Milliseconds before R-peak')
    eval_mb_parser.add_argument('--post_ms', type=float, default=400.0, help='Milliseconds after R-peak')
    eval_mb_parser.add_argument('--target_sampling_rate', type=float, default=500.0, help='Target sampling rate (Hz)')
    eval_mb_parser.add_argument('--emphasize_atrial_leads', action='store_true', default=True, help='Emphasize atrial leads')
    eval_mb_parser.add_argument('--use_pwave_features', action='store_true', help='Use P-wave features (hybrid model)')
    eval_mb_parser.add_argument('--cohort', type=str, default='global', help='Cohort name (global/cabg/valve)')
    eval_mb_parser.add_argument('--heldout_test_ratio', type=float, default=0.0, help='Ratio for held-out test set (0.0 = no held-out test, use CV only)')
    eval_mb_parser.add_argument('--no_comprehensive_features', action='store_true', help='ABLATION: Disable comprehensive ECG features (use ECG + age + sex only)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'cv':
        cv_mode(args)
    elif args.mode == 'infer':
        inference_mode(args)
    elif args.mode == 'train_median_beat_cnn':
        train_median_beat_cnn_mode(args)
    elif args.mode == 'eval_median_beat_cnn':
        eval_median_beat_cnn_mode(args)
    elif args.mode == 'cv_patient_level':
        # New patient-level CV mode
        from src.training.patient_level_cv import patient_level_median_beat_cv
        use_comprehensive_features = not getattr(args, 'no_comprehensive_features', False)
        patient_level_median_beat_cv(
            labels_csv_path=args.labels_csv,
            cohort_name=args.cohort.lower() if args.cohort else 'cabg',
            n_folds=args.n_folds,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            xml_dir=args.xml_dir if args.xml_dir else None,
            pre_ms=args.pre_ms,
            post_ms=args.post_ms,
            target_sampling_rate=args.target_sampling_rate,
            device=torch.device(args.device if torch.cuda.is_available() else "cpu"),
            output_dir=args.output_dir,
            random_seed=42,
            use_fiducial_features=True,
            use_clinical_features=True,
            use_comprehensive_features=use_comprehensive_features
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

