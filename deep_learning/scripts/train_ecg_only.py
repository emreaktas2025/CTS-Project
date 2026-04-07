"""
Main training script for ECG-only POAF prediction pipeline.

Trains separate models for CABG-only and Valve-only cohorts.
"""

import argparse
import os
import sys
import torch
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_utils import load_cohort_data
from src.splits import create_patient_splits, save_test_ids, create_cv_splits, save_cv_splits
from src.dataset import ECGDataset
from src.model.ecg_cnn_encoder import ECGCNNEncoder
from src.training.train import train_model
from src.training.crossval import patient_level_cv
from src.evaluation import evaluate_patient_level, evaluate_both_aggregations
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_weighted_sampler(dataset: ECGDataset):
    """Create WeightedRandomSampler for class imbalance."""
    # Get labels (window labels if using windows, otherwise patient labels)
    if dataset.use_windows and dataset.window_labels is not None:
        labels = dataset.window_labels
    else:
        labels = dataset.labels
    
    # Calculate class weights
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    
    # Create sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def main():
    parser = argparse.ArgumentParser(description="Train ECG-only POAF prediction model")
    parser.add_argument("--cohort", type=str, required=True, choices=['cabg', 'valve', 'global'],
                       help="Cohort to train on")
    parser.add_argument("--labels_csv", type=str, default="data/processed/labels.csv",
                       help="Path to labels CSV")
    parser.add_argument("--output_dir", type=str, default="deep_learning/output",
                       help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (higher for small dataset)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--target_length", type=int, default=1200, help="Target ECG length")
    parser.add_argument("--window_size", type=int, default=400, help="Window size (shorter for P-wave focus)")
    parser.add_argument("--window_stride", type=int, default=100, help="Window stride (smaller for more windows)")
    parser.add_argument("--use_enhanced_preprocessing", action="store_true", default=True, help="Use enhanced preprocessing (atrial lead emphasis)")
    parser.add_argument("--use_focal_loss", action="store_true", default=True, help="Use focal loss for class imbalance")
    parser.add_argument("--use_beat_windows", action="store_true", help="Use beat-centered windows (R-peak aligned)")
    parser.add_argument("--beat_window_size", type=int, default=600, help="Size of beat-centered window")
    parser.add_argument("--beat_preload", action="store_true", help="Preload and cache beat windows")
    parser.add_argument("--use_patient_level_loss", action="store_true", help="Use patient-level loss (aggregate windows by patient)")
    parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    parser.add_argument("--n_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    logger.info(f"Training on {args.cohort.upper()} cohort")
    
    # Load cohort data
    cohort_df = load_cohort_data(args.labels_csv, args.cohort, validate_xml=True)
    
    # Create patient-level splits
    train_val_df, test_df = create_patient_splits(
        cohort_df, test_ratio=0.3, random_seed=args.random_seed
    )
    
    # Save test IDs
    save_test_ids(test_df, args.cohort, output_dir="deep_learning/data/splits")
    
    # Create output directory
    cohort_output_dir = os.path.join(args.output_dir, f"output_{args.cohort}")
    os.makedirs(cohort_output_dir, exist_ok=True)
    
    if args.cv:
        # Cross-validation mode
        logger.info("Running cross-validation...")
        
        # Create CV splits
        cv_splits = create_cv_splits(
            train_val_df, n_splits=args.n_folds, random_seed=args.random_seed
        )
        
        # Save CV splits
        save_cv_splits(cv_splits, args.cohort, output_dir="deep_learning/data/splits")
        
        # Run patient-level CV
        use_windows = not args.use_beat_windows
        cv_results = patient_level_cv(
            train_val_df=train_val_df,
            cv_splits=cv_splits,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            target_length=args.target_length,
            window_size=args.window_size,
            window_stride=args.window_stride,
            device=device,
            output_dir=cohort_output_dir,
            model_type="ecg_cnn_encoder",
            use_beat_windows=args.use_beat_windows,
            beat_window_size=args.beat_window_size,
            use_patient_level_loss=args.use_patient_level_loss
        )
        
        logger.info("Cross-validation complete!")
        logger.info(f"Results saved to {cohort_output_dir}")
        
    else:
        # Single train/val/test split
        logger.info("Running single train/val/test split...")
        
        # Further split train_val into train and val
        train_df, val_df = create_patient_splits(
            train_val_df, test_ratio=0.15, random_seed=args.random_seed
        )
        
        # Prepare data
        train_xmls = train_df['xml_path'].tolist()
        train_labels = train_df['label'].tolist()
        train_patient_ids = train_df['patient_id'].tolist()
        
        val_xmls = val_df['xml_path'].tolist()
        val_labels = val_df['label'].tolist()
        val_patient_ids = val_df['patient_id'].tolist()
        
        test_xmls = test_df['xml_path'].tolist()
        test_labels = test_df['label'].tolist()
        test_patient_ids = test_df['patient_id'].tolist()
        
        # Create datasets with enhanced preprocessing
        # Use beat windows if specified, otherwise use regular windows
        use_windows = not args.use_beat_windows
        
        train_dataset = ECGDataset(
            xml_paths=train_xmls,
            labels=train_labels,
            target_length=args.target_length,
            normalize=True,
            apply_filter=True,
            augment=True,
            use_windows=use_windows,
            window_size=args.window_size,
            window_stride=args.window_stride,
            use_enhanced_preprocessing=args.use_enhanced_preprocessing,
            use_beat_features=False,
            use_beat_windows=args.use_beat_windows,
            beat_window_size=args.beat_window_size,
            beat_preload=args.beat_preload
        )
        
        val_dataset = ECGDataset(
            xml_paths=val_xmls,
            labels=val_labels,
            target_length=args.target_length,
            normalize=True,
            apply_filter=True,
            augment=False,
            use_windows=use_windows,
            window_size=args.window_size,
            window_stride=args.window_stride,
            use_enhanced_preprocessing=args.use_enhanced_preprocessing,
            use_beat_features=False,
            use_beat_windows=args.use_beat_windows,
            beat_window_size=args.beat_window_size,
            beat_preload=args.beat_preload
        )
        
        test_dataset = ECGDataset(
            xml_paths=test_xmls,
            labels=test_labels,
            target_length=args.target_length,
            normalize=True,
            apply_filter=True,
            augment=False,
            use_windows=use_windows,
            window_size=args.window_size,
            window_stride=args.window_stride,
            use_enhanced_preprocessing=args.use_enhanced_preprocessing,
            use_beat_features=False,
            use_beat_windows=args.use_beat_windows,
            beat_window_size=args.beat_window_size,
            beat_preload=args.beat_preload
        )
        
        # Create weighted sampler for training
        train_sampler = create_weighted_sampler(train_dataset)
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
        )
        
        # Create model
        model = ECGCNNEncoder(in_channels=12, dropout=0.3)
        logger.info(f"Model parameters: {model.count_parameters():,}")
        
        # Train with focal loss
        save_dir = os.path.join(cohort_output_dir, "models")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.num_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            save_dir=save_dir,
            early_stopping_patience=10,
            use_focal_loss=args.use_focal_loss,
            focal_alpha=0.3,  # Conservative alpha to prevent collapse
            focal_gamma=1.5,
            scheduler_type="plateau",  # Use plateau scheduler for better convergence
            use_patient_level_loss=args.use_patient_level_loss
        )
        
        # Evaluate on test set (patient-level)
        logger.info("\nEvaluating on test set (patient-level)...")
        test_results = evaluate_both_aggregations(
            model, test_loader, device, patient_ids=test_patient_ids
        )
        
        logger.info("\nTest Results - Mean Aggregation:")
        for key, value in test_results['mean']['metrics'].items():
            if isinstance(value, (int, float)):
                logger.info(f"  {key}: {value:.4f}")
        
        logger.info("\nTest Results - Max Aggregation:")
        for key, value in test_results['max']['metrics'].items():
            if isinstance(value, (int, float)):
                logger.info(f"  {key}: {value:.4f}")
        
        logger.info(f"\nTraining complete! Model saved to {save_dir}")


if __name__ == "__main__":
    main()

