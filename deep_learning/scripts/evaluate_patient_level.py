"""
Patient-level evaluation script.

Loads a trained model and evaluates on test set with patient-level aggregation.
"""

import argparse
import os
import sys
import torch
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_utils import load_cohort_data
from src.splits import load_test_ids
from src.dataset import ECGDataset
from src.model.ecg_cnn_encoder import ECGCNNEncoder
from src.evaluation import evaluate_both_aggregations
from torch.utils.data import DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model at patient level")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--cohort", type=str, required=True, choices=['cabg', 'valve', 'global'],
                       help="Cohort name")
    parser.add_argument("--labels_csv", type=str, default="data/processed/labels.csv",
                       help="Path to labels CSV")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--target_length", type=int, default=1200, help="Target ECG length")
    parser.add_argument("--window_size", type=int, default=600, help="Window size")
    parser.add_argument("--window_stride", type=int, default=200, help="Window stride")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--output_dir", type=str, default="deep_learning/output/evaluation",
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Load cohort data
    cohort_df = load_cohort_data(args.labels_csv, args.cohort, validate_xml=True)
    
    # Load test patient IDs
    try:
        test_patient_ids = load_test_ids(args.cohort, splits_dir="deep_learning/data/splits")
        test_df = cohort_df[cohort_df['patient_id'].isin(test_patient_ids)].copy()
        logger.info(f"Loaded {len(test_df)} test patients from saved splits")
    except FileNotFoundError:
        logger.warning("Test IDs file not found, using all patients as test set")
        test_df = cohort_df.copy()
    
    # Prepare test data
    test_xmls = test_df['xml_path'].tolist()
    test_labels = test_df['label'].tolist()
    test_patient_ids_list = test_df['patient_id'].tolist()
    
    # Create test dataset
    test_dataset = ECGDataset(
        xml_paths=test_xmls,
        labels=test_labels,
        target_length=args.target_length,
        normalize=True,
        apply_filter=True,
        augment=False,
        use_windows=True,
        window_size=args.window_size,
        window_stride=args.window_stride
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    model = ECGCNNEncoder(in_channels=12, dropout=0.3)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    logger.info(f"Model parameters: {model.count_parameters():,}")
    
    # Evaluate
    logger.info("Evaluating on test set...")
    results = evaluate_both_aggregations(
        model, test_loader, device, patient_ids=test_patient_ids_list, threshold=args.threshold
    )
    
    # Print results
    logger.info("\n" + "="*60)
    logger.info("PATIENT-LEVEL EVALUATION RESULTS")
    logger.info("="*60)
    
    logger.info("\nMean Aggregation:")
    for key, value in results['mean']['metrics'].items():
        if isinstance(value, (int, float)):
            logger.info(f"  {key}: {value:.4f}")
    
    logger.info("\nMax Aggregation:")
    for key, value in results['max']['metrics'].items():
        if isinstance(value, (int, float)):
            logger.info(f"  {key}: {value:.4f}")
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, f"evaluation_{args.cohort}.csv")
    
    results_df = pd.DataFrame({
        'patient_id': test_patient_ids_list,
        'label': test_labels,
        'prob_mean': results['mean']['patient_probs'],
        'prob_max': results['max']['patient_probs'],
        'pred_mean': (results['mean']['patient_probs'] >= args.threshold).astype(int),
        'pred_max': (results['max']['patient_probs'] >= args.threshold).astype(int)
    })
    
    results_df.to_csv(results_path, index=False)
    logger.info(f"\nResults saved to {results_path}")
    
    # Save summary metrics
    summary_path = os.path.join(args.output_dir, f"summary_{args.cohort}.txt")
    with open(summary_path, 'w') as f:
        f.write("PATIENT-LEVEL EVALUATION SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write("Mean Aggregation:\n")
        for key, value in results['mean']['metrics'].items():
            if isinstance(value, (int, float)):
                f.write(f"  {key}: {value:.4f}\n")
        f.write("\nMax Aggregation:\n")
        for key, value in results['max']['metrics'].items():
            if isinstance(value, (int, float)):
                f.write(f"  {key}: {value:.4f}\n")
    
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

