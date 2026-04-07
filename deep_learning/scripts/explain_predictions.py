"""
Explainability script for ECG-only POAF predictions.

Computes saliency maps, lead importance, and temporal importance for test patients.
"""

import argparse
import os
import sys
import torch
import pandas as pd
import numpy as np
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_utils import load_cohort_data
from src.splits import load_test_ids
from src.dataset import ECGDataset
from src.model.ecg_cnn_encoder import ECGCNNEncoder
from src.explainability import (
    compute_saliency_maps, compute_lead_importance, compute_temporal_importance,
    plot_saliency_overlay, analyze_patient_explainability
)
from src.xml_parser import parse_philips_xml
from src.preprocessing import preprocess_ecg, enforce_fixed_length
from torch.utils.data import DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Explain predictions using saliency maps")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--cohort", type=str, required=True, choices=['cabg', 'valve', 'global'],
                       help="Cohort name")
    parser.add_argument("--labels_csv", type=str, default="data/processed/labels.csv",
                       help="Path to labels CSV")
    parser.add_argument("--n_patients", type=int, default=10, help="Number of patients to analyze")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--output_dir", type=str, default="deep_learning/output/explainability",
                       help="Output directory")
    parser.add_argument("--target_length", type=int, default=1200, help="Target ECG length")
    parser.add_argument("--window_size", type=int, default=600, help="Window size")
    parser.add_argument("--window_stride", type=int, default=200, help="Window stride")
    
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
        logger.warning("Test IDs file not found, using all patients")
        test_df = cohort_df.copy()
    
    # Sample patients to analyze
    if len(test_df) > args.n_patients:
        test_df = test_df.sample(n=args.n_patients, random_state=42)
    
    logger.info(f"Analyzing {len(test_df)} patients")
    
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
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Analyze each patient
    all_lead_importances = []
    all_temporal_importances = []
    patient_results = []
    
    for idx, row in test_df.iterrows():
        patient_id = row['patient_id']
        xml_path = row['xml_path']
        label = row['label']
        
        logger.info(f"\nAnalyzing patient {patient_id} (label={label})...")
        
        try:
            # Parse and preprocess ECG
            ecg_raw, metadata = parse_philips_xml(xml_path)
            ecg_fixed = enforce_fixed_length(ecg_raw, target_length=args.target_length)
            ecg_proc = preprocess_ecg(
                ecg_fixed, normalize=True, apply_filter=True, remove_baseline=True
            )
            
            # Extract windows
            windows = []
            for start in range(0, args.target_length - args.window_size + 1, args.window_stride):
                window = ecg_proc[:, start:start + args.window_size]
                windows.append(torch.from_numpy(window).float().unsqueeze(0))
            
            if len(windows) == 0:
                logger.warning(f"No windows extracted for patient {patient_id}")
                continue
            
            # Analyze explainability
            result = analyze_patient_explainability(
                model, windows, device, patient_id, output_dir=args.output_dir
            )
            result['label'] = int(label)
            patient_results.append(result)
            
            all_lead_importances.append(result['lead_importance'])
            all_temporal_importances.append(result['temporal_importance'])
            
        except Exception as e:
            logger.error(f"Error analyzing patient {patient_id}: {e}")
            continue
    
    # Aggregate lead importance across all patients
    logger.info("\n" + "="*60)
    logger.info("AGGREGATE LEAD IMPORTANCE (All Patients)")
    logger.info("="*60)
    
    # Average lead importance across patients
    lead_importance_avg = {}
    for lead in all_lead_importances[0].keys():
        lead_importance_avg[lead] = np.mean([li[lead] for li in all_lead_importances])
    
    # Sort by importance
    sorted_leads = sorted(lead_importance_avg.items(), key=lambda x: x[1], reverse=True)
    
    logger.info("\nTop 5 Most Important Leads:")
    for lead, importance in sorted_leads[:5]:
        logger.info(f"  {lead}: {importance:.4f}")
    
    # Aggregate temporal importance
    logger.info("\n" + "="*60)
    logger.info("AGGREGATE TEMPORAL IMPORTANCE (All Patients)")
    logger.info("="*60)
    
    temporal_importance_avg = {
        'p_wave': np.mean([ti['p_wave'] for ti in all_temporal_importances]),
        'pr_segment': np.mean([ti['pr_segment'] for ti in all_temporal_importances]),
        'qrs_st': np.mean([ti['qrs_st'] for ti in all_temporal_importances])
    }
    
    logger.info("\nTemporal Region Importance:")
    for region, importance in temporal_importance_avg.items():
        logger.info(f"  {region}: {importance:.4f}")
    
    # Save results
    results_path = os.path.join(args.output_dir, f"explainability_{args.cohort}.json")
    with open(results_path, 'w') as f:
        json.dump({
            'cohort': args.cohort,
            'n_patients': len(patient_results),
            'aggregate_lead_importance': lead_importance_avg,
            'aggregate_temporal_importance': temporal_importance_avg,
            'patient_results': patient_results
        }, f, indent=2)
    
    logger.info(f"\nResults saved to {results_path}")
    
    # Save summary text
    summary_path = os.path.join(args.output_dir, f"summary_{args.cohort}.txt")
    with open(summary_path, 'w') as f:
        f.write("EXPLAINABILITY ANALYSIS SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write("Top 5 Most Important Leads:\n")
        for lead, importance in sorted_leads[:5]:
            f.write(f"  {lead}: {importance:.4f}\n")
        f.write("\nTemporal Region Importance:\n")
        for region, importance in temporal_importance_avg.items():
            f.write(f"  {region}: {importance:.4f}\n")
    
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

