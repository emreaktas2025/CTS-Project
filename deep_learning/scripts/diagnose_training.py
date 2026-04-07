"""
Diagnostic script to analyze training issues and data quality.
"""

import sys
import os
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_utils import load_cohort_data
from src.dataset import ECGDataset
from src.xml_parser import parse_philips_xml
from src.preprocessing import preprocess_ecg_enhanced
import matplotlib.pyplot as plt

def diagnose_data_quality(cohort_name='cabg', n_samples=10):
    """Check data quality issues."""
    print("="*70)
    print("DATA QUALITY DIAGNOSTICS")
    print("="*70)
    
    # Load data
    df = load_cohort_data('data/labels.csv', cohort_name, validate_xml=True)
    print(f"\nCohort: {cohort_name.upper()}")
    print(f"Total patients: {len(df)}")
    print(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Check a few ECGs
    print("\n" + "-"*70)
    print("ECG Signal Quality Check (sample of ECGs)")
    print("-"*70)
    
    sample_df = df.sample(min(n_samples, len(df)), random_state=42)
    
    signal_stats = []
    for idx, row in sample_df.iterrows():
        xml_path = row['xml_path']
        try:
            ecg_raw, meta = parse_philips_xml(xml_path)
            ecg_proc = preprocess_ecg_enhanced(ecg_raw, emphasize_atrial_leads=True)
            
            # Check signal quality
            for lead_idx in range(12):
                lead_signal = ecg_proc[lead_idx, :]
                signal_stats.append({
                    'patient': row['patient_id'],
                    'lead': lead_idx,
                    'mean': np.mean(lead_signal),
                    'std': np.std(lead_signal),
                    'min': np.min(lead_signal),
                    'max': np.max(lead_signal),
                    'zeros': np.sum(np.abs(lead_signal) < 1e-6) / len(lead_signal)
                })
        except Exception as e:
            print(f"  Error processing {row['patient_id']}: {e}")
    
    stats_df = pd.DataFrame(signal_stats)
    print(f"\nSignal Statistics (across {len(sample_df)} patients):")
    print(f"  Mean std: {stats_df['std'].mean():.4f}")
    print(f"  Leads with >20% zeros: {(stats_df['zeros'] > 0.2).sum()}")
    print(f"  Leads with std < 0.1: {(stats_df['std'] < 0.1).sum()}")
    
    # Check label quality
    print("\n" + "-"*70)
    print("Label Quality Check")
    print("-"*70)
    print(f"  Positive rate: {df['label'].mean():.4f}")
    print(f"  Class imbalance ratio: {(df['label'] == 0).sum() / (df['label'] == 1).sum():.2f}")
    
    return df, stats_df

def diagnose_model_output(model_path, dataloader, device):
    """Check if model is producing meaningful outputs."""
    print("\n" + "="*70)
    print("MODEL OUTPUT DIAGNOSTICS")
    print("="*70)
    
    from src.model.ecg_cnn_encoder import ECGCNNEncoder
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model = ECGCNNEncoder(in_channels=12, dropout=0.3)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    # Get predictions
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for ecg, labels in dataloader:
            ecg = ecg.to(device)
            logits = model(ecg)
            all_logits.extend(logits.cpu().numpy().flatten())
            all_labels.extend(labels.numpy())
    
    all_logits = np.array(all_logits)
    all_labels = np.array(all_labels)
    all_probs = 1 / (1 + np.exp(-all_logits))  # sigmoid
    
    print(f"\nPrediction Statistics:")
    print(f"  Logit range: [{all_logits.min():.4f}, {all_logits.max():.4f}]")
    print(f"  Logit mean: {all_logits.mean():.4f}, std: {all_logits.std():.4f}")
    print(f"  Probability range: [{all_probs.min():.4f}, {all_probs.max():.4f}]")
    print(f"  Probability mean: {all_probs.mean():.4f}")
    
    # Check separation
    pos_probs = all_probs[all_labels == 1]
    neg_probs = all_probs[all_labels == 0]
    
    print(f"\nClass Separation:")
    print(f"  Positive class prob: mean={pos_probs.mean():.4f}, std={pos_probs.std():.4f}")
    print(f"  Negative class prob: mean={neg_probs.mean():.4f}, std={neg_probs.std():.4f}")
    print(f"  Separation (pos_mean - neg_mean): {pos_probs.mean() - neg_probs.mean():.4f}")
    
    if abs(pos_probs.mean() - neg_probs.mean()) < 0.05:
        print("  ⚠️  WARNING: Very poor class separation - model is not learning!")
    
    return all_probs, all_labels

if __name__ == "__main__":
    # Run diagnostics
    df, stats = diagnose_data_quality('cabg', n_samples=20)
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    print("""
If AUC is still low (~0.5-0.6), consider:
1. Check if labels are correct (verify with clinical team)
2. Try even shorter windows (300 samples) for P-wave focus
3. Increase model capacity slightly
4. Try different learning rates (1e-3, 5e-4, 1e-4)
5. Check if preprocessing is too aggressive (try without atrial emphasis)
6. Consider ensemble of multiple models
7. Verify ECG signal quality - some ECGs might be too noisy
    """)

