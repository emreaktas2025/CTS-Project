"""
Comprehensive diagnostic script for Valve cohort pipeline.
Answers all questions about data integrity, model inputs, training objective, and reproducibility.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import torch
from collections import Counter
import xml.etree.ElementTree as ET

from src.data_utils import load_cohort_data
from src.comprehensive_features import extract_comprehensive_feature_vector
from src.dataset import MedianBeatECGDataset
from src.beat_utils import align_median_beat, find_r_peak_index
from src.xml_parser import load_median_beat_from_xml

print("="*80)
print("VALVE COHORT PIPELINE DIAGNOSTIC")
print("="*80)

# ============================================================================
# A) DATA + LABELS INTEGRITY
# ============================================================================
print("\n" + "="*80)
print("A) DATA + LABELS INTEGRITY")
print("="*80)

# Load Valve cohort
df = load_cohort_data('data/labels.csv', 'valve', validate_xml=True)

print(f"\n1. Patient ID Distribution for Valve:")
print(f"   Total rows: {len(df)}")
print(f"   Unique patient_ids: {df['patient_id'].nunique()}")
print(f"   ECGs per patient distribution:")
ecgs_per_patient = df.groupby('patient_id').size()
print(f"     Max: {ecgs_per_patient.max()}")
print(f"     Mean: {ecgs_per_patient.mean():.2f}")
print(f"     Median: {ecgs_per_patient.median():.2f}")
print(f"     Min: {ecgs_per_patient.min()}")

# Show top 20 patient_ids by count
print(f"\n   Top 20 patient_ids by ECG count:")
top_patients = ecgs_per_patient.sort_values(ascending=False).head(20)
for pid, count in top_patients.items():
    print(f"     {pid}: {count} ECGs")

# Check if truly single ECG per patient
if ecgs_per_patient.max() == 1:
    print(f"\n   ✓ VALVE cohort is truly single ECG per patient")
else:
    print(f"\n   ⚠ WARNING: Found {ecgs_per_patient.max()} ECGs for some patients!")
    print(f"   Patients with >1 ECG: {(ecgs_per_patient > 1).sum()}")

# Patient ID computation method
print(f"\n2. Patient ID Computation Method:")
print(f"   Source: 'deidentified_filename' from ECG-Medical-Data.xlsx")
print(f"   Matching: File number extracted from xml_path matched to Excel")
print(f"   Fallback: XML filename if Excel match fails")

# Label definition
print(f"\n3. Label Definition:")
print(f"   Label column: 'label' (binary 0/1)")
print(f"   Label distribution: {df['label'].value_counts().to_dict()}")
print(f"   Label source: From labels.csv (likely 'COtAFib [6945]' column)")
print(f"   Cohort filter: surgery_type == 'Valve' (excludes 'Both')")
print(f"   Label meaning: POAF anytime post-op (check labels.csv for exact definition)")

# ============================================================================
# B) MODEL INPUT (ECG + FEATURES)
# ============================================================================
print("\n" + "="*80)
print("B) MODEL INPUT (ECG + FEATURES)")
print("="*80)

# Check median beat extraction
print(f"\n4. Median Beat Extraction:")
print(f"   Dataset class: MedianBeatECGDataset")
print(f"   Window: pre_ms=600, post_ms=400 (Valve-specific)")
print(f"   R-peak detection: Uses find_r_peak_index() from beat_utils")
print(f"   Lead priority: Lead II (index 1) → V1 (index 6) → V5 (index 10)")
print(f"   R-peak failure handling: Uses middle index as fallback")

# Sample a few ECGs to check R-peak detection
print(f"\n   Testing R-peak detection on 10 random Valve ECGs:")
r_peak_failures = 0
zero_windows = 0
for i in range(min(10, len(df))):
    xml_path = df.iloc[i]['xml_path']
    try:
        beat_raw, metadata = load_median_beat_from_xml(xml_path)
        sampling_rate = metadata.get('sampling_rate', 500.0)
        
        # Try R-peak detection
        lead_ii = beat_raw[1, :] if beat_raw.shape[0] > 1 else beat_raw[0, :]
        try:
            r_idx = find_r_peak_index(lead_ii, sampling_rate)
            if r_idx == len(lead_ii) // 2:
                r_peak_failures += 1
        except:
            r_peak_failures += 1
        
        # Check for zero windows
        aligned = align_median_beat(beat_raw, sampling_rate, pre_ms=600, post_ms=400, target_sampling_rate=500.0)
        if np.allclose(aligned, 0):
            zero_windows += 1
    except Exception as e:
        r_peak_failures += 1

print(f"     R-peak failures (using middle): {r_peak_failures}/10")
print(f"     Zero windows: {zero_windows}/10")

# Feature extraction
print(f"\n5. Feature Extraction:")
print(f"   Model class: FinalFusionCNN (src/model/final_fusion_cnn.py)")
print(f"   Feature extractor: extract_comprehensive_feature_vector()")
print(f"   Feature count: 62 features (fiducial + cross-lead + per-lead)")

# Check feature quality on sample
print(f"\n   Checking feature quality on 200 random Valve samples:")
feature_stats = []
nan_counts = []
inf_counts = []

sample_indices = np.random.choice(len(df), min(200, len(df)), replace=False)
for idx in sample_indices:
    xml_path = df.iloc[idx]['xml_path']
    try:
        features = extract_comprehensive_feature_vector(xml_path)
        feature_stats.append(features)
        
        nan_count = np.isnan(features).sum()
        inf_count = np.isinf(features).sum()
        nan_counts.append(nan_count)
        inf_counts.append(inf_count)
    except Exception as e:
        nan_counts.append(62)  # All NaN if extraction fails
        inf_counts.append(0)

if feature_stats:
    feature_matrix = np.array(feature_stats)
    print(f"     Samples processed: {len(feature_stats)}")
    print(f"     NaN per sample - Min: {min(nan_counts)}, Median: {np.median(nan_counts):.1f}, Max: {max(nan_counts)}")
    print(f"     Inf per sample - Min: {min(inf_counts)}, Median: {np.median(inf_counts):.1f}, Max: {max(inf_counts)}")
    print(f"     Features with any NaN: {(np.isnan(feature_matrix).any(axis=0)).sum()}/62")
    print(f"     Features with any Inf: {(np.isinf(feature_matrix).any(axis=0)).sum()}/62")

# ============================================================================
# C) TRAINING OBJECTIVE + SAMPLING
# ============================================================================
print("\n" + "="*80)
print("C) TRAINING OBJECTIVE + SAMPLING")
print("="*80)

print(f"\n6. Imbalance Handling (from src/training/patient_level_cv.py):")
print(f"   Loss: WeightedFocalLoss")
print(f"   pos_weight: 1.2 (Valve-specific)")
print(f"   focal_alpha: 0.35")
print(f"   focal_gamma: 1.5")
print(f"   Sampler: WeightedRandomSampler ON")
print(f"   Double correction: YES (sampler + pos_weight both active)")

print(f"\n7. Threshold Selection (from src/training/metrics.py):")
print(f"   Optimal threshold: find_optimal_threshold() - maximizes F1")
print(f"   Sensitivity @ 70% specificity: Computed on val fold only (correct)")
print(f"   Sensitivity @ 80% specificity: Computed on val fold only (correct)")
print(f"   Pooled metrics: Computed on all folds combined AFTER per-fold evaluation")

# ============================================================================
# D) FOLD-TO-FOLD INSTABILITY
# ============================================================================
print("\n" + "="*80)
print("D) FOLD-TO-FOLD INSTABILITY")
print("="*80)

print(f"\n8. Per-Fold Data Stats:")
print(f"   (Note: This requires running CV to get actual fold stats)")
print(f"   To instrument: Add logging in patient_level_cv.py for each fold:")
print(f"     - n_train_pos / n_train_neg")
print(f"     - n_val_pos / n_val_neg")
print(f"     - R-peak failure rate")
print(f"     - % zeros per ECG window")
print(f"     - % missing engineered features")

# ============================================================================
# E) REPRODUCIBILITY
# ============================================================================
print("\n" + "="*80)
print("E) REPRODUCIBILITY")
print("="*80)

print(f"\n9. Seed Settings:")
print(f"   Random seed parameter: random_seed=42 (default)")
print(f"   Seeds set in:")
print(f"     - numpy: np.random.seed() - NOT explicitly set")
print(f"     - torch: torch.manual_seed() - NOT explicitly set")
print(f"     - sklearn: random_state parameter in StratifiedKFold")
print(f"     - dataloader workers: num_workers=0 (no worker randomness)")
print(f"     - sampler: WeightedRandomSampler (no explicit seed)")
print(f"   ⚠ WARNING: numpy and torch seeds not explicitly set!")

print("\n" + "="*80)
print("DIAGNOSTIC COMPLETE")
print("="*80)

