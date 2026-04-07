"""
Data loading and cohort creation for POAF Smart ECG baseline.

Uses: merged_ecg_medical_data_reordered.csv

Features used:
- clinical_age_at_surgery: patient age
- clinical_sex: patient sex (1=male, 0=female)
- ecg_*: Nate/Smart ECG algorithm features

Excludes:
- DXL lead features
- Raw ECG waveforms
- Other clinical features

IMPORTANT: Subject selection is aligned with CNN pipeline (deep_learning)
to ensure identical cohorts for fair comparison.
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Tuple, List, Optional, Set


def extract_cts_num_from_path(path: str) -> Optional[int]:
    """Extract CTS number from XML path like 'CTS ECG File 123.xml'."""
    match = re.search(r'CTS ECG File (\d+)\.xml', path)
    return int(match.group(1)) if match else None


def extract_cts_num_from_file(file_val: str) -> Optional[int]:
    """Extract CTS number from File column: 'CTS ECG File 123' or 'CTS ECG File 123.xml'."""
    if pd.isna(file_val):
        return None
    s = str(file_val).strip()
    match = re.search(r'CTS ECG File (\d+)(?:\.xml)?', s, re.IGNORECASE)
    return int(match.group(1)) if match else None


def get_cnn_subject_ids(labels_path: str) -> Set[int]:
    """
    Get the CTS numbers of subjects used in CNN pipeline.
    
    Args:
        labels_path: Path to CNN labels CSV
    
    Returns:
        Set of CTS numbers
    """
    df = pd.read_csv(labels_path)
    cts_nums = set()
    for path in df['xml_path']:
        num = extract_cts_num_from_path(path)
        if num is not None:
            cts_nums.add(num)
    return cts_nums


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load Smart ECG data with Nate features and POAF outcome.
    
    Args:
        data_path: Path to merged_ecg_medical_data_reordered.csv
    
    Returns:
        DataFrame with Smart ECG features and POAF outcome
    """
    df = pd.read_csv(data_path)
    
    # Verify required columns exist
    if 'clinical_COtAFib_cleaned' not in df.columns:
        raise ValueError("'clinical_COtAFib_cleaned' column not found in data.")
    
    # Rename outcome column for consistency
    df = df.rename(columns={'clinical_COtAFib_cleaned': 'poaf'})
    
    # Add file_num as integer for matching
    df['cts_num'] = df['clinical_file_num'].astype(int)
    
    print(f"Loaded {len(df)} patients")
    print(f"POAF distribution: {df['poaf'].value_counts().to_dict()}")
    
    return df


def load_data_features_new(
    features_csv_path: str,
    labels_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load Features_new.csv and merge with CNN labels for POAF outcome and cohort.

    Features_new.csv has column 'File' (e.g. 'CTS ECG File 1000'), feature columns,
    and ends with age, sex. No POAF label; merge with data/processed/labels.csv.

    Args:
        features_csv_path: Path to Features_new.csv
        labels_path: Path to labels.csv (default: data/processed/labels.csv)

    Returns:
        DataFrame with cts_num, poaf, surgery_type, and all feature columns.
    """
    df = pd.read_csv(features_csv_path, low_memory=False)

    if 'File' not in df.columns:
        raise ValueError("'File' column not found in Features_new CSV.")

    df['cts_num'] = df['File'].map(extract_cts_num_from_file)
    df = df.dropna(subset=['cts_num'])
    df['cts_num'] = df['cts_num'].astype(int)

    smart_dir = Path(__file__).parent.parent
    if labels_path is None:
        labels_path = str(smart_dir.parent / 'data' / 'processed' / 'labels.csv')
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    labels_df = pd.read_csv(labels_path)
    labels_df['cts_num'] = labels_df['xml_path'].astype(str).map(extract_cts_num_from_path)
    labels_df = labels_df.dropna(subset=['cts_num'])
    labels_df['cts_num'] = labels_df['cts_num'].astype(int)
    labels_sub = labels_df[['cts_num', 'label', 'surgery_type']].drop_duplicates(subset=['cts_num'])
    if labels_sub['cts_num'].duplicated().any():
        labels_sub = labels_sub.groupby('cts_num').first().reset_index()

    df = df.merge(labels_sub, on='cts_num', how='inner')
    df = df.rename(columns={'label': 'poaf'})

    # Drop File column (identifier only)
    df = df.drop(columns=['File'], errors='ignore')

    # Coerce all feature columns to numeric (everything except cts_num, poaf, surgery_type)
    exclude = {'cts_num', 'poaf', 'surgery_type'}
    feature_cols = [c for c in df.columns if c not in exclude]
    df = coerce_to_numeric(df, feature_cols)

    print(f"Loaded {len(df)} patients (Features_new + labels)")
    print(f"POAF distribution: {df['poaf'].value_counts().to_dict()}")
    return df


def load_data_features_new_full(features_csv_path: str, repo_root: Optional[Path] = None) -> pd.DataFrame:
    """
    Load Features_new.csv and merge with cohort_all.csv (5k+ subjects, same as CNN --cohort all).

    Use this when running cohort='full' so the dataset matches the CNN full-dataset size.
    """
    df = pd.read_csv(features_csv_path, low_memory=False)
    if 'File' not in df.columns:
        raise ValueError("'File' column not found in Features_new CSV.")
    df['cts_num'] = df['File'].map(extract_cts_num_from_file)
    df = df.dropna(subset=['cts_num'])
    df['cts_num'] = df['cts_num'].astype(int)

    if repo_root is None:
        smart_dir = Path(__file__).parent.parent
        repo_root = smart_dir.parent
    labels_path = repo_root / 'data' / 'processed' / 'cohort_all.csv'
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Full-dataset labels not found: {labels_path}. "
            "Ensure data/processed/cohort_all.csv exists (5k+ subjects)."
        )
    labels_df = pd.read_csv(labels_path)
    labels_df['cts_num'] = labels_df['xml_path'].astype(str).map(extract_cts_num_from_path)
    labels_df = labels_df.dropna(subset=['cts_num'])
    labels_df['cts_num'] = labels_df['cts_num'].astype(int)
    labels_sub = labels_df[['cts_num', 'label']].drop_duplicates(subset=['cts_num'])
    if labels_sub['cts_num'].duplicated().any():
        labels_sub = labels_sub.groupby('cts_num').first().reset_index()

    df = df.merge(labels_sub, on='cts_num', how='inner')
    df = df.rename(columns={'label': 'poaf'})
    df = df.drop(columns=['File'], errors='ignore')
    exclude = {'cts_num', 'poaf'}
    feature_cols = [c for c in df.columns if c not in exclude]
    df = coerce_to_numeric(df, feature_cols)

    print(f"Loaded {len(df)} patients (Features_new + cohort_all, full dataset)")
    print(f"POAF distribution: {df['poaf'].value_counts().to_dict()}")
    return df


def get_feature_columns_features_new(df: pd.DataFrame) -> List[str]:
    """
    Get feature columns for Features_new DataFrame: all except id/outcome.

    Excludes: File (if present), cts_num, poaf, surgery_type.
    """
    exclude = {'File', 'cts_num', 'poaf', 'surgery_type'}
    feature_cols = [c for c in df.columns if c not in exclude]
    print(f"Feature columns (Features_new): {len(feature_cols)} total")
    return feature_cols


def coerce_to_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Convert columns to numeric, setting non-numeric values to NaN.
    
    Args:
        df: DataFrame
        columns: List of column names to convert
    
    Returns:
        DataFrame with numeric columns
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Get only the allowed feature columns:
    - clinical_age_at_surgery (age)
    - clinical_sex (sex)
    - ecg_* columns (Nate/Smart ECG features)
    
    Excludes all other features.
    """
    feature_cols = []
    
    # Demographics
    if 'clinical_age_at_surgery' in df.columns:
        feature_cols.append('clinical_age_at_surgery')
    
    if 'clinical_sex' in df.columns:
        feature_cols.append('clinical_sex')
    
    # Smart ECG / Nate features only
    ecg_cols = [c for c in df.columns if c.startswith('ecg_')]
    feature_cols.extend(sorted(ecg_cols))
    
    print(f"Feature columns: {len(feature_cols)} total")
    print(f"  - Demographics: 2 (age, sex)")
    print(f"  - Smart ECG features: {len(ecg_cols)}")
    
    return feature_cols


def get_cohort_data(
    df: pd.DataFrame,
    cohort: str,
    cnn_labels_dir: Optional[str] = None,
    use_features_new: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Filter data for specific cohort, aligned with CNN dual_window pipeline.

    Cohort definitions (matching CNN dual_window pipeline):
    - CABG: surgery_type in ['CABG', 'Both'] -> 1254 patients
    - Valve: surgery_type in ['Valve', 'Both'] -> 1238 patients
    - full: all patients in labels.csv (all surgery types combined, no cohort split)

    Args:
        df: Full DataFrame (from load_data or load_data_features_new)
        cohort: 'cabg', 'valve', or 'full'
        cnn_labels_dir: Path to CNN labels directory (default: data/processed)
        use_features_new: If True, use get_feature_columns_features_new and coerce all feature cols to numeric.

    Returns:
        Tuple of (X features DataFrame, y outcome Series)
    """
    cohort = cohort.lower()
    smart_dir = Path(__file__).resolve().parent  # smart_ecg/src

    # Default to centralized data directory
    if cnn_labels_dir is None:
        cnn_labels_dir = smart_dir.parent.parent / 'data' / 'processed'
    else:
        cnn_labels_dir = Path(cnn_labels_dir)

    # Full cohort uses cohort_all.csv (5k+ subjects)
    if cohort == 'full':
        labels_path = cnn_labels_dir / 'cohort_all.csv'
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Full-dataset labels not found: {labels_path}. "
                "Ensure data/processed/cohort_all.csv exists (5k+ subjects)."
            )
        labels_df = pd.read_csv(labels_path)
        cohort_name = 'Full'
        cohort_labels = labels_df
    else:
        # Use main labels.csv and filter by surgery_type (include Both)
        labels_path = cnn_labels_dir / 'labels.csv'
        if not labels_path.exists():
            raise FileNotFoundError(f"CNN labels file not found: {labels_path}")
        labels_df = pd.read_csv(labels_path)

    # Filter by surgery type (include Both in each cohort - matching dual_window pipeline)
    if cohort == 'cabg':
        surgery_mask = labels_df['surgery_type'].isin(['CABG', 'Both'])
        cohort_name = 'CABG'
        cohort_labels = labels_df[surgery_mask]
    elif cohort == 'valve':
        surgery_mask = labels_df['surgery_type'].isin(['Valve', 'Both'])
        cohort_name = 'Valve'
        cohort_labels = labels_df[surgery_mask]
    elif cohort != 'full':
        raise ValueError(f"Unknown cohort: {cohort}. Use 'cabg', 'valve', or 'full'")
    # cohort == 'full': cohort_name and cohort_labels already set above

    # Get CTS numbers for this cohort
    cnn_subjects = set()
    for path in cohort_labels['xml_path']:
        num = extract_cts_num_from_path(path)
        if num is not None:
            cnn_subjects.add(num)

    if cohort == 'full':
        print(f"\nFull dataset: {len(cnn_subjects)} subjects (all surgery types)")
    else:
        n_primary = (cohort_labels['surgery_type'] == ('CABG' if cohort == 'cabg' else 'Valve')).sum()
        n_both = (cohort_labels['surgery_type'] == 'Both').sum()
        print(f"\nCNN {cohort_name} cohort: {len(cnn_subjects)} subjects")
        print(f"  - {cohort_name}-only: {n_primary}, Both: {n_both}")

    # Filter data to match CNN subjects exactly
    mask = df['cts_num'].isin(cnn_subjects)
    df_cohort = df[mask].copy()

    # Verify alignment
    data_subjects = set(df_cohort['cts_num'])
    matched = len(cnn_subjects & data_subjects)
    missing = len(cnn_subjects - data_subjects)

    print(f"{cohort_name} cohort: {len(df_cohort)} patients (matched {matched}/{len(cnn_subjects)} CNN subjects)")
    if missing > 0:
        print(f"  WARNING: {missing} CNN subjects not in data")
    print(f"  POAF rate: {df_cohort['poaf'].mean():.1%} ({df_cohort['poaf'].sum()}/{len(df_cohort)})")

    # Get feature columns
    if use_features_new:
        feature_cols = get_feature_columns_features_new(df_cohort)
        X = df_cohort[feature_cols].copy()
        X = coerce_to_numeric(X, feature_cols)
    else:
        feature_cols = get_feature_columns(df_cohort)
        X = df_cohort[feature_cols].copy()
        ecg_cols = [c for c in feature_cols if c.startswith('ecg_')]
        X = coerce_to_numeric(X, ecg_cols)

    y = df_cohort['poaf'].copy()

    return X, y


def validate_no_data_leakage(df: pd.DataFrame) -> bool:
    """
    Verify that each row represents a unique patient.
    """
    n_unique = df['cts_num'].nunique()
    n_rows = len(df)
    
    if n_unique != n_rows:
        print(f"WARNING: {n_rows} rows but only {n_unique} unique patients!")
        return False
    
    print(f"✓ Data validation passed: {n_rows} unique patients")
    return True

