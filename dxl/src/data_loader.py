"""
Data loading and cohort creation for POAF DXL baseline.

Supports two data sources:
- cts_master: single CTS_Master_v7.csv (one row per patient, POAF + features).
- urmc_tripled: URMC_CTS_TripledSamples measurements CSV + labels.csv (join on cts_num).

Features used (same for both):
- age_at_surgery, clinical__Gender_cleaned (demographics)
- lead__*: Philips DXL-derived ECG features only (no global__*)

Subject selection is aligned with CNN pipeline (deep_learning) for fair comparison.
"""

import logging
import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Tuple, List, Optional, Set, Union

logger = logging.getLogger(__name__)


def extract_cts_num_from_path(path: str) -> Optional[int]:
    """Extract CTS number from XML path like 'CTS ECG File 123.xml' (labels)."""
    match = re.search(r'CTS ECG File (\d+)\.xml', path)
    return int(match.group(1)) if match else None


def extract_cts_num_from_filename(filename: str) -> Optional[int]:
    """Extract CTS number from URMC filename like 'CTS_ECG_File_123.xml'."""
    match = re.search(r'CTS_ECG_File_(\d+)\.xml', filename)
    return int(match.group(1)) if match else None


def get_cnn_subject_ids(labels_path: str) -> Set[int]:
    """
    Get the CTS numbers of subjects used in CNN pipeline.
    
    Args:
        labels_path: Path to CNN labels CSV (e.g., labels_cabg_only.csv)
    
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


def _parse_cts_num_from_key(df: pd.DataFrame) -> pd.Series:
    """
    Derive cts_num from CTS_Key (supports 'cts_N' and 'CTS_N') or CTS_Number column.
    Use CTS_Number when present for reliable matching to cohort_all / CNN IDs.
    """
    if 'CTS_Number' in df.columns:
        s = pd.to_numeric(df['CTS_Number'], errors='coerce')
        if s.notna().any():
            return s
    # CTS_Key: support both cts_N and CTS_N (case-insensitive)
    extracted = df['CTS_Key'].astype(str).str.extract(r'cts_(\d+)', re.IGNORECASE)
    if extracted.iloc[:, 0].notna().any():
        return extracted.iloc[:, 0].astype(float)
    raise ValueError("Could not derive cts_num from CTS_Key (expect 'cts_N' or 'CTS_N') or CTS_Number.")


def _load_cts_master(data_path: str) -> pd.DataFrame:
    """
    Load CTS Master data with DXL features and POAF outcome.
    Supports CTS_Key (cts_N or CTS_N) and optional CTS_Number; accepts 'target' as alias for 'poaf'.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"CTS Master file not found: {data_path}")
    df = pd.read_csv(path, low_memory=False)

    if 'CTS_Key' not in df.columns:
        raise ValueError("'CTS_Key' column not found in CTS Master.")
    df['cts_num'] = _parse_cts_num_from_key(df)
    df = df.dropna(subset=['cts_num']).copy()
    df['cts_num'] = df['cts_num'].astype(int)

    if 'poaf' not in df.columns and 'target' in df.columns:
        df['poaf'] = df['target'].astype(int)
    if 'poaf' not in df.columns:
        raise ValueError("'poaf' or 'target' column not found in data.")
    if 'surgery_group' not in df.columns:
        df['surgery_group'] = ''

    logger.info("Loaded %d patients from CTS_Master", len(df))
    logger.info("POAF distribution: %s", df['poaf'].value_counts().to_dict())
    return df


def _load_urmc_tripled(
    data_dir: str,
    labels_path: Optional[str] = None,
    include_global: bool = False,
) -> pd.DataFrame:
    """
    Load URMC TripledSamples: join measurements (and optionally global) with labels.
    Returns a DataFrame with same column contract as CTS_Master: cts_num, poaf,
    age_at_surgery, clinical__Gender_cleaned, lead__* (and optional global__*).
    """
    data_dir = Path(data_dir)
    meas_path = data_dir / "URMC_CTS_TripledSamples_measurements.csv"
    if not meas_path.exists():
        raise FileNotFoundError(f"URMC measurements file not found: {meas_path}")

    df_meas = pd.read_csv(meas_path, low_memory=False)
    if 'filename' not in df_meas.columns:
        raise ValueError("URMC measurements CSV must have a 'filename' column.")

    df_meas['cts_num'] = df_meas['filename'].astype(str).map(
        lambda x: extract_cts_num_from_filename(x)
    )
    df_meas = df_meas.dropna(subset=['cts_num'])
    df_meas['cts_num'] = df_meas['cts_num'].astype(int)

    if include_global:
        glob_path = data_dir / "URMC_CTS_TripledSamples_globalmeasurements.csv"
        if not glob_path.exists():
            raise FileNotFoundError(f"URMC global measurements file not found: {glob_path}")
        df_glob = pd.read_csv(glob_path, low_memory=False)
        df_glob['cts_num'] = df_glob['filename'].astype(str).map(
            lambda x: extract_cts_num_from_filename(x)
        )
        glob_feature_cols = [c for c in df_glob.columns if c not in ('filename', 'cts_num')]
        df_glob_renamed = df_glob[['cts_num'] + glob_feature_cols].rename(
            columns={c: f"global__{c}" for c in glob_feature_cols}
        )
        df_meas = df_meas.merge(df_glob_renamed, on='cts_num', how='inner')

    if not labels_path or labels_path is None:
        dxl_dir = Path(__file__).parent.parent
        labels_path = dxl_dir.parent / 'data' / 'processed' / 'labels.csv'
    else:
        labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    labels_df = pd.read_csv(labels_path)
    labels_df['cts_num'] = labels_df['xml_path'].astype(str).map(extract_cts_num_from_path)
    labels_df = labels_df.dropna(subset=['cts_num'])
    labels_df['cts_num'] = labels_df['cts_num'].astype(int)

    required = ['label', 'surgery_type', 'age_at_surgery', 'gender']
    for col in required:
        if col not in labels_df.columns:
            raise ValueError(f"Labels CSV must have column '{col}'.")

    labels_sub = labels_df[['cts_num', 'label', 'age_at_surgery', 'gender']].drop_duplicates(subset=['cts_num'])
    if labels_sub['cts_num'].duplicated().any():
        labels_sub = labels_sub.groupby('cts_num').first().reset_index()

    df = df_meas.merge(labels_sub, on='cts_num', how='inner')
    df = df.rename(columns={'label': 'poaf'})
    df['clinical__Gender_cleaned'] = df['gender'].astype(float)
    df = df.drop(columns=['filename', 'gender'], errors='ignore')

    feature_cols = [c for c in df.columns if c not in ('cts_num', 'poaf', 'age_at_surgery', 'clinical__Gender_cleaned')]
    for c in feature_cols:
        if not c.startswith('lead__') and not c.startswith('global__'):
            df = df.rename(columns={c: f"lead__{c}"})

    lead_cols = [c for c in df.columns if c.startswith('lead__')]
    df = coerce_to_numeric(df, lead_cols)
    if include_global:
        global_cols = [c for c in df.columns if c.startswith('global__')]
        df = coerce_to_numeric(df, global_cols)

    logger.info("Loaded %d patients (URMC TripledSamples + labels)", len(df))
    logger.info("POAF distribution: %s", df['poaf'].value_counts().to_dict())
    return df


def load_data(
    data_source: str = "cts_master",
    data_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    labels_path: Optional[str] = None,
    include_global: bool = False,
) -> pd.DataFrame:
    """
    Load DXL data from the specified source.
    
    Args:
        data_source: "cts_master" or "urmc_tripled"
        data_path: For cts_master, path to CTS_Master_v7.csv
        data_dir: For urmc_tripled, directory containing URMC CSVs
        labels_path: For urmc_tripled, path to labels.csv (optional; default data/processed/labels.csv)
        include_global: For urmc_tripled, if True join global measurements (smaller cohort)
    
    Returns:
        DataFrame with cts_num, poaf, and feature columns compatible with get_cohort_data/get_feature_columns
    """
    if data_source == "cts_master":
        if not data_path:
            raise ValueError("data_path is required for data_source='cts_master'")
        return _load_cts_master(data_path)
    if data_source == "urmc_tripled":
        if not data_dir:
            raise ValueError("data_dir is required for data_source='urmc_tripled'")
        return _load_urmc_tripled(
            data_dir=data_dir,
            labels_path=labels_path,
            include_global=include_global,
        )
    raise ValueError(f"Unknown data_source: {data_source}. Use 'cts_master' or 'urmc_tripled'.")


def coerce_to_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Convert columns to numeric, setting non-numeric values (e.g., 'Failed') to NaN.
    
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
    - age_at_surgery
    - clinical__Gender_cleaned (sex)
    - lead__* columns (DXL ECG features)
    
    Excludes all other features (global__, clinical__, etc.)
    """
    feature_cols = []
    
    # Demographics
    if 'age_at_surgery' in df.columns:
        feature_cols.append('age_at_surgery')
    
    if 'clinical__Gender_cleaned' in df.columns:
        feature_cols.append('clinical__Gender_cleaned')
    elif 'clinical__Gender [75]' in df.columns:
        feature_cols.append('clinical__Gender [75]')
    
    # Lead-specific DXL features only
    lead_cols = [c for c in df.columns if c.startswith('lead__')]
    feature_cols.extend(sorted(lead_cols))
    logger.info("Feature columns: %d total (demographics: 2, lead DXL: %d)", len(feature_cols), len(lead_cols))
    return feature_cols


def get_cohort_data(
    df: pd.DataFrame,
    cohort: str,
    cnn_labels_dir: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Filter data for specific cohort, aligned with CNN dual_window pipeline.
    
    Cohort definitions (matching CNN dual_window pipeline):
    - CABG: surgery_type in ['CABG', 'Both'] -> 1254 patients
    - Valve: surgery_type in ['Valve', 'Both'] -> 1238 patients
    - full: all patients in labels.csv (all surgery types combined, no cohort split)
    
    Args:
        df: Full DataFrame
        cohort: 'cabg', 'valve', or 'full'
        cnn_labels_dir: Path to CNN labels directory (default: data/processed)
    
    Returns:
        Tuple of (X features DataFrame, y outcome Series)
    """
    cohort = cohort.lower()
    
    # Default to centralized data directory
    if cnn_labels_dir is None:
        dxl_dir = Path(__file__).parent.parent
        cnn_labels_dir = dxl_dir.parent / 'data' / 'processed'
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
        logger.info("Full dataset: %d subjects (all surgery types)", len(cnn_subjects))
    else:
        n_primary = (cohort_labels['surgery_type'] == ('CABG' if cohort == 'cabg' else 'Valve')).sum()
        n_both = (cohort_labels['surgery_type'] == 'Both').sum()
        logger.info("CNN %s cohort: %d subjects (%s-only: %d, Both: %d)",
                    cohort_name, len(cnn_subjects), cohort_name, n_primary, n_both)

    # Filter DXL data to match CNN subjects exactly
    mask = df['cts_num'].isin(cnn_subjects)
    df_cohort = df[mask].copy()
    dxl_subjects = set(df_cohort['cts_num'])
    matched = len(cnn_subjects & dxl_subjects)
    missing_from_dxl = len(cnn_subjects - dxl_subjects)
    logger.info("%s cohort: %d patients (matched %d/%d CNN subjects), POAF rate %.1f%%",
                cohort_name, len(df_cohort), matched, len(cnn_subjects), df_cohort['poaf'].mean() * 100)
    if missing_from_dxl > 0:
        logger.warning("%d CNN subjects not in DXL data", missing_from_dxl)
    
    # Get feature columns
    feature_cols = get_feature_columns(df_cohort)
    
    X = df_cohort[feature_cols].copy()
    
    # Convert lead columns to numeric (handles 'Failed' and other non-numeric values)
    lead_cols = [c for c in feature_cols if c.startswith('lead__')]
    X = coerce_to_numeric(X, lead_cols)
    
    y = df_cohort['poaf'].copy()
    
    return X, y


def validate_no_data_leakage(df: pd.DataFrame) -> bool:
    """
    Verify that each row represents a unique patient.
    Uses cts_num (or CTS_Key if present) for uniqueness.
    """
    id_col = 'CTS_Key' if 'CTS_Key' in df.columns else 'cts_num'
    n_unique = df[id_col].nunique()
    n_rows = len(df)

    if n_unique != n_rows:
        logger.warning("%d rows but only %d unique patients (%s)", n_rows, n_unique, id_col)
        return False
    logger.info("Data validation passed: %d unique patients", n_rows)
    return True
