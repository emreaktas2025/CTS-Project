"""
Patient-level data splitting utilities.
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, List, Dict
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_patient_splits(
    cohort_df: pd.DataFrame,
    test_ratio: float = 0.3,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create patient-level train/val and test splits.
    
    Args:
        cohort_df: DataFrame with columns: patient_id, label, xml_path
        test_ratio: Proportion of patients to use for test set (default: 0.3)
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_val_df, test_df)
    """
    logger.info(f"Creating patient-level splits (test_ratio={test_ratio})")
    
    # Ensure we have required columns
    required_cols = ['patient_id', 'label', 'xml_path']
    if not all(col in cohort_df.columns for col in required_cols):
        raise ValueError(f"Missing required columns. Need: {required_cols}")
    
    # Get unique patients and their labels
    patient_data = cohort_df[['patient_id', 'label']].drop_duplicates()
    
    if len(patient_data) != len(cohort_df):
        logger.warning(f"Found duplicate patient_ids. Using first occurrence for each patient.")
        cohort_df = cohort_df.drop_duplicates(subset=['patient_id'], keep='first')
        patient_data = cohort_df[['patient_id', 'label']].copy()
    
    # Stratified split by patient label
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_ratio,
        random_state=random_seed
    )
    
    patient_ids = patient_data['patient_id'].values
    labels = patient_data['label'].values
    
    train_val_indices, test_indices = next(sss.split(patient_ids, labels))
    
    train_val_patient_ids = patient_ids[train_val_indices]
    test_patient_ids = patient_ids[test_indices]
    
    # Create DataFrames
    train_val_df = cohort_df[cohort_df['patient_id'].isin(train_val_patient_ids)].copy()
    test_df = cohort_df[cohort_df['patient_id'].isin(test_patient_ids)].copy()
    
    logger.info(f"Train+Val: {len(train_val_patient_ids)} patients ({len(train_val_df)} rows)")
    logger.info(f"  Label distribution: {train_val_df['label'].value_counts().to_dict()}")
    logger.info(f"Test: {len(test_patient_ids)} patients ({len(test_df)} rows)")
    logger.info(f"  Label distribution: {test_df['label'].value_counts().to_dict()}")
    
    return train_val_df, test_df


def save_test_ids(
    test_df: pd.DataFrame,
    cohort_name: str,
    output_dir: str = "deep_learning/data/splits"
):
    """
    Save test patient IDs to a text file.
    
    Args:
        test_df: Test DataFrame with patient_id column
        cohort_name: Cohort name (e.g., 'cabg', 'valve')
        output_dir: Directory to save the file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    test_patient_ids = test_df['patient_id'].unique()
    output_path = os.path.join(output_dir, f"test_ids_{cohort_name.lower()}.txt")
    
    with open(output_path, 'w') as f:
        for pid in sorted(test_patient_ids):
            f.write(f"{pid}\n")
    
    logger.info(f"Saved {len(test_patient_ids)} test patient IDs to {output_path}")


def load_test_ids(
    cohort_name: str,
    splits_dir: str = "deep_learning/data/splits"
) -> List[str]:
    """
    Load test patient IDs from a text file.
    
    Args:
        cohort_name: Cohort name (e.g., 'cabg', 'valve')
        splits_dir: Directory containing the splits
        
    Returns:
        List of patient IDs
    """
    test_ids_path = os.path.join(splits_dir, f"test_ids_{cohort_name.lower()}.txt")
    
    if not os.path.exists(test_ids_path):
        raise FileNotFoundError(f"Test IDs file not found: {test_ids_path}")
    
    with open(test_ids_path, 'r') as f:
        test_ids = [line.strip() for line in f if line.strip()]
    
    logger.info(f"Loaded {len(test_ids)} test patient IDs from {test_ids_path}")
    return test_ids


def create_cv_splits(
    train_val_df: pd.DataFrame,
    n_splits: int = 5,
    random_seed: int = 42
) -> List[Dict[str, List[str]]]:
    """
    Create patient-level cross-validation splits.
    
    Args:
        train_val_df: DataFrame with columns: patient_id, label, xml_path
        n_splits: Number of CV folds
        random_seed: Random seed for reproducibility
        
    Returns:
        List of dictionaries, each with keys 'train_patient_ids' and 'val_patient_ids'
    """
    logger.info(f"Creating {n_splits}-fold patient-level CV splits")
    
    # Get unique patients and their labels
    patient_data = train_val_df[['patient_id', 'label']].drop_duplicates()
    
    patient_ids = patient_data['patient_id'].values
    labels = patient_data['label'].values
    
    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    
    cv_splits = []
    for fold_idx, (train_indices, val_indices) in enumerate(skf.split(patient_ids, labels)):
        train_patient_ids = patient_ids[train_indices].tolist()
        val_patient_ids = patient_ids[val_indices].tolist()
        
        cv_splits.append({
            'fold': fold_idx + 1,
            'train_patient_ids': train_patient_ids,
            'val_patient_ids': val_patient_ids
        })
        
        # Log fold statistics
        train_labels = labels[train_indices]
        val_labels = labels[val_indices]
        logger.info(f"Fold {fold_idx + 1}:")
        logger.info(f"  Train: {len(train_patient_ids)} patients, labels: {np.bincount(train_labels)}")
        logger.info(f"  Val: {len(val_patient_ids)} patients, labels: {np.bincount(val_labels)}")
    
    return cv_splits


def save_cv_splits(
    cv_splits: List[Dict[str, List[str]]],
    cohort_name: str,
    output_dir: str = "deep_learning/data/splits"
):
    """
    Save CV splits to files.
    
    Args:
        cv_splits: List of CV split dictionaries
        cohort_name: Cohort name (e.g., 'cabg', 'valve')
        output_dir: Directory to save the files
    """
    cv_dir = os.path.join(output_dir, f"cv_folds_{cohort_name.lower()}")
    os.makedirs(cv_dir, exist_ok=True)
    
    for split in cv_splits:
        fold = split['fold']
        
        # Save train patient IDs
        train_path = os.path.join(cv_dir, f"fold_{fold}_train.txt")
        with open(train_path, 'w') as f:
            for pid in sorted(split['train_patient_ids']):
                f.write(f"{pid}\n")
        
        # Save val patient IDs
        val_path = os.path.join(cv_dir, f"fold_{fold}_val.txt")
        with open(val_path, 'w') as f:
            for pid in sorted(split['val_patient_ids']):
                f.write(f"{pid}\n")
    
    logger.info(f"Saved {len(cv_splits)} CV folds to {cv_dir}")


def load_cv_splits(
    cohort_name: str,
    n_splits: int = 5,
    splits_dir: str = "deep_learning/data/splits"
) -> List[Dict[str, List[str]]]:
    """
    Load CV splits from files.
    
    Args:
        cohort_name: Cohort name (e.g., 'cabg', 'valve')
        n_splits: Number of CV folds
        splits_dir: Directory containing the splits
        
    Returns:
        List of dictionaries with 'train_patient_ids' and 'val_patient_ids'
    """
    cv_dir = os.path.join(splits_dir, f"cv_folds_{cohort_name.lower()}")
    
    if not os.path.exists(cv_dir):
        raise FileNotFoundError(f"CV splits directory not found: {cv_dir}")
    
    cv_splits = []
    for fold in range(1, n_splits + 1):
        train_path = os.path.join(cv_dir, f"fold_{fold}_train.txt")
        val_path = os.path.join(cv_dir, f"fold_{fold}_val.txt")
        
        if not os.path.exists(train_path) or not os.path.exists(val_path):
            raise FileNotFoundError(f"Missing split files for fold {fold}")
        
        # Load train patient IDs
        with open(train_path, 'r') as f:
            train_patient_ids = [line.strip() for line in f if line.strip()]
        
        # Load val patient IDs
        with open(val_path, 'r') as f:
            val_patient_ids = [line.strip() for line in f if line.strip()]
        
        cv_splits.append({
            'fold': fold,
            'train_patient_ids': train_patient_ids,
            'val_patient_ids': val_patient_ids
        })
    
    logger.info(f"Loaded {len(cv_splits)} CV folds from {cv_dir}")
    return cv_splits

