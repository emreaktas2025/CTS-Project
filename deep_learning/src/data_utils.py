"""
Data utilities for loading and filtering cohort data.
"""

import pandas as pd
import os
import re
import hashlib
from typing import Optional
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_cohort_data(
    labels_csv_path: str,
    cohort_name: str,
    validate_xml: bool = True,
    clinical_data_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Load cohort data from labels CSV with patient IDs and clinical features.
    
    Args:
        labels_csv_path: Path to labels CSV file
        cohort_name: One of 'cabg', 'valve', or 'global'
        validate_xml: Whether to validate XML file existence
        clinical_data_path: Path to ECG-Medical-Data.xlsx (optional, will try to find automatically)
        
    Returns:
        DataFrame with columns: patient_id, label, xml_path, gender, age_at_surgery
    """
    # Load labels CSV
    df = pd.read_csv(labels_csv_path)
    
    logger.info(f"Loaded {len(df)} rows from {labels_csv_path}")
    
    # Load clinical features if available
    if clinical_data_path is None:
        # Try to find ECG-Medical-Data.xlsx relative to labels CSV
        labels_dir = os.path.dirname(os.path.abspath(labels_csv_path))
        workspace_root = os.path.abspath(os.path.join(labels_dir, '../..'))
        clinical_data_path = os.path.join(workspace_root, 'data', 'ECG-Medical-Data.xlsx')
    
    if os.path.exists(clinical_data_path):
        logger.info(f"Loading clinical features from {clinical_data_path}")
        try:
            clinical_df = pd.read_excel(clinical_data_path)
            
            # Extract relevant columns
            # Match by deidentified_filename or MRN
            merge_key = None
            if 'deidentified_filename' in df.columns and 'deidentified_filename' in clinical_df.columns:
                merge_key = 'deidentified_filename'
            elif 'patient_id' in df.columns and 'Concatenated_MRN' in clinical_df.columns:
                # Try to match patient_id with MRN
                merge_key = None  # Will handle separately
            elif 'xml_path' in df.columns:
                # Extract filename from xml_path
                df['filename'] = df['xml_path'].apply(lambda x: os.path.basename(str(x)) if pd.notna(x) else None)
                if 'deidentified_filename' in clinical_df.columns:
                    merge_key = 'filename'
            
            # Calculate age at surgery
            def calculate_age(dob, proc_date):
                try:
                    if pd.isna(dob) or pd.isna(proc_date):
                        return None
                    # Try different date formats
                    for fmt in ['%Y-%m-%d', '%m/%d/%Y', '%Y/%m/%d', '%d/%m/%Y']:
                        try:
                            dob_dt = pd.to_datetime(dob, format=fmt)
                            proc_dt = pd.to_datetime(proc_date, format=fmt)
                            age = (proc_dt - dob_dt).days / 365.25
                            return max(0, min(120, age))  # Clamp to reasonable range
                        except:
                            continue
                    # Fallback to pandas parsing
                    dob_dt = pd.to_datetime(dob, errors='coerce')
                    proc_dt = pd.to_datetime(proc_date, errors='coerce')
                    if pd.notna(dob_dt) and pd.notna(proc_dt):
                        age = (proc_dt - dob_dt).days / 365.25
                        return max(0, min(120, age))
                except:
                    pass
                return None
            
            # Get DOB and Procedure Date columns
            dob_col = 'DOB [65]' if 'DOB [65]' in clinical_df.columns else 'Birth Date'
            proc_col = 'Procedure Date' if 'Procedure Date' in clinical_df.columns else None
            gender_col = 'Gender [75]' if 'Gender [75]' in clinical_df.columns else None
            
            if dob_col in clinical_df.columns and proc_col in clinical_df.columns:
                clinical_df['age_at_surgery'] = clinical_df.apply(
                    lambda row: calculate_age(row[dob_col], row[proc_col]), axis=1
                )
            else:
                logger.warning(f"Could not find DOB or Procedure Date columns in clinical data")
                clinical_df['age_at_surgery'] = None
            
            # Encode gender: Female=1, Male=0
            if gender_col and gender_col in clinical_df.columns:
                def encode_gender(gender):
                    if pd.isna(gender):
                        return None
                    gender_str = str(gender).strip().lower()
                    if 'female' in gender_str or gender_str == 'f':
                        return 1
                    elif 'male' in gender_str or gender_str == 'm':
                        return 0
                    return None
                clinical_df['gender'] = clinical_df[gender_col].apply(encode_gender)
            else:
                logger.warning(f"Could not find Gender column in clinical data")
                clinical_df['gender'] = None
            
            # Merge clinical features
            # Extract file number from xml_path for matching
            # Labels use "CTS ECG File 1.xml", Excel uses "CTS 1.xml"
            def extract_file_number(path):
                if pd.isna(path):
                    return None
                filename = os.path.basename(str(path))
                match = re.search(r'(\d+)\.xml$', filename)
                return int(match.group(1)) if match else None
            
            df['file_number'] = df['xml_path'].apply(extract_file_number)
            
            if 'deidentified_filename' in clinical_df.columns:
                # Extract file number from Excel
                clinical_df['file_number'] = clinical_df['deidentified_filename'].apply(extract_file_number)
                
                # Match by file number (works for both "CTS ECG File X.xml" and "CTS X.xml")
                df = df.merge(
                    clinical_df[['file_number', 'gender', 'age_at_surgery']],
                    on='file_number',
                    how='left'
                )
                df = df.drop(columns=['file_number'], errors='ignore')
                logger.info(f"Matched {df['gender'].notna().sum()}/{len(df)} rows to Excel for clinical features")
            elif merge_key:
                df = df.merge(
                    clinical_df[[merge_key, 'gender', 'age_at_surgery']],
                    on=merge_key,
                    how='left'
                )
                df = df.drop(columns=['filename'], errors='ignore')
            else:
                logger.warning("Could not merge clinical features - no matching key found")
                df['gender'] = None
                df['age_at_surgery'] = None
                df = df.drop(columns=['filename'], errors='ignore')
            
            # Log merge statistics
            gender_count = df['gender'].notna().sum()
            age_count = df['age_at_surgery'].notna().sum()
            logger.info(f"Merged clinical features: gender={gender_count}/{len(df)}, age={age_count}/{len(df)}")
            
        except Exception as e:
            logger.warning(f"Error loading clinical features: {e}")
            df['gender'] = None
            df['age_at_surgery'] = None
    else:
        logger.info(f"Clinical data file not found at {clinical_data_path}, skipping clinical features")
        df['gender'] = None
        df['age_at_surgery'] = None
    
    # Fix XML paths if they're using old path structure
    if 'xml_path' in df.columns:
        def fix_xml_path(path):
            if pd.isna(path):
                return path
            path_str = str(path)
            
            # Get workspace root (parent of deep_learning)
            # __file__ is deep_learning/src/data_utils.py
            # dirname(__file__) = deep_learning/src
            # join(..., '../..') = deep_learning/src/../.. = workspace root (parent of deep_learning)
            workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
            
            # If path contains old workspace structure (/Users/emreaktas/POAF-new/), replace it
            if '/Users/emreaktas/POAF-new/' in path_str:
                # Replace old workspace with current workspace root
                path_str = path_str.replace('/Users/emreaktas/POAF-new/', workspace_root + '/')
                # Resolve any .. in the path
                path_str = os.path.normpath(path_str)
            
            # If path still doesn't exist, try to find the file by filename
            if not os.path.exists(path_str):
                filename = os.path.basename(path_str)
                # Try to find in the correct location relative to workspace root
                if 'CTS_Matched_ECG_Files_deidentified' in path_str or filename.endswith('.xml'):
                    correct_path = os.path.join(workspace_root, 'data', 'CTS_Matched_ECG_Files_deidentified', filename)
                    if os.path.exists(correct_path):
                        return os.path.abspath(correct_path)
            
            # Return normalized absolute path if it exists, otherwise return as-is for error handling later
            if os.path.exists(path_str):
                return os.path.abspath(path_str)
            
            return path_str
        
        df['xml_path'] = df['xml_path'].apply(fix_xml_path)
    
    # Add patient_id column if it doesn't exist
    if 'patient_id' not in df.columns:
        # Use deidentified_filename from Excel as patient_id
        workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        excel_path = os.path.join(workspace_root, 'data', 'ECG-Medical-Data.xlsx')
        
        if os.path.exists(excel_path):
            try:
                excel_df = pd.read_excel(excel_path)
                # Extract file number from xml_path to match with Excel
                def extract_file_num(xml_path):
                    if pd.isna(xml_path):
                        return None
                    match = re.search(r'(\d+)', os.path.basename(str(xml_path)))
                    return int(match.group(1)) if match else None
                
                df['file_num'] = df['xml_path'].apply(extract_file_num)
                excel_df['file_num'] = excel_df['deidentified_filename'].apply(extract_file_num)
                
                # Merge to get deidentified_filename as patient_id
                df = df.merge(
                    excel_df[['file_num', 'deidentified_filename']],
                    on='file_num',
                    how='left'
                )
                df['patient_id'] = df['deidentified_filename'].fillna('unknown')
                df = df.drop(columns=['file_num'], errors='ignore')
                
                matched = df['patient_id'] != 'unknown'
                logger.info(f"Matched {matched.sum()}/{len(df)} rows to Excel for patient_id (deidentified_filename)")
            except Exception as e:
                logger.warning(f"Could not load patient_id from Excel: {e}")
                # Fallback: use filename from xml_path
                df['patient_id'] = df['xml_path'].apply(
                    lambda x: os.path.basename(str(x)) if pd.notna(x) else None
                )
        else:
            # Fallback: use filename from xml_path
            df['patient_id'] = df['xml_path'].apply(
                lambda x: os.path.basename(str(x)) if pd.notna(x) else None
            )
        
        # If creation failed, use sequential IDs
        failed = df['patient_id'].isna()
        if failed.sum() > 0:
            logger.warning(f"Could not create patient_id for {failed.sum()} rows, using sequential IDs")
            df.loc[failed, 'patient_id'] = [f"patient_{i}" for i in range(failed.sum())]
    
    # Filter by cohort
    if cohort_name.lower() == 'cabg':
        # CABG cohort: includes 'CABG' or 'Both'
        mask = df['surgery_type'].isin(['CABG', 'Both'])
        df_cohort = df[mask].copy()
        logger.info(f"CABG cohort: {len(df_cohort)} patients (includes 'Both' surgery type)")
        
    elif cohort_name.lower() == 'valve':
        # Valve cohort: 'Valve' + 'Both' (consistent with CABG which includes 'Both')
        mask = df['surgery_type'].isin(['Valve', 'Both'])
        df_cohort = df[mask].copy()
        logger.info(f"Valve cohort: {len(df_cohort)} patients (includes 'Both' surgery type)")
        
    elif cohort_name.lower() == 'global':
        # Global cohort: all patients
        df_cohort = df.copy()
        logger.info(f"Global cohort: {len(df_cohort)} patients (all surgery types)")
        
    else:
        raise ValueError(f"Unknown cohort_name: {cohort_name}. Must be 'cabg', 'valve', or 'global'")
    
    # Select required columns (include clinical features if available)
    required_cols = ['patient_id', 'label', 'xml_path']
    optional_cols = ['gender', 'age_at_surgery']
    
    if not all(col in df_cohort.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df_cohort.columns]
        raise ValueError(f"Missing required columns: {missing}")
    
    # Include optional clinical columns if they exist
    cols_to_keep = required_cols + [col for col in optional_cols if col in df_cohort.columns]
    df_cohort = df_cohort[cols_to_keep].copy()
    
    # Validate XML file existence
    if validate_xml:
        existing = df_cohort['xml_path'].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
        missing_count = (~existing).sum()
        if missing_count > 0:
            logger.warning(f"Removing {missing_count} rows with missing XML files")
            df_cohort = df_cohort[existing].copy()
    
    # Note: We assume each row is a unique patient/ECG
    # If there are actual duplicates (same patient_id with different data), we keep the first
    initial_count = len(df_cohort)
    df_cohort = df_cohort.drop_duplicates(subset=['patient_id'], keep='first')
    if len(df_cohort) < initial_count:
        logger.info(f"Removed {initial_count - len(df_cohort)} duplicate patient_ids (keeping first occurrence)")
    
    # Ensure label is binary (0/1)
    df_cohort['label'] = df_cohort['label'].astype(int)
    invalid_labels = ~df_cohort['label'].isin([0, 1])
    if invalid_labels.sum() > 0:
        logger.warning(f"Removing {invalid_labels.sum()} rows with invalid labels (not 0 or 1)")
        df_cohort = df_cohort[~invalid_labels].copy()
    
    # Log final statistics
    logger.info(f"Final cohort size: {len(df_cohort)} patients")
    logger.info(f"Label distribution: {df_cohort['label'].value_counts().to_dict()}")
    
    return df_cohort.reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    stratify_by: str = 'label'
) -> tuple:
    """
    Split data into train_val and test sets at patient level.
    
    Args:
        df: DataFrame with columns: patient_id, label, xml_path
        test_ratio: Proportion of data for test set (default: 0.2)
        random_seed: Random seed for reproducibility
        stratify_by: Column to stratify by (default: 'label')
        
    Returns:
        (train_val_df, test_df) - Two DataFrames with same columns as input
    """
    from sklearn.model_selection import train_test_split
    
    # Get unique patients with their labels
    patient_df = df.groupby('patient_id')[stratify_by].first().reset_index()
    
    # Stratified split at patient level
    train_patients, test_patients = train_test_split(
        patient_df['patient_id'].values,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=patient_df[stratify_by] if stratify_by in patient_df.columns else None
    )
    
    # Create train_val and test DataFrames
    train_val_df = df[df['patient_id'].isin(train_patients)].copy()
    test_df = df[df['patient_id'].isin(test_patients)].copy()
    
    logger.info(f"Train/Val split: {len(train_val_df)} samples ({len(train_patients)} patients)")
    logger.info(f"  Label distribution: {train_val_df['label'].value_counts().to_dict()}")
    logger.info(f"Test split: {len(test_df)} samples ({len(test_patients)} patients)")
    logger.info(f"  Label distribution: {test_df['label'].value_counts().to_dict()}")
    
    return train_val_df.reset_index(drop=True), test_df.reset_index(drop=True)

