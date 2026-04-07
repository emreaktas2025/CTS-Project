"""
Helper script to prepare labels CSV from Excel file.

This script reads the ECG-Medical-Data.xlsx file and creates a labels.csv
file with XML paths and POAF labels.
"""

import pandas as pd
import os
import argparse
from pathlib import Path


def prepare_labels(
    excel_path: str,
    xml_dir: str,
    output_path: str = "data/labels.csv",
    label_column: str = "COtAFib [6945]",
    filter_surgery: bool = True
):
    """
    Prepare labels CSV from Excel file.
    
    Args:
        excel_path: Path to Excel file with labels
        xml_dir: Directory containing XML files
        output_path: Path to save labels CSV
        label_column: Column name containing POAF labels
        filter_surgery: If True, only include CABG or Valve surgery patients
    """
    import re
    
    # Read Excel file
    print(f"Reading Excel file: {excel_path}")
    df = pd.read_excel(excel_path)
    
    print(f"Total rows in Excel: {len(df)}")
    
    # Check if label column exists
    if label_column not in df.columns:
        print(f"Error: Column '{label_column}' not found.")
        print("Available columns with 'AF', 'FIB', or 'ARRHY':")
        af_cols = [c for c in df.columns if any(x in c.upper() for x in ['AF', 'FIB', 'ARRHY'])]
        print(af_cols)
        raise ValueError(f"Label column '{label_column}' not found.")
    
    # Get XML filename column
    xml_col = 'deidentified_filename'
    if xml_col not in df.columns:
        print("Error: 'deidentified_filename' column not found.")
        print("Available columns:")
        print(df.columns.tolist())
        raise ValueError("Could not find 'deidentified_filename' column.")
    
    # Check for surgery columns
    opcab_col = 'OpCAB [2120]'
    opvalve_col = 'OpValve [2129]'
    
    if filter_surgery:
        if opcab_col not in df.columns or opvalve_col not in df.columns:
            print("Error: Surgery columns not found.")
            print(f"Looking for: {opcab_col} and {opvalve_col}")
            raise ValueError("Surgery columns not found.")
    
    print(f"Using label column: {label_column}")
    print(f"Using XML filename column: {xml_col}")
    
    # Map surgery types to binary
    def map_opcab(val):
        """Map OpCAB: Yes (any variant) = 1, No/blank = 0"""
        if pd.isna(val):
            return 0
        val_str = str(val).upper().strip()
        if val_str.startswith('YES'):
            return 1
        return 0
    
    def map_opvalve(val):
        """Map OpValve: Y = 1, N/blank = 0"""
        if pd.isna(val):
            return 0
        val_str = str(val).upper().strip()
        if val_str == 'Y':
            return 1
        return 0
    
    # Map labels to binary (0/1)
    # Yes = 1, blanks or No = 0
    def map_label(val):
        if pd.isna(val):
            return 0  # Blank = 0
        val_str = str(val).upper().strip()
        if val_str in ['Y', 'YES', '1', 'TRUE', 'T']:
            return 1
        else:
            return 0  # No or anything else = 0
    
    labels = df[label_column].apply(map_label)
    
    # Filter by surgery type if requested
    if filter_surgery:
        opcab_binary = df[opcab_col].apply(map_opcab)
        opvalve_binary = df[opvalve_col].apply(map_opvalve)
        
        # Include patients with CABG OR Valve surgery
        surgery_filter = (opcab_binary == 1) | (opvalve_binary == 1)
        
        print(f"\nSurgery filtering:")
        print(f"  OpCAB=1: {opcab_binary.sum()}")
        print(f"  OpValve=1: {opvalve_binary.sum()}")
        print(f"  CABG OR Valve: {surgery_filter.sum()}")
        
        # Apply filter
        df = df[surgery_filter].copy()
        labels = labels[surgery_filter]
        opcab_binary = opcab_binary[surgery_filter]
        opvalve_binary = opvalve_binary[surgery_filter]
        
        print(f"  Filtered dataset: {len(df)} samples")
        
        # Create surgery type column
        def get_surgery_type(cabg, valve):
            if cabg == 1 and valve == 1:
                return "Both"
            elif cabg == 1:
                return "CABG"
            elif valve == 1:
                return "Valve"
            else:
                return "None"
        
        surgery_types = [get_surgery_type(c, v) for c, v in zip(opcab_binary, opvalve_binary)]
    else:
        surgery_types = ["All"] * len(df)
        opcab_binary = None
        opvalve_binary = None
    
    # Filter out patients with prior arrhythmias
    arrhythmia_cols = {
        'Arrhythmia [945]': 'Arrhythmia [945]',
        'ArrhythAFib [971]': 'ArrhythAFib [971]',
        'ArrhythAtrFib [961]': 'ArrhythAtrFib [961]',
        'ArrhythAFlutter [960]': 'ArrhythAFlutter [960]'
    }
    
    def has_prior_arrhythmia(row):
        """Check if patient has prior arrhythmia in any of the columns"""
        for col_name, col_key in arrhythmia_cols.items():
            if col_key not in df.columns:
                continue
            val = row[col_key]
            # If value is not blank/NaN and not "No"/"N"/"0", then has prior arrhythmia
            if pd.notna(val):
                val_str = str(val).upper().strip()
                # Values that mean NO prior arrhythmia
                if val_str not in ['N', 'NO', '0', '', 'NAN', 'NONE']:
                    return True
        return False
    
    # Check for prior arrhythmias
    prior_arrhythmia_mask = df.apply(has_prior_arrhythmia, axis=1)
    prior_arrhythmia_count = prior_arrhythmia_mask.sum()
    
    print(f"\nPrior arrhythmia filtering:")
    print(f"  Patients with prior arrhythmia: {prior_arrhythmia_count}")
    
    # Remove patients with prior arrhythmias
    no_prior_arrhythmia_filter = ~prior_arrhythmia_mask
    df = df[no_prior_arrhythmia_filter].copy()
    labels = labels[no_prior_arrhythmia_filter]
    
    if filter_surgery:
        opcab_binary = opcab_binary[no_prior_arrhythmia_filter]
        opvalve_binary = opvalve_binary[no_prior_arrhythmia_filter]
        surgery_types = [surgery_types[i] for i in range(len(surgery_types)) if no_prior_arrhythmia_filter.iloc[i]]
    else:
        surgery_types = ["All"] * len(df)
    
    print(f"  Remaining after exclusion: {len(df)} samples")
    
    # Extract number from filename (e.g., "CTS 1.xml" -> 1)
    def extract_number(filename):
        if pd.isna(filename):
            return None
        filename_str = str(filename).strip()
        # Match pattern like "CTS 123.xml" or "CTS ECG File 123.xml"
        match = re.search(r'(\d+)', filename_str)
        if match:
            return int(match.group(1))
        return None
    
    # Extract numbers from filenames
    file_numbers = df[xml_col].apply(extract_number)
    
    # Create mapping from number to full XML path
    xml_dir_path = Path(xml_dir)
    xml_files_dict = {}
    if xml_dir_path.exists():
        for xml_file in xml_dir_path.glob("*.xml"):
            # Extract number from XML filename
            match = re.search(r'(\d+)', xml_file.name)
            if match:
                num = int(match.group(1))
                xml_files_dict[num] = str(xml_file.absolute())
    
    print(f"Found {len(xml_files_dict)} XML files in directory")
    
    # Match Excel rows to XML files
    matched_data = []
    for idx, (file_num, label, surgery_type) in enumerate(zip(file_numbers, labels, surgery_types)):
        if file_num is not None and file_num in xml_files_dict:
            matched_data.append({
                'xml_path': xml_files_dict[file_num],
                'label': label,
                'surgery_type': surgery_type
            })
    
    labels_df = pd.DataFrame(matched_data)
    
    print(f"\nMatched {len(labels_df)} samples")
    print(f"Label distribution:")
    print(labels_df['label'].value_counts())
    
    if 'surgery_type' in labels_df.columns:
        print(f"\nSurgery type distribution:")
        print(labels_df['surgery_type'].value_counts())
    
    # Verify XML files exist
    existing = labels_df['xml_path'].apply(lambda x: os.path.exists(x))
    missing_count = (~existing).sum()
    
    if missing_count > 0:
        print(f"\nWarning: {missing_count} XML files not found. Removing from dataset.")
        labels_df = labels_df[existing]
        print(f"Final sample count: {len(labels_df)}")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels_df.to_csv(output_path, index=False)
    print(f"\n✓ Labels saved to: {output_path}")
    print(f"  Total samples: {len(labels_df)}")
    print(f"  Positive (1): {labels_df['label'].sum()}")
    print(f"  Negative (0): {(labels_df['label'] == 0).sum()}")
    
    if 'surgery_type' in labels_df.columns:
        print(f"\n  Surgery breakdown:")
        for stype in labels_df['surgery_type'].unique():
            count = (labels_df['surgery_type'] == stype).sum()
            poaf_count = labels_df[labels_df['surgery_type'] == stype]['label'].sum()
            print(f"    {stype}: {count} samples ({poaf_count} POAF)")
    
    return labels_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare labels CSV from Excel file")
    parser.add_argument("--excel_path", type=str, required=True, help="Path to Excel file")
    parser.add_argument("--xml_dir", type=str, required=True, help="Directory containing XML files")
    parser.add_argument("--output", type=str, default="data/labels.csv", help="Output CSV path")
    parser.add_argument("--label_column", type=str, default="COtAFib [6945]", help="Column name for labels")
    parser.add_argument("--filter_surgery", action="store_true", default=True, help="Filter to CABG or Valve surgery only")
    parser.add_argument("--no_filter_surgery", dest="filter_surgery", action="store_false", help="Include all patients")
    
    args = parser.parse_args()
    
    prepare_labels(
        excel_path=args.excel_path,
        xml_dir=args.xml_dir,
        output_path=args.output,
        label_column=args.label_column,
        filter_surgery=args.filter_surgery
    )

