"""
Script to create cohort-specific label files from the main labels.csv.

This script creates:
- labels_cabg_only.csv: Includes CABG and Both surgery types
- labels_valve_only.csv: Includes Valve and Both surgery types

Both cohorts include patients with "Both" surgery types to ensure
all relevant instances are included in each cohort.
"""

import pandas as pd
import argparse
from pathlib import Path


def create_cohort_files(labels_csv_path: str, output_dir: str = None):
    """
    Create cohort-specific label files from main labels.csv.
    
    Args:
        labels_csv_path: Path to main labels.csv file
        output_dir: Directory to save cohort files (default: same as labels_csv_path)
    """
    labels_path = Path(labels_csv_path)
    
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_csv_path}")
    
    # Read the main labels file
    print(f"Reading labels file: {labels_csv_path}")
    df_all = pd.read_csv(labels_path)
    
    print("\nOriginal labels.csv:")
    print(df_all['surgery_type'].value_counts())
    print(f"Total: {len(df_all)}")
    
    # Create CABG cohort: includes CABG and Both
    df_cabg = df_all[df_all['surgery_type'].isin(['CABG', 'Both'])].copy()
    print(f"\nCABG cohort (CABG + Both): {len(df_cabg)}")
    print(df_cabg['surgery_type'].value_counts())
    
    # Create Valve cohort: includes Valve and Both
    df_valve = df_all[df_all['surgery_type'].isin(['Valve', 'Both'])].copy()
    print(f"\nValve cohort (Valve + Both): {len(df_valve)}")
    print(df_valve['surgery_type'].value_counts())
    
    # Determine output directory
    if output_dir is None:
        output_dir = labels_path.parent
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the cohort files
    cabg_path = output_dir / 'labels_cabg_only.csv'
    valve_path = output_dir / 'labels_valve_only.csv'
    
    df_cabg.to_csv(cabg_path, index=False)
    df_valve.to_csv(valve_path, index=False)
    
    print(f"\n✓ Saved {cabg_path} with {len(df_cabg)} rows")
    print(f"✓ Saved {valve_path} with {len(df_valve)} rows")
    
    return cabg_path, valve_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create cohort-specific label files from main labels.csv"
    )
    parser.add_argument(
        "--labels_csv",
        type=str,
        default="data/labels.csv",
        help="Path to main labels.csv file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save cohort files (default: same directory as labels_csv)"
    )
    
    args = parser.parse_args()
    
    create_cohort_files(args.labels_csv, args.output_dir)

