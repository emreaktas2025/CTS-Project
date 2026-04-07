"""
Data discovery: inspect Medical Data.xlsx and ecg_key_identifiers.xlsx.
Documents columns, sample values, and join logic for the pipeline.
"""
import pandas as pd
from pathlib import Path
import sys

# Add parent so we can import config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def main():
    data_dir = config.DATA_DIR
    out_dir = config.OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    report_lines = ["# Data Discovery Report\n"]

    # Medical Data
    med_path = data_dir / "Medical Data.xlsx"
    if not med_path.exists():
        report_lines.append(f"ERROR: {med_path} not found.\n")
    else:
        med = pd.read_excel(med_path)
        report_lines.append(f"## Medical Data.xlsx\n")
        report_lines.append(f"- Rows: {len(med)}\n")
        report_lines.append(f"- Columns: {len(med.columns)}\n")
        # Key columns
        for col in [config.LABEL_COLUMN, config.OPCAB_COLUMN, config.OPVALVE_COLUMN,
                    config.DOB_COLUMN, config.GENDER_COLUMN, config.CONCATENATED_MRN_COLUMN]:
            if col in med.columns:
                uniq = med[col].dropna().unique()[:5].tolist()
                report_lines.append(f"- `{col}`: sample values {uniq}\n")
            else:
                report_lines.append(f"- `{col}`: NOT FOUND\n")
        # Date columns
        date_cols = [c for c in med.columns if 'date' in c.lower() or 'dt' in c.lower() or 'Date' in c]
        report_lines.append(f"- Date-like columns: {date_cols}\n")
        # POAF distribution
        if config.LABEL_COLUMN in med.columns:
            report_lines.append(f"- {config.LABEL_COLUMN} value_counts:\n")
            report_lines.append(str(med[config.LABEL_COLUMN].value_counts(dropna=False)) + "\n")

    # ecg_key_identifiers
    key_path = data_dir / "ecg_key_identifiers.xlsx"
    if not key_path.exists():
        report_lines.append(f"ERROR: {key_path} not found.\n")
    else:
        key = pd.read_excel(key_path)
        report_lines.append(f"\n## ecg_key_identifiers.xlsx\n")
        report_lines.append(f"- Rows: {len(key)}\n")
        report_lines.append(f"- Columns: {list(key.columns)}\n")
        key["filename"] = key["CTS_XML"].astype(str).str.replace(" ", "_")
        report_lines.append(f"- filename (CTS_XML space->underscore) sample: {key['filename'].dropna().head(3).tolist()}\n")

    # Overlap with measurements
    meas_path = data_dir / "URMC_CTS_TripledSamples_measurements.csv"
    if meas_path.exists():
        meas = pd.read_csv(meas_path, nrows=0)
        meas_full = pd.read_csv(meas_path, usecols=["filename"])
        n_meas = len(meas_full)
        if key_path.exists():
            key = pd.read_excel(key_path)
            key["filename"] = key["CTS_XML"].astype(str).str.replace(" ", "_")
            overlap = set(key["filename"].dropna()) & set(meas_full["filename"])
            report_lines.append(f"\n## Measurements CSV\n")
            report_lines.append(f"- Rows: {n_meas}\n")
            report_lines.append(f"- Overlap (key filename in measurements): {len(overlap)}\n")

    report_path = out_dir / "data_discovery_report.md"
    report_path.write_text("".join(report_lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    return report_path


if __name__ == "__main__":
    main()
