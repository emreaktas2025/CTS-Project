"""
Phase 2: Derive age at surgery; remove date/time columns; reorder (CTS_Key, age_at_surgery first).
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _parse_date(ser):
    return pd.to_datetime(ser, errors="coerce")


def run_phase_02(master_v1=None):
    out_dir = config.OUTPUTS_DIR / "phase_02_fs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_v1 is None:
        master = pd.read_csv(config.OUTPUTS_DIR / "phase_01_fs" / "CTS_Master_v1.csv", low_memory=False)
    else:
        master = master_v1.copy()

    # Find DOB and surgery date columns
    dob_col = None
    surg_col = None
    for c in master.columns:
        if "DOB" in c or c == "clinical__DOB [65]":
            dob_col = c
        if "SurgDt" in c or "Procedure Date" in c or "Procedure_DateTime" in c:
            if surg_col is None:
                surg_col = c

    if dob_col and surg_col:
        dob = _parse_date(master[dob_col])
        surg = _parse_date(master[surg_col])
        delta = (surg - dob).dt.days
        master["age_at_surgery"] = (delta / 365.25).round(1)
    else:
        master["age_at_surgery"] = pd.NA

    # Remove date/time columns
    date_like = [c for c in master.columns if any(x in c.lower() for x in ["date", "time", "dt ", "_dt"])]
    master = master.drop(columns=[c for c in date_like if c in master.columns], errors="ignore")

    # Reorder: CTS_Key, age_at_surgery first
    first = ["CTS_Key", "age_at_surgery"]
    rest = [c for c in master.columns if c not in first]
    master = master[first + rest]

    out_path = out_dir / "CTS_Master_v2.csv"
    master.to_csv(out_path, index=False)
    print(f"Phase 2: {master.shape[0]} x {master.shape[1]} -> {out_path}")
    return master, out_path


if __name__ == "__main__":
    run_phase_02()
