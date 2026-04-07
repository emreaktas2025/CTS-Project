"""
Phase 1: Integrate multiple data sources.
Build CTS_Master_v1: join clinical, key, lead ECG, global ECG; normalize CTS_Key; apply prefixes.
"""
import pandas as pd
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _normalize_cts_key(cts_num) -> str:
    """Format as CTS_###."""
    if pd.isna(cts_num):
        return None
    n = int(float(cts_num))
    return f"CTS_{n}"


def run_phase_01():
    data_dir = config.DATA_DIR
    out_dir = config.OUTPUTS_DIR / "phase_01_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ECG key identifiers: link Concatenated_MRN <-> filename
    key = pd.read_excel(config.ECG_KEY_IDENTIFIERS_PATH)
    key["filename"] = key["CTS_XML"].astype(str).str.replace(" ", "_")
    key = key.dropna(subset=["filename", "CTS_Number"])
    key["CTS_Key"] = key["CTS_Number"].map(_normalize_cts_key)
    key = key[["Concatenated_MRN", "CTS_Key", "filename", "CTS_Number"]].drop_duplicates()

    # 2. Medical Data (clinical + labels)
    med = pd.read_excel(config.MEDICAL_DATA_PATH)
    # Keep one row per Concatenated_MRN (first); if multiple procedures we take first
    med = med.drop_duplicates(subset=[config.CONCATENATED_MRN_COLUMN], keep="first")

    # 3. Join key -> medical on Concatenated_MRN
    master = key.merge(
        med,
        on=config.CONCATENATED_MRN_COLUMN,
        how="inner",
        suffixes=("", "_med"),
    )

    # 4. Lead measurements
    lead = pd.read_csv(config.MEASUREMENTS_CSV, low_memory=False)
    lead_cols = [c for c in lead.columns if c != "filename"]
    lead = lead.rename(columns={c: f"lead__{c}" for c in lead_cols})
    lead = lead.rename(columns={"lead__filename": "filename"})
    master = master.merge(lead, on="filename", how="inner")

    # 5. Global measurements
    global_df = pd.read_csv(config.GLOBAL_MEASUREMENTS_CSV, low_memory=False)
    glob_cols = [c for c in global_df.columns if c != "filename"]
    global_df = global_df.rename(columns={c: f"global__{c}" for c in glob_cols})
    master = master.merge(global_df, on="filename", how="left")

    # 6. Prefix clinical columns (exclude join keys and already-prefixed)
    exclude = {"Concatenated_MRN", "CTS_Key", "filename", "CTS_Number"}
    to_prefix = [c for c in master.columns if c not in exclude and not c.startswith(("lead__", "global__"))]
    master = master.rename(columns={c: f"clinical__{c}" for c in to_prefix})

    # 7. Reorder: CTS_Key first, then rest
    first_cols = ["CTS_Key", "filename"]
    other = [c for c in master.columns if c not in first_cols]
    master = master[first_cols + other]

    out_path = out_dir / "CTS_Master_v1.csv"
    master.to_csv(out_path, index=False)
    print(f"Phase 1: {master.shape[0]} x {master.shape[1]} -> {out_path}")
    return master, out_path


if __name__ == "__main__":
    run_phase_01()
