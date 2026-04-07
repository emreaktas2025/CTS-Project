"""
Phase 5: Harmonize clinical variables.
Create cleaned binary versions (_cleaned), map categoricals to 0/1, remove post-operative outcome columns.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _binary_clean(ser):
    """Map to 0/1; accept Y, YES, 1, TRUE, and 'Yes, planned' / 'Yes, unplanned...' style values."""
    def f(x):
        if pd.isna(x):
            return 0
        v = str(x).upper().strip()
        if v in ("Y", "YES", "1", "TRUE", "T"):
            return 1
        if v.startswith("YES") or v.startswith("Y,"):
            return 1
        return 0
    return ser.map(f)


def run_phase_05(master_v4=None):
    out_dir = config.OUTPUTS_DIR / "phase_05_fs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_v4 is None:
        master = pd.read_csv(config.OUTPUTS_DIR / "phase_04_fs" / "CTS_Master_v4.csv", low_memory=False)
    else:
        master = master_v4.copy()

    clinical = [c for c in master.columns if c.startswith("clinical__")]
    # Drop all clinical columns after ReadmPro [7165] (post-discharge/readmission etc.)
    if config.READMPRO_COLUMN in master.columns:
        clinical_ordered = [c for c in master.columns if c.startswith("clinical__")]
        try:
            idx = clinical_ordered.index(config.READMPRO_COLUMN)
            to_drop_after = clinical_ordered[idx + 1:]
            master = master.drop(columns=[c for c in to_drop_after if c in master.columns], errors="ignore")
        except ValueError:
            pass
    # Post-operative / outcome columns to remove (do not use as features)
    post_op_keywords = ["COtAFib", "Readmit", "Complics", "DischMort", "Mt30", "DCSTATUS", "DCAmiodarone",
                        "POAFIB", "Patient Expired", "Post-Op", "POREADR", "Date of Readmission"]
    to_drop = [c for c in master.columns if c.startswith("clinical__") and any(kw in c for kw in post_op_keywords)]
    master = master.drop(columns=[c for c in to_drop if c in master.columns], errors="ignore")
    # Remove EMRNs, patient/hospital names, and other identifiers
    to_drop_id = [c for c in config.IDENTIFIER_OR_NAME_COLUMNS if c in master.columns]
    master = master.drop(columns=to_drop_id, errors="ignore")

    # Surgery columns we keep and clean for cohort flags
    opcab = "clinical__OpCAB [2120]"
    opvalve = "clinical__OpValve [2129]"
    for col in [opcab, opvalve]:
        if col in master.columns:
            master[col + "_cleaned"] = _binary_clean(master[col])

    # Gender: map to 0/1 (e.g. M=1 F=0 or use as-is numeric)
    gender_col = "clinical__Gender [75]"
    if gender_col in master.columns:
        g = master[gender_col].astype(str).str.upper()
        master["clinical__Gender_cleaned"] = (g.str.startswith("M") | (g == "1")).astype(int)

    # Drop original columns that we replaced with _cleaned (optional: keep originals for audit)
    # We keep OpCAB/OpValve originals for Phase 7; only add _cleaned for use as features.

    # Drop columns with more than 60% zeros (sparse / low-information)
    exclude = {"CTS_Key", "target", "filename"}
    feature_cols = [c for c in master.columns if c not in exclude]
    to_drop_zeros = []
    for col in feature_cols:
        if col not in master.columns:
            continue
        if not pd.api.types.is_numeric_dtype(master[col]):
            continue
        zero_frac = (master[col] == 0).sum() / len(master)
        if zero_frac >= config.ZERO_FRACTION_THRESHOLD:
            to_drop_zeros.append(col)
    if to_drop_zeros:
        master = master.drop(columns=to_drop_zeros, errors="ignore")
        print(f"Phase 5: dropped {len(to_drop_zeros)} columns with >= 60% zeros")

    out_path = out_dir / "CTS_Master_v5.csv"
    master.to_csv(out_path, index=False)
    print(f"Phase 5: {master.shape[0]} x {master.shape[1]} -> {out_path}")
    return master, out_path


if __name__ == "__main__":
    run_phase_05()
