"""
Phase 6: Isolate pre-operative features; exclude prior arrhythmia; output features and target tables.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _has_prior_arrhythmia(row, cols, df):
    for c in cols:
        if c not in df.columns:
            continue
        v = row[c]
        if pd.isna(v):
            continue
        v = str(v).upper().strip()
        if v not in ("N", "NO", "0", "", "NAN", "NONE"):
            return True
    return False


def run_phase_06(master_v5=None):
    out_dir = config.OUTPUTS_DIR / "phase_06_fs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_v5 is None:
        master = pd.read_csv(config.OUTPUTS_DIR / "phase_05_fs" / "CTS_Master_v5.csv", low_memory=False)
    else:
        master = master_v5.copy()

    # Exclude prior arrhythmia
    arr_cols = [f"clinical__{c}" for c in config.ARRHYTHMIA_COLUMNS]
    arr_cols = [c for c in arr_cols if c in master.columns]
    if arr_cols:
        mask = master.apply(lambda row: _has_prior_arrhythmia(row, arr_cols, master), axis=1)
        n_excl = mask.sum()
        master = master[~mask].copy()
        print(f"Phase 6: excluded {n_excl} with prior arrhythmia")
    else:
        print("Phase 6: no arrhythmia columns found, no exclusion.")

    # Remove lead shape categorical (stshape, etc.) - columns with string/categorical that are not useful
    lead_cols = [c for c in master.columns if c.startswith("lead__")]
    to_drop_shape = [c for c in lead_cols if "shape" in c.lower() or "Shape" in c]
    master = master.drop(columns=[c for c in to_drop_shape if c in master.columns], errors="ignore")

    # Separate features and target (exclude IDs and target; filename if present is not a feature)
    id_cols = ["CTS_Key", "filename"]
    target_col = "target"
    feature_cols = [c for c in master.columns if c not in id_cols and c != target_col]

    features_df = master[["CTS_Key"] + feature_cols].copy()
    target_df = master[["CTS_Key", target_col]].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(out_dir / "CTS_Master_v6_features.csv", index=False)
    target_df.to_csv(out_dir / "CTS_Master_v6_target.csv", index=False)
    print(f"Phase 6: features {features_df.shape}, target {target_df.shape}")

    # Also save full master for Phase 7 (with cohort flags)
    return master, features_df, target_df


if __name__ == "__main__":
    run_phase_06()
