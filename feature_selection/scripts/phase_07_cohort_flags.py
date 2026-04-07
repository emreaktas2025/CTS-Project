"""
Phase 7: Create cohort flags (cabg_case, valve_case, surgery_group) from surgery columns.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _to_binary(ser):
    """Convert to 0/1; handles numeric (0/1) or string (Yes/No, Yes planned, Y/N)."""
    if ser is None or len(ser) == 0:
        return ser
    if pd.api.types.is_numeric_dtype(ser):
        return ser.fillna(0).astype(int).clip(0, 1)
    # String-like: same rules as Phase 5 _binary_clean
    def f(x):
        if pd.isna(x):
            return 0
        v = str(x).upper().strip()
        if v in ("Y", "YES", "1", "TRUE", "T"):
            return 1
        if v.startswith("YES") or v.startswith("Y,"):
            return 1
        return 0
    return ser.map(f).astype(int)


def run_phase_07():
    out_dir = config.OUTPUTS_DIR / "phase_07_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load features and target to attach cohort flags
    feat = pd.read_csv(config.OUTPUTS_DIR / "phase_06_fs" / "CTS_Master_v6_features.csv", low_memory=False)
    tgt = pd.read_csv(config.OUTPUTS_DIR / "phase_06_fs" / "CTS_Master_v6_target.csv")

    # Get surgery indicators (prefer _cleaned, else raw column)
    opcab_c = "clinical__OpCAB [2120]_cleaned"
    opvalve_c = "clinical__OpValve [2129]_cleaned"
    if opcab_c not in feat.columns:
        opcab_c = "clinical__OpCAB [2120]"
    if opvalve_c not in feat.columns:
        opvalve_c = "clinical__OpValve [2129]"

    cabg = _to_binary(feat[opcab_c]) if opcab_c in feat.columns else pd.Series(0, index=feat.index)
    valve = _to_binary(feat[opvalve_c]) if opvalve_c in feat.columns else pd.Series(0, index=feat.index)

    feat["cabg_case"] = cabg
    feat["valve_case"] = valve
    feat["surgery_group"] = "Global"
    feat.loc[cabg == 1, "surgery_group"] = "CABG"
    feat.loc[valve == 1, "surgery_group"] = "Valve"
    feat.loc[(cabg == 1) & (valve == 1), "surgery_group"] = "Both"

    master_v7 = feat.merge(tgt, on="CTS_Key", how="inner")
    # Reorder: CTS_Key, target, cohort flags, ...
    first = ["CTS_Key", "target", "cabg_case", "valve_case", "surgery_group"]
    rest = [c for c in master_v7.columns if c not in first]
    master_v7 = master_v7[first + rest]

    out_path = out_dir / "CTS_Master_v7.csv"
    master_v7.to_csv(out_path, index=False)
    print(f"Phase 7: {master_v7.shape[0]} x {master_v7.shape[1]} -> {out_path}")
    return master_v7, out_path


if __name__ == "__main__":
    run_phase_07()
