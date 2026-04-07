"""
Phase 4: Encode target clinical__COtAFib [6945]: Y->1, N->0; verify distribution; reorder (target second).
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_04(master_v3=None):
    out_dir = config.OUTPUTS_DIR / "phase_04_fs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_v3 is None:
        master = pd.read_csv(config.OUTPUTS_DIR / "phase_03_fs" / "CTS_Master_v3.csv", low_memory=False)
    else:
        master = master_v3.copy()

    target_col = "clinical__COtAFib [6945]"
    if target_col not in master.columns:
        # try without prefix
        cand = [c for c in master.columns if "COtAFib" in c]
        target_col = cand[0] if cand else None
    if target_col is None:
        raise ValueError("Target column COtAFib not found.")

    def encode(y):
        if pd.isna(y):
            return 0
        v = str(y).upper().strip()
        if v in ("Y", "YES", "1", "TRUE", "T"):
            return 1
        return 0

    master["target"] = master[target_col].map(encode)
    # Drop original target column from feature set (keep for reference we can drop later)
    print(f"Phase 4: target distribution: {master['target'].value_counts().to_dict()}")

    # Reorder: CTS_Key, target, age_at_surgery, ...
    first = ["CTS_Key", "target", "age_at_surgery"]
    rest = [c for c in master.columns if c not in first]
    master = master[first + rest]

    out_path = out_dir / "CTS_Master_v4.csv"
    master.to_csv(out_path, index=False)
    print(f"Phase 4: {master.shape[0]} x {master.shape[1]} -> {out_path}")
    return master, out_path


if __name__ == "__main__":
    run_phase_04()
