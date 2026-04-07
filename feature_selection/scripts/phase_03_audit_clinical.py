"""
Phase 3: Audit clinical variables (list, unique values, missingness); define fill rules; output audit report.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_03(master_v2=None):
    out_dir = config.OUTPUTS_DIR / "phase_03_fs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if master_v2 is None:
        master = pd.read_csv(config.OUTPUTS_DIR / "phase_02_fs" / "CTS_Master_v2.csv", low_memory=False)
    else:
        master = master_v2.copy()

    clinical_cols = [c for c in master.columns if c.startswith("clinical__")]
    lines = ["# Phase 3: Clinical variables audit\n", f"Total clinical columns: {len(clinical_cols)}\n\n"]

    for c in clinical_cols[:50]:  # limit for report size
        uniq = master[c].dropna().unique()
        n_uniq = len(uniq)
        n_miss = master[c].isna().sum()
        sample = list(uniq[:5]) if n_uniq else []
        lines.append(f"- **{c}**: missing={n_miss}, n_unique={n_uniq}, sample={sample}\n")

    if len(clinical_cols) > 50:
        lines.append(f"\n... and {len(clinical_cols) - 50} more columns.\n")

    report_path = out_dir / "clinical_audit_report.md"
    report_path.write_text("".join(lines), encoding="utf-8")

    out_path = out_dir / "CTS_Master_v3.csv"
    master.to_csv(out_path, index=False)
    print(f"Phase 3: audit -> {report_path}, master -> {out_path}")
    return master, out_path


if __name__ == "__main__":
    run_phase_03()
