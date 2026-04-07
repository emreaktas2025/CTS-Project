"""
Phase 8: Define four modeling views (ECG-only, Clinical-only, ECG+Demographic, ECG+Clinical).
Document column groups and verify no target leakage.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_08():
    out_dir = config.OUTPUTS_DIR / "phase_08_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(config.OUTPUTS_DIR / "phase_07_fs" / "CTS_Master_v7.csv", low_memory=False)
    exclude = {"CTS_Key", "target", "cabg_case", "valve_case", "surgery_group", "filename"}
    feature_cols = [c for c in master.columns if c not in exclude]

    lead_cols = [c for c in feature_cols if c.startswith("lead__")]
    global_cols = [c for c in feature_cols if c.startswith("global__")]
    clinical_cols = [c for c in feature_cols if c.startswith("clinical__")]
    # Demographic: age + gender
    demo_cols = [c for c in feature_cols if c in ("age_at_surgery",) or "Gender" in c or "age" in c.lower()]

    views = {
        "ECG_only": lead_cols + global_cols,
        "Clinical_only": clinical_cols,
        "ECG_plus_Demographic": lead_cols + global_cols + demo_cols,
        "ECG_plus_Clinical": lead_cols + global_cols + clinical_cols,
    }

    # Remove duplicates and ensure no target
    for k, v in views.items():
        views[k] = [c for c in v if c in master.columns]
        views[k] = list(dict.fromkeys(views[k]))

    doc = [
        "# Phase 8: View definitions\n",
        f"- ECG_only: {len(views['ECG_only'])} features\n",
        f"- Clinical_only: {len(views['Clinical_only'])} features\n",
        f"- ECG_plus_Demographic: {len(views['ECG_plus_Demographic'])} features\n",
        f"- ECG_plus_Clinical: {len(views['ECG_plus_Clinical'])} features\n",
    ]
    (out_dir / "view_definitions.md").write_text("".join(doc), encoding="utf-8")

    # Save view column lists for Phase 9
    import json
    (out_dir / "view_columns.json").write_text(json.dumps(views, indent=2), encoding="utf-8")
    print(f"Phase 8: views defined -> {out_dir}")
    return views


if __name__ == "__main__":
    run_phase_08()
