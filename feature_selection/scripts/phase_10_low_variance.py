"""
Phase 10: Low-variance filtering (>= 99.5% single value); apply on train then test; save dropped lists.
"""
import pandas as pd
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _low_variance_columns(df, feature_cols, threshold=0.995):
    dropped = []
    for c in feature_cols:
        if c not in df.columns:
            continue
        vc = df[c].dropna().value_counts()
        if len(vc) == 0:
            dropped.append(c)
            continue
        top_frac = vc.iloc[0] / len(df)
        if top_frac >= threshold:
            dropped.append(c)
    return dropped


def run_phase_10():
    out_dir = config.OUTPUTS_DIR / "phase_10_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(config.OUTPUTS_DIR / "phase_08_fs" / "view_columns.json") as f:
        views = json.load(f)

    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", list(views.keys()))
    for cohort_name in cohorts:
        c_dir = config.OUTPUTS_DIR / "phase_09_fs" / cohort_name
        if not c_dir.exists():
            continue
        out_c = out_dir / cohort_name / "views_lv"
        out_c.mkdir(parents=True, exist_ok=True)

        for view_name in view_list:
            if view_name not in views:
                continue
            cols = views[view_name]
            train_path = c_dir / "views" / f"{view_name}_train.csv"
            if not train_path.exists():
                continue
            train_df = pd.read_csv(train_path, low_memory=False)
            feature_cols = [c for c in cols if c in train_df.columns and c not in ("CTS_Key", "target")]
            dropped = _low_variance_columns(train_df, feature_cols, config.LOW_VARIANCE_THRESHOLD)
            kept = [c for c in feature_cols if c not in dropped]

            (out_c / f"{view_name}_dropped.txt").write_text("\n".join(dropped), encoding="utf-8")
            (out_c / f"{view_name}_kept.json").write_text(json.dumps(kept), encoding="utf-8")

            # Save filtered train/test
            for split in ["train", "test"]:
                path = c_dir / "views" / f"{view_name}_{split}.csv"
                if not path.exists():
                    continue
                df = pd.read_csv(path, low_memory=False)
                cols_use = ["CTS_Key", "target"] + kept
                cols_use = [c for c in cols_use if c in df.columns]
                df[cols_use].to_csv(out_c / f"{view_name}_{split}.csv", index=False)

        print(f"Phase 10: {cohort_name} done")
    print(f"Phase 10: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_10()
