"""
Phase 9: Stratified 80/20 train/test per cohort (Global, CABG, Valve);
build four views for train and test; save key lists and view matrices.
"""
import pandas as pd
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from sklearn.model_selection import train_test_split


def run_phase_09():
    out_dir = config.OUTPUTS_DIR / "phase_09_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(config.OUTPUTS_DIR / "phase_07_fs" / "CTS_Master_v7.csv", low_memory=False)
    with open(config.OUTPUTS_DIR / "phase_08_fs" / "view_columns.json") as f:
        views = json.load(f)

    cohorts = {"Global": master, "CABG": master[master["cabg_case"] == 1], "Valve": master[master["valve_case"] == 1]}

    for cohort_name in getattr(config, "COHORTS", ["Global", "CABG", "Valve"]):
        if cohort_name not in cohorts:
            continue
        df = cohorts[cohort_name]
        if len(df) < 20:
            print(f"Phase 9: skip {cohort_name} (n={len(df)})")
            continue
        c_dir = out_dir / cohort_name
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "views").mkdir(exist_ok=True)

        y = df["target"]
        keys = df["CTS_Key"]
        train_keys, test_keys, y_train, y_test = train_test_split(
            keys, y, test_size=1 - config.TRAIN_FRACTION, stratify=y, random_state=config.RANDOM_STATE
        )

        (c_dir / "train_keys.txt").write_text("\n".join(train_keys.astype(str)), encoding="utf-8")
        (c_dir / "test_keys.txt").write_text("\n".join(test_keys.astype(str)), encoding="utf-8")

        train_df = df[df["CTS_Key"].isin(train_keys)]
        test_df = df[df["CTS_Key"].isin(test_keys)]

        view_list = getattr(config, "VIEWS", list(views.keys()))
        for view_name in view_list:
            if view_name not in views:
                continue
            cols = views[view_name]
            cols = [c for c in cols if c in df.columns]
            if not cols:
                continue
            X_train = train_df[["CTS_Key", "target"] + cols]
            X_test = test_df[["CTS_Key", "target"] + cols]
            X_train.to_csv(c_dir / "views" / f"{view_name}_train.csv", index=False)
            X_test.to_csv(c_dir / "views" / f"{view_name}_test.csv", index=False)

        print(f"Phase 9: {cohort_name} train={len(train_keys)} test={len(test_keys)}")

    print(f"Phase 9: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_09()
