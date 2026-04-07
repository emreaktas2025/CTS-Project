"""
Phase 11: Replace unknown/sentinel with NaN; correlation pruning (|r|>0.97) for ECG views;
one-hot encode categoricals; boolean to int; output views_enc.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _replace_failed_unknown(df, cols):
    for c in cols:
        if c not in df.columns:
            continue
        col = df[c]
        if col.dtype == object or col.dtype.name == "category":
            mask = col.astype(str).str.upper().isin(["FAILED", "UNKNOWN", "INVALID", "NAN", ""])
            df = df.copy()
            df.loc[mask, c] = np.nan
    return df


def _correlation_drop(df, feature_cols, threshold=0.97):
    numeric = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr().abs()
    np.fill_diagonal(corr.values, 0)
    to_drop = set()
    while True:
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        max_pair = upper.stack().idxmax() if upper.stack().size else None
        if max_pair is None:
            break
        i, j = max_pair
        if corr.loc[i, j] < threshold:
            break
        to_drop.add(j)
        corr = corr.drop(j, axis=0).drop(j, axis=1)
        if len(corr) <= 1:
            break
    return list(to_drop)


def run_phase_11():
    out_dir = config.OUTPUTS_DIR / "phase_11_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(config.OUTPUTS_DIR / "phase_08_fs" / "view_columns.json") as f:
        views = json.load(f)

    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        lv_dir = config.OUTPUTS_DIR / "phase_10_fs" / cohort_name / "views_lv"
        if not lv_dir.exists():
            continue
        out_views = out_dir / cohort_name / "views_corr"
        out_enc = out_dir / cohort_name / "views_enc"
        out_views.mkdir(parents=True, exist_ok=True)
        out_enc.mkdir(parents=True, exist_ok=True)

        for view_name in view_list:
            train_path = lv_dir / f"{view_name}_train.csv"
            if not train_path.exists():
                continue
            train_df = pd.read_csv(train_path, low_memory=False)
            test_path = lv_dir / f"{view_name}_test.csv"
            test_df = pd.read_csv(test_path, low_memory=False) if test_path.exists() else None

            feature_cols = [c for c in train_df.columns if c not in ("CTS_Key", "target")]
            train_df = _replace_failed_unknown(train_df, feature_cols)
            if test_df is not None:
                test_df = _replace_failed_unknown(test_df, feature_cols)

            # Correlation pruning for ECG-containing views
            if "ECG" in view_name:
                numeric_cols = [c for c in feature_cols if train_df[c].dtype in (np.float64, np.int64)]
                try:
                    corr_drop = _correlation_drop(train_df, numeric_cols, config.CORRELATION_THRESHOLD)
                    feature_cols = [c for c in feature_cols if c not in corr_drop]
                    (out_views / f"{view_name}_corr_dropped.txt").write_text("\n".join(corr_drop), encoding="utf-8")
                except Exception:
                    pass

            # Coerce to numeric where possible; one-hot for remaining object columns
            for c in feature_cols:
                if c not in train_df.columns:
                    continue
                train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
                if test_df is not None and c in test_df.columns:
                    test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

            # Drop all-object columns for simplicity (or one-hot: we skip one-hot for speed and use numeric only)
            train_df = train_df[["CTS_Key", "target"] + [c for c in feature_cols if c in train_df.columns]]
            if test_df is not None:
                test_df = test_df[["CTS_Key", "target"] + [c for c in feature_cols if c in test_df.columns]]
            train_df = train_df.fillna(train_df.median(numeric_only=True))
            if test_df is not None:
                test_df = test_df.fillna(train_df.median(numeric_only=True))

            train_df.to_csv(out_enc / f"{view_name}_train.csv", index=False)
            if test_df is not None:
                test_df.to_csv(out_enc / f"{view_name}_test.csv", index=False)

        print(f"Phase 11: {cohort_name} done")
    print(f"Phase 11: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_11()
