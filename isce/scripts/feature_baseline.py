"""
Feature Baseline: Logistic Regression on Philips ECG Measurements + Age + Sex.

Extracts global/cross-lead measurements from Philips XML files and runs
stratified 5-fold CV with LogisticRegression to establish a classical ML
baseline for POAF prediction.

Three versions per cohort:
  1. All features (ECG measurements + age + sex)
  2. ECG measurements only
  3. Age + sex only

Usage:
    cd isce
    python -m scripts.feature_baseline
"""
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg
from src.evaluation import bootstrap_auc_ci, compute_metrics

PHILIPS_NS = {"ns": "http://www3.medical.philips.com"}

# Mapping: XML tag -> feature name
GLOBAL_MEASUREMENTS = {
    "print": "p_duration",
    "qrsdur": "qrs_duration",
    "qtint": "qt_interval",
    "qtcf": "qtcf",
    "qrsfrontaxis": "qrs_axis",
}

CROSSLEAD_MEASUREMENTS = {
    "meanprseg": "pr_interval",
    "qtintdispersion": "qt_dispersion",
    "meanqrsdur": "mean_qrs_dur",
}

ECG_FEATURE_COLS = [
    "p_duration", "qrs_duration", "qt_interval", "qtcf", "qrs_axis",
    "pr_interval", "qt_dispersion", "mean_qrs_dur",
]

ALL_FEATURE_COLS = ECG_FEATURE_COLS + ["age", "sex"]


def extract_measurements(xml_path: str) -> Dict[str, float]:
    """
    Extract global and cross-lead measurements from a Philips ECG XML file.

    Returns dict with feature names as keys. Missing/non-numeric values are NaN.
    """
    result = {v: np.nan for v in GLOBAL_MEASUREMENTS.values()}
    result.update({v: np.nan for v in CROSSLEAD_MEASUREMENTS.values()})

    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return result

    # Global measurements (first occurrence)
    gm = root.find(".//ns:globalmeasurements", PHILIPS_NS)
    if gm is not None:
        for xml_tag, feat_name in GLOBAL_MEASUREMENTS.items():
            elem = gm.find(f"ns:{xml_tag}", PHILIPS_NS)
            if elem is not None and elem.text:
                try:
                    result[feat_name] = float(elem.text.strip())
                except ValueError:
                    pass

    # Cross-lead measurements
    cm = root.find(".//ns:crossleadmeasurements", PHILIPS_NS)
    if cm is not None:
        for xml_tag, feat_name in CROSSLEAD_MEASUREMENTS.items():
            elem = cm.find(f"ns:{xml_tag}", PHILIPS_NS)
            if elem is not None and elem.text:
                try:
                    result[feat_name] = float(elem.text.strip())
                except ValueError:
                    pass

    return result


def load_features(csv_path: str, xml_dir: str) -> pd.DataFrame:
    """
    Load cohort CSV, parse XML measurements, return feature DataFrame.

    Returns DataFrame with columns: label + ECG features + age + sex.
    """
    df = pd.read_csv(csv_path)

    # Resolve XML paths
    available = {}
    if os.path.exists(xml_dir):
        available = {f: os.path.join(xml_dir, f) for f in os.listdir(xml_dir) if f.endswith(".xml")}

    def resolve(p):
        if pd.isna(p):
            return p
        s = str(p).strip()
        if os.path.exists(s):
            return os.path.abspath(s)
        fn = os.path.basename(s)
        if fn in available:
            return available[fn]
        return s

    if "xml_path" in df.columns:
        df["xml_path"] = df["xml_path"].apply(resolve)

    # Filter to existing XML files
    ok = df["xml_path"].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
    df = df[ok].copy()
    df = df.drop_duplicates(subset=["xml_path"], keep="first")
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    # Extract measurements from each XML
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Parsing XMLs"):
        meas = extract_measurements(row["xml_path"])
        meas["label"] = row["label"]
        meas["age"] = row.get("age_at_surgery", np.nan)
        meas["sex"] = row.get("gender", np.nan)
        records.append(meas)

    feat_df = pd.DataFrame(records)
    return feat_df


def run_lr_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    cohort_name: str,
    seed: int = 42,
    n_folds: int = 5,
) -> Dict:
    """
    Run stratified k-fold CV with LogisticRegression.

    Drops rows with >3 NaN ECG features, imputes remaining with train-fold
    median, StandardScaler normalizes, then fits LR(C=0.1, max_iter=1000).

    Returns dict with pooled metrics and per-fold AUCs.
    """
    work = df.copy()

    # Drop rows where >3 ECG feature columns are NaN
    ecg_cols_present = [c for c in ECG_FEATURE_COLS if c in feature_cols]
    if ecg_cols_present:
        nan_count = work[ecg_cols_present].isna().sum(axis=1)
        work = work[nan_count <= 3].reset_index(drop=True)

    labels = work["label"].values
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    all_y_true = []
    all_y_prob = []
    fold_aucs = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(work, labels), 1):
        X_train = work.loc[train_idx, feature_cols].copy()
        X_val = work.loc[val_idx, feature_cols].copy()
        y_train = labels[train_idx]
        y_val = labels[val_idx]

        # Impute NaN with train-fold median
        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_val = X_val.fillna(medians)

        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # Fit LR
        lr = LogisticRegression(max_iter=1000, C=0.1, random_state=seed)
        lr.fit(X_train, y_train)

        y_prob = lr.predict_proba(X_val)[:, 1]
        from sklearn.metrics import roc_auc_score
        fold_auc = roc_auc_score(y_val, y_prob) if len(np.unique(y_val)) > 1 else 0.5
        fold_aucs.append(fold_auc)

        all_y_true.extend(y_val.tolist())
        all_y_prob.extend(y_prob.tolist())

    y_true = np.array(all_y_true)
    y_prob = np.array(all_y_prob)

    # Pooled metrics with bootstrap CI
    metrics = compute_metrics(y_true, y_prob, bootstrap_ci=True)
    metrics["mean_auc"] = float(np.mean(fold_aucs))
    metrics["std_auc"] = float(np.std(fold_aucs))
    metrics["per_fold_aucs"] = fold_aucs
    metrics["n_samples"] = len(work)
    metrics["cohort"] = cohort_name

    return metrics


def print_summary(results: List[Dict]) -> None:
    """Print a clean comparison table."""
    print("\n" + "=" * 90)
    print(f"{'Cohort':<8} {'Features':<14} {'N':>5}  {'AUC (95% CI)':>22}  "
          f"{'AUPRC':>6}  {'Sens':>5}  {'Spec':>5}")
    print("-" * 90)

    for r in results:
        auc_str = f"{r['auc']:.4f} ({r['auc_lower']:.4f}-{r['auc_upper']:.4f})"
        print(f"{r['cohort']:<8} {r['feature_set']:<14} {r['n_samples']:>5}  "
              f"{auc_str:>22}  {r['auprc']:>6.4f}  "
              f"{r['sensitivity']:>5.3f}  {r['specificity']:>5.3f}")

    print("=" * 90)


def main():
    xml_dir = str(cfg.paths.xml_dir)
    seed = cfg.training.seed

    cohorts = {
        "cabg": str(cfg.paths.labels_cabg),
        "valve": str(cfg.paths.labels_valve),
    }

    feature_sets = {
        "All":      ALL_FEATURE_COLS,
        "ECG only": ECG_FEATURE_COLS,
        "Age+Sex":  ["age", "sex"],
    }

    all_results = []

    for cohort_name, csv_path in cohorts.items():
        print(f"\n{'='*60}")
        print(f"  Cohort: {cohort_name.upper()}")
        print(f"{'='*60}")

        df = load_features(csv_path, xml_dir)
        n_pos = int(df["label"].sum())
        n_neg = len(df) - n_pos
        print(f"  Loaded {len(df)} patients ({n_pos} POAF+, {n_neg} POAF-)")

        # Show feature availability
        for col in ECG_FEATURE_COLS:
            n_valid = df[col].notna().sum()
            print(f"    {col:<16}: {n_valid}/{len(df)} valid ({100*n_valid/len(df):.1f}%)")

        for feat_name, feat_cols in feature_sets.items():
            print(f"\n  --- {feat_name} ---")
            metrics = run_lr_cv(df, feat_cols, cohort_name, seed=seed)
            metrics["feature_set"] = feat_name

            print(f"  Pooled AUC: {metrics['auc']:.4f} "
                  f"({metrics['auc_lower']:.4f}-{metrics['auc_upper']:.4f})")
            print(f"  Mean AUC:   {metrics['mean_auc']:.4f} ± {metrics['std_auc']:.4f}")
            print(f"  Per-fold:   {['%.4f' % a for a in metrics['per_fold_aucs']]}")

            all_results.append(metrics)

    print_summary(all_results)


if __name__ == "__main__":
    main()
