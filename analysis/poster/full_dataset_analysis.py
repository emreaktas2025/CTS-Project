#!/usr/bin/env python3
"""
Full-dataset analysis (all surgery types combined): ROC plot, performance metrics table, DeLong tests.
Data: CNN from phase13 cv_all; DXL-XGB and IntelliCardio-XGB from pooled CABG + Valve predictions.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

# DeLong test (from statistical_analysis)
sys_path = BASE / "statistical_analysis"
if str(sys_path) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(sys_path))
from delong_test import delong_test, unpaired_auc_comparison


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    """Optimal threshold and sensitivity/specificity at Youden's J."""
    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = np.argmax(j)
    return thresh[idx], tpr[idx], 1 - fpr[idx]


def metrics_at_youden(y_true: np.ndarray, y_prob: np.ndarray):
    """Sensitivity, Specificity, PPV, NPV, Brier, AUROC (pooled)."""
    thresh, sens, spec = youden_threshold(y_true, y_prob)
    y_pred = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    brier = brier_score_loss(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    return {
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "brier_score": brier,
        "auroc": auroc,
        "threshold": thresh,
    }


def load_cnn_full():
    """CNN: phase13 cv_all (full dataset), pool all folds."""
    phase13 = BASE / "isce" / "output" / "phase13"
    candidates = list(phase13.glob("run_*/cv_all/cv_results.json")) if phase13.exists() else []
    path = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else (phase13 / "run_20260318_074623_s42" / "cv_all" / "cv_results.json")
    if not path.exists():
        return None, None
    with open(path) as f:
        data = json.load(f)
    y_true_list = []
    y_prob_list = []
    for fold in data["per_fold"]:
        y_true_list.extend(fold["y_true"])
        y_prob_list.extend(fold["y_prob"])
    return np.array(y_true_list), np.array(y_prob_list)


def load_dxl_full():
    """DXL-XGB: prefer full-cohort predictions (same N as CNN); else pool CABG + Valve."""
    base = BASE / "dxl" / "outputs" / "dxl"
    # Prefer full cohort so sample size matches CNN (enables paired DeLong)
    p_full = base / "full" / "xgb" / "predictions" / "pooled_predictions.csv"
    if p_full.exists():
        df = pd.read_csv(p_full)
        return df["y_true"].values, df["y_proba"].values
    parts = []
    for cohort in ("cabg", "valve"):
        p = base / cohort / "xgb" / "predictions" / "pooled_predictions.csv"
        if p.exists():
            df = pd.read_csv(p)
            parts.append(df[["y_true", "y_proba"]])
    if not parts:
        return None, None
    df = pd.concat(parts, ignore_index=True)
    return df["y_true"].values, df["y_proba"].values


def load_intellicardio_full():
    """IntelliCardio-XGB: prefer full-cohort predictions (same N as CNN); else pool CABG + Valve."""
    base = BASE / "smart_ecg" / "outputs" / "smart_ecg"
    # Prefer full cohort so sample size matches CNN (enables paired DeLong)
    p_full = base / "full" / "xgb" / "predictions" / "pooled_predictions.csv"
    if p_full.exists():
        df = pd.read_csv(p_full)
        return df["y_true"].values, df["y_proba"].values
    parts = []
    for cohort in ("cabg", "valve"):
        p = base / cohort / "xgb" / "predictions" / "pooled_predictions.csv"
        if p.exists():
            df = pd.read_csv(p)
            parts.append(df[["y_true", "y_proba"]])
    if not parts:
        return None, None
    df = pd.concat(parts, ignore_index=True)
    return df["y_true"].values, df["y_proba"].values


def _roc_plot_style():
    """Same as plot_poster_rocs.plot_style() so full_dataset_roc matches roc_cabg.png."""
    return {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "0.3",
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
    }


def run_roc_plot():
    """1. ROC curve plot - Full Dataset. Same styling as plot_poster_rocs.py (roc_cabg.png)."""
    cnn = load_cnn_full()
    dxl = load_dxl_full()
    intelli = load_intellicardio_full()

    with plt.rc_context(_roc_plot_style()):
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        handles, labels = [], []

        # Random (drawn first, back layer)
        ln_random, = ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.5, label="Random", zorder=1)

        # DXL-XGB – dashed, thinner
        ln_dxl = None
        if dxl[0] is not None:
            fpr, tpr, _ = roc_curve(dxl[0], dxl[1])
            auroc_d = roc_auc_score(dxl[0], dxl[1])
            ln_dxl, = ax.plot(
                fpr, tpr,
                color="#CC6666",
                linewidth=1.5,
                linestyle="--",
                alpha=0.8,
                label=f"DXL-XGB (AUROC = {auroc_d:.2f})",
                zorder=5,
            )

        # IntelliCardio-XGB – dashed, thinner
        ln_intelli = None
        if intelli[0] is not None:
            fpr, tpr, _ = roc_curve(intelli[0], intelli[1])
            auroc_i = roc_auc_score(intelli[0], intelli[1])
            ln_intelli, = ax.plot(
                fpr, tpr,
                color="#99AA77",
                linewidth=1.5,
                linestyle="--",
                alpha=0.8,
                label=f"IntelliCardio-XGB (AUROC = {auroc_i:.2f})",
                zorder=5,
            )

        # CNN – thick solid with markers (same as roc_cabg)
        ln_cnn = None
        if cnn[0] is not None:
            fpr, tpr, _ = roc_curve(cnn[0], cnn[1])
            auroc_c = roc_auc_score(cnn[0], cnn[1])
            ln_cnn, = ax.plot(
                fpr, tpr,
                color="#0066CC",
                linewidth=4.5,
                linestyle="-",
                marker="s",
                markersize=5,
                markevery=max(1, len(fpr) // 10),
                label=f"CNN (AUROC = {auroc_c:.2f})",
                zorder=10,
            )

        # Legend order: CNN, DXL, IntelliCardio, Random
        if ln_cnn is not None:
            handles.append(ln_cnn)
            labels.append(ln_cnn.get_label())
        if ln_dxl is not None:
            handles.append(ln_dxl)
            labels.append(ln_dxl.get_label())
        if ln_intelli is not None:
            handles.append(ln_intelli)
            labels.append(ln_intelli.get_label())
        handles.append(ln_random)
        labels.append("Random")

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("False Positive Rate", fontsize=12, fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontsize=12, fontweight="bold")
        ax.set_title("Full Dataset", fontsize=14, fontweight="bold", pad=10)
        ax.legend(handles, labels, loc="lower right", fontsize=10, frameon=True, fancybox=True, shadow=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        out = OUT_DIR / "full_dataset_roc.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
    print(f"Saved: {out}")
    return cnn, dxl, intelli


def run_metrics_table(cnn, dxl, intelli):
    """2. Performance metrics table (Youden-optimal)."""
    rows = []
    for name, data in [
        ("CNN", cnn),
        ("DXL-XGB", dxl),
        ("IntelliCardio-XGB", intelli),
    ]:
        if data[0] is None:
            continue
        m = metrics_at_youden(data[0], data[1])
        rows.append({
            "Model": name,
            "Sensitivity": m["sensitivity"],
            "Specificity": m["specificity"],
            "PPV": m["ppv"],
            "NPV": m["npv"],
            "Brier Score": m["brier_score"],
            "AUROC (pooled)": m["auroc"],
        })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("Performance metrics (Full Dataset, Youden-optimal threshold)")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)
    # Copy-paste friendly
    for _, r in df.iterrows():
        print(f"{r['Model']}: Sens={r['Sensitivity']:.3f} Spec={r['Specificity']:.3f} PPV={r['PPV']:.3f} NPV={r['NPV']:.3f} Brier={r['Brier Score']:.3f} AUROC={r['AUROC (pooled)']:.3f}")
    out = OUT_DIR / "full_dataset_metrics.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")


def run_delong(cnn, dxl, intelli):
    """3. DeLong (paired) or bootstrap (unpaired). Logic and output match statistical_analysis/delong_test.py."""
    print("\n" + "=" * 70)
    print("DeLong's Test for AUROC Comparison (Full Dataset)")
    print("CNN vs DXL-XGB, CNN vs IntelliCardio-XGB")
    print("=" * 70)

    n_cnn = len(cnn[0]) if cnn[0] is not None else 0
    n_dxl = len(dxl[0]) if dxl[0] is not None else 0
    n_intelli = len(intelli[0]) if intelli[0] is not None else 0

    if n_cnn == 0:
        print("No CNN predictions; skipping.")
        return

    # Sample info (like delong_test.py run_delong_comparisons)
    print(f"\n  CNN predictions loaded: {n_cnn} samples")
    if n_cnn > 0:
        print(f"    Positive class: {np.sum(cnn[0] == 1)} ({100 * np.mean(cnn[0] == 1):.1f}%)")
    if dxl[0] is not None:
        print(f"  DXL-XGB predictions: {n_dxl} samples")
    if intelli[0] is not None:
        print(f"  IntelliCardio-XGB predictions: {n_intelli} samples")

    results = []

    def add_result(comparison: str, model_b: str, res: dict, n_a: int, n_b: int, method: str):
        sig_marker = " *" if res.get("significant", False) else ""
        print(f"\n  {comparison}:")
        print(f"    CNN AUROC:     {res['auc_a']:.4f}")
        print(f"    {model_b} AUROC: {res['auc_b']:.4f}")
        print(f"    ΔAUROC:        {res['delta_auc']:+.4f}")
        print(f"    Z-statistic:   {res['z_statistic']:.4f}")
        print(f"    P-value:       {res['p_value']:.4f}{sig_marker}")
        print(f"    Method:        {method}")
        results.append({
            "Comparison": comparison,
            "Model_A": "CNN",
            "Model_B": model_b,
            "AUROC_A": res["auc_a"],
            "AUROC_B": res["auc_b"],
            "Delta_AUROC": res["delta_auc"],
            "SE_Diff": res["se_diff"],
            "Z_statistic": res["z_statistic"],
            "P_value": res["p_value"],
            "Significant": res.get("significant", res["p_value"] < 0.05),
            "Method": method,
            "N_samples_A": n_a,
            "N_samples_B": n_b,
        })

    # CNN vs DXL-XGB (same logic as delong_test.run_delong_comparisons)
    if dxl[0] is None:
        print("\n  CNN vs DXL-XGB: no DXL predictions.")
    elif n_cnn == n_dxl:
        labels_match = np.array_equal(np.asarray(cnn[0]).flatten(), np.asarray(dxl[0]).flatten())
        if not labels_match:
            n_diff = np.sum(np.asarray(cnn[0]).flatten() != np.asarray(dxl[0]).flatten())
            print(f"\n  CNN vs DXL-XGB: Note: {n_diff}/{n_cnn} labels differ in position. Using DeLong test.")
        res = delong_test(cnn[0], cnn[1], dxl[1])
        add_result("CNN vs DXL-XGB", "DXL-XGB", res, n_cnn, n_dxl, "DeLong")
    else:
        print(f"\n  CNN vs DXL-XGB: Sample count mismatch: CNN={n_cnn}, DXL-XGB={n_dxl}. Using unpaired bootstrap comparison.")
        res = unpaired_auc_comparison(cnn[0], cnn[1], dxl[0], dxl[1], n_bootstrap=2000, seed=42)
        add_result("CNN vs DXL-XGB", "DXL-XGB", res, n_cnn, n_dxl, "Bootstrap")

    # CNN vs IntelliCardio-XGB
    if intelli[0] is None:
        print("\n  CNN vs IntelliCardio-XGB: no IntelliCardio predictions.")
    elif n_cnn == n_intelli:
        labels_match = np.array_equal(np.asarray(cnn[0]).flatten(), np.asarray(intelli[0]).flatten())
        if not labels_match:
            n_diff = np.sum(np.asarray(cnn[0]).flatten() != np.asarray(intelli[0]).flatten())
            print(f"\n  CNN vs IntelliCardio-XGB: Note: {n_diff}/{n_cnn} labels differ. Using DeLong test.")
        res = delong_test(cnn[0], cnn[1], intelli[1])
        add_result("CNN vs IntelliCardio-XGB", "IntelliCardio-XGB", res, n_cnn, n_intelli, "DeLong")
    else:
        print(f"\n  CNN vs IntelliCardio-XGB: Sample count mismatch: CNN={n_cnn}, IntelliCardio-XGB={n_intelli}. Using unpaired bootstrap comparison.")
        res = unpaired_auc_comparison(cnn[0], cnn[1], intelli[0], intelli[1], n_bootstrap=2000, seed=42)
        add_result("CNN vs IntelliCardio-XGB", "IntelliCardio-XGB", res, n_cnn, n_intelli, "Bootstrap")

    print("\n" + "=" * 70)
    if results:
        out_path = OUT_DIR / "full_dataset_delong_pvalues.csv"
        pd.DataFrame(results).to_csv(out_path, index=False)
        print(f"Results saved to: {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cnn = load_cnn_full()
    dxl = load_dxl_full()
    intelli = load_intellicardio_full()

    if cnn[0] is None:
        print("Warning: CNN (phase13 cv_all) not found.")
    if dxl[0] is None:
        print("Warning: DXL-XGB (pooled cabg+valve) not found.")
    if intelli[0] is None:
        print("Warning: IntelliCardio-XGB (pooled cabg+valve) not found.")

    run_roc_plot()
    cnn = load_cnn_full()
    dxl = load_dxl_full()
    intelli = load_intellicardio_full()
    run_metrics_table(cnn, dxl, intelli)
    run_delong(cnn, dxl, intelli)


if __name__ == "__main__":
    main()
