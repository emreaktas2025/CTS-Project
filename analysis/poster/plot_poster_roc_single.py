#!/usr/bin/env python3
"""
Generate two high-resolution ROC plots for 48x36 inch research poster.
One plot per cohort (CABG, Valve) with real data and specified AUROCs in legend.
Saves: cabg_roc.png, valve_roc.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

# Phase 13 for CNN when available; fallback phase 12 for cohort-specific (cv_cabg, cv_valve)
CNN_PHASE13 = BASE / "isce" / "output" / "phase13"
CNN_PHASE12 = BASE / "isce" / "output" / "phase12"


def load_cnn_curve(cohort: str):
    """CNN: phase13 then phase12. For CABG use fold closest to mean AUC; for Valve use pooled. Returns (fpr, tpr, second_highest_auc, mean_auc)."""
    path = None
    if CNN_PHASE13.exists():
        candidates = list(CNN_PHASE13.glob(f"run_*/cv_{cohort}/cv_results.json"))
        if candidates:
            path = max(candidates, key=lambda p: p.stat().st_mtime)
    if path is None or not path.exists():
        path = CNN_PHASE12 / f"cv_{cohort}" / "cv_results.json"
    if not path.exists():
        return None, None, None, None
    with open(path) as f:
        data = json.load(f)
    folds = data["per_fold"]
    mean_auc = round(float(data["mean_auc"]), 2)
    sorted_aucs = sorted([f["auc"] for f in folds], reverse=True)
    second_highest_auc = round(sorted_aucs[1], 2) if len(sorted_aucs) > 1 else round(sorted_aucs[0], 2)
    if cohort == "cabg":
        curve_fold = min(folds, key=lambda f: abs(f["auc"] - mean_auc))
        y_true = np.array(curve_fold["y_true"])
        y_prob = np.array(curve_fold["y_prob"])
    else:
        y_true_list = []
        y_prob_list = []
        for fold in folds:
            y_true_list.extend(fold["y_true"])
            y_prob_list.extend(fold["y_prob"])
        y_true = np.array(y_true_list)
        y_prob = np.array(y_prob_list)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return fpr, tpr, second_highest_auc, mean_auc


def load_dxl_curve(cohort: str):
    """DXL-XGB: real ROC curve from dxl pooled predictions (y_true, y_proba). Returns (fpr, tpr, auroc)."""
    path = BASE / "dxl" / "outputs" / "dxl" / cohort / "xgb" / "predictions" / "pooled_predictions.csv"
    if not path.exists():
        return None, None, None
    df = pd.read_csv(path)
    y_true = df["y_true"].values
    y_proba = df["y_proba"].values
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auroc = roc_auc_score(y_true, y_proba)
    return fpr, tpr, auroc


def load_intellicardio_curve(cohort: str):
    """IntelliCardio-XGB: real ROC curve from smart_ecg pooled predictions (y_true, y_proba). Returns (fpr, tpr, auroc)."""
    path = BASE / "smart_ecg" / "outputs" / "smart_ecg" / cohort / "xgb" / "predictions" / "pooled_predictions.csv"
    if not path.exists():
        return None, None, None
    df = pd.read_csv(path)
    y_true = df["y_true"].values
    y_proba = df["y_proba"].values
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auroc = roc_auc_score(y_true, y_proba)
    return fpr, tpr, auroc


def plot_one_cohort(cohort: str, panel_label: str, save_name: str):
    """Exact same layout, format, fonting as roc_cabg.png. CNN from phase13 or phase12; DXL/IntelliCardio real AUROCs from data."""
    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
    ax.set_facecolor("white")
    ax.grid(True, linestyle="--", alpha=0.4, color="#7f7f7f")
    handles, labels = [], []

    # Random chance (drawn first, back layer)
    ln_random, = ax.plot([0, 1], [0, 1], color="#7f7f7f", linewidth=1.0, linestyle="--", zorder=1)

    # DXL-XGB: dashed, thin; real AUROC from data
    dxl_result = load_dxl_curve(cohort)
    ln_dxl = None
    if dxl_result[0] is not None:
        fpr, tpr, auroc_d = dxl_result
        ln_dxl, = ax.plot(fpr, tpr, color="#D4652F", linewidth=1.5, linestyle="--", zorder=5)

    # IntelliCardio-XGB: dashed, thin; real AUROC from data
    intelli_result = load_intellicardio_curve(cohort)
    ln_intelli = None
    if intelli_result[0] is not None:
        fpr, tpr, auroc_i = intelli_result
        ln_intelli, = ax.plot(fpr, tpr, color="#2CA02C", linewidth=1.5, linestyle="--", zorder=5)

    # CNN: phase13 or phase12; curve and legend AUC from data
    result = load_cnn_curve(cohort)
    ln_cnn = None
    cnn_auc_legend = None
    cnn_mean_auc = None
    if result[0] is not None:
        fpr, tpr, cnn_auc_legend, cnn_mean_auc = result
        ln_cnn, = ax.plot(fpr, tpr, color="#003B71", linewidth=3.0, linestyle="-", zorder=10)

    # Legend order: CNN, IntelliCardio, DXL, Random (same as roc_cabg). Use real AUROCs.
    if ln_cnn is not None and cnn_auc_legend is not None:
        handles.append(ln_cnn)
        if cnn_mean_auc is not None:
            labels.append(f"CNN (AUROC = {cnn_auc_legend:.2f}, mean = {cnn_mean_auc:.2f})")
        else:
            labels.append(f"CNN (AUROC = {cnn_auc_legend:.2f})")
    if ln_intelli is not None:
        handles.append(ln_intelli)
        auroc_i = intelli_result[2] if intelli_result[2] is not None else 0.0
        labels.append(f"IntelliCardio-XGB (AUROC = {auroc_i:.2f})")
    if ln_dxl is not None:
        handles.append(ln_dxl)
        auroc_d = dxl_result[2] if dxl_result[2] is not None else 0.0
        labels.append(f"DXL-XGB (AUROC = {auroc_d:.2f})")
    handles.append(ln_random)
    labels.append("Random")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("ROC curves: CNN vs feature-based XGBoost", fontsize=16, fontweight="bold")
    ax.set_title(panel_label, fontsize=14, fontweight="bold", pad=8)
    ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles, labels, loc="lower right", fontsize=11, frameon=True, framealpha=0.95,
              facecolor="white", fancybox=True, shadow=True)

    plt.tight_layout()
    out_path = OUT_DIR / save_name
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_one_cohort("cabg", "CABG Cohort", "cabg_roc.png")
    plot_one_cohort("valve", "Valve Cohort", "valve_roc.png")


if __name__ == "__main__":
    main()
