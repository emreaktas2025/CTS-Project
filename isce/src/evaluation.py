"""
Evaluation metrics and visualization for POAF prediction.

Provides bootstrap confidence intervals, Youden's J threshold,
and publication-quality ROC/PR curves.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap 95% CI for AUC-ROC.

    Returns: (auc, lower_ci, upper_ci)
    """
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))

    if not aucs:
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
        return auc, auc, auc

    alpha = (1 - confidence) / 2
    lower = np.percentile(aucs, 100 * alpha)
    upper = np.percentile(aucs, 100 * (1 - alpha))
    auc = roc_auc_score(y_true, y_prob)
    return float(auc), float(lower), float(upper)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bootstrap_ci: bool = True,
) -> Dict[str, float]:
    """
    Compute evaluation metrics at Youden's J optimal threshold.

    Returns dict with: auc, auc_lower, auc_upper, auprc,
    sensitivity, specificity, ppv, npv, f1, threshold, brier.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0, 1)

    # Brier score: mean squared error of predicted probabilities (lower is better)
    brier = float(np.mean((y_true - y_prob) ** 2))

    if len(np.unique(y_true)) < 2:
        return {
            "auc": 0.5,
            "auprc": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "brier": brier,
        }

    # AUC
    if bootstrap_ci:
        auc, auc_lo, auc_hi = bootstrap_auc_ci(y_true, y_prob)
    else:
        auc = roc_auc_score(y_true, y_prob)
        auc_lo = auc_hi = auc

    # AUPRC
    auprc = average_precision_score(y_true, y_prob)

    # Youden's J threshold
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    threshold = thresholds[best_idx]

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) > 0 else 0.0
    else:
        sens = spec = ppv = npv = f1 = 0.0

    return {
        "auc": float(auc),
        "auc_lower": float(auc_lo),
        "auc_upper": float(auc_hi),
        "auprc": float(auprc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "threshold": float(threshold),
        "brier": brier,
    }


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold_results: Optional[List[Dict]] = None,
    title: str = "ROC Curve",
    save_path: Optional[str] = None,
) -> None:
    """Plot ROC curve with optional per-fold AUC annotations."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, "b-", lw=2, label=f"Pooled AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)

    if fold_results:
        for i, r in enumerate(fold_results):
            ax.text(0.55, 0.35 - i * 0.05,
                    f"Fold {r.get('fold', i+1)}: AUC = {r['auc']:.3f}",
                    fontsize=9, transform=ax.transAxes)

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "Precision-Recall Curve",
    save_path: Optional[str] = None,
) -> None:
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, "b-", lw=2, label=f"AUPRC = {auprc:.3f}")

    prevalence = y_true.mean()
    ax.axhline(y=prevalence, color="k", linestyle="--", lw=1, label=f"Prevalence = {prevalence:.3f}")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_cv_summary(
    fold_results: List[Dict],
    all_y_true: np.ndarray,
    all_y_prob: np.ndarray,
    cohort: str,
    output_dir: Path,
) -> Dict:
    """
    Aggregate CV results: pooled AUC, per-fold stats, plots.

    Saves cv_results.json, pooled_roc.png, pooled_pr.png.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    pooled_metrics = compute_metrics(all_y_true, all_y_prob, bootstrap_ci=True)
    aucs = [r["auc"] for r in fold_results]
    briers = [r["brier"] for r in fold_results if "brier" in r]

    summary = {
        "cohort": cohort,
        "n_folds": len(fold_results),
        "pooled": pooled_metrics,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "per_fold": fold_results,
    }
    if briers:
        summary["mean_brier"] = float(np.mean(briers))
        summary["std_brier"] = float(np.std(briers))

    with open(output_dir / "cv_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_roc_curve(
        all_y_true, all_y_prob, fold_results,
        title=f"{cohort.upper()} — Pooled ROC",
        save_path=str(output_dir / "pooled_roc.png"),
    )
    plot_pr_curve(
        all_y_true, all_y_prob,
        title=f"{cohort.upper()} — Pooled PR",
        save_path=str(output_dir / "pooled_pr.png"),
    )

    logger.info(
        f"{cohort.upper()}: pooled AUC={pooled_metrics['auc']:.4f} "
        f"[{pooled_metrics['auc_lower']:.4f}-{pooled_metrics['auc_upper']:.4f}] "
        f"mean={np.mean(aucs):.4f}±{np.std(aucs):.4f}"
    )

    return summary
