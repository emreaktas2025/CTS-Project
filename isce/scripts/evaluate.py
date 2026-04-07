"""
Post-hoc evaluation: reload trained checkpoints, reproduce folds,
compute bootstrap CIs, and generate publication-quality figures.

Usage (run from project root: cd isce):
    python scripts/evaluate.py --run_dir output/run_20260302_1200/cv_cabg
    python scripts/evaluate.py --run_dir output/phase11/run_xxx/cv_all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from src.dataset import POAFDataset, compute_age_stats, create_dataloader
from src.evaluation import (
    bootstrap_auc_ci,
    compute_metrics,
    plot_pr_curve,
    plot_roc_curve,
)
from src.model import POAFModel
from src.training import validate
from src.utils import get_device, set_seeds


def main():
    parser = argparse.ArgumentParser(description="Evaluate POAF model")
    parser.add_argument("--run_dir", type=str, required=True,
                        help="Path to cv_{cohort} directory with fold checkpoints")
    parser.add_argument("--cohort", type=str, default=None,
                        help="Cohort name (auto-detected from run_dir if not given)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        return

    # Load config from run
    config_path = run_dir / "config.json"
    if config_path.exists():
        cfg = Config()
        with open(config_path) as f:
            saved = json.load(f)
        print(f"Loaded config from {config_path}")
    else:
        cfg = Config()
        print("No saved config found, using defaults")

    # Detect cohort
    cohort = args.cohort
    if cohort is None:
        if "cabg" in run_dir.name:
            cohort = "cabg"
        elif "valve" in run_dir.name:
            cohort = "valve"
        elif "all" in run_dir.name:
            cohort = "all"
        else:
            print("Cannot detect cohort from run_dir name. Use --cohort.")
            return

    device = get_device()
    set_seeds(cfg.training.seed)

    # Load cohort data
    if cohort == "cabg":
        csv_path = str(cfg.paths.labels_cabg)
    elif cohort == "valve":
        csv_path = str(cfg.paths.labels_valve)
    else:
        csv_path = str(cfg.paths.labels_all)
    from scripts.train import load_cohort
    df = load_cohort(csv_path, str(cfg.paths.xml_dir))
    print(f"{cohort.upper()}: {len(df)} patients, POAF={df['label'].mean():.1%}")

    clinical = [
        {"gender": r.get("gender"), "age_at_surgery": r.get("age_at_surgery")}
        for _, r in df.iterrows()
    ]

    ids = df["patient_id"].values
    labels = df["label"].values
    skf = StratifiedKFold(n_splits=cfg.training.n_folds, shuffle=True,
                          random_state=cfg.training.seed)

    all_y_true, all_y_prob = [], []
    fold_results = []

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(ids, labels), 1):
        fold_dir = run_dir / f"fold_{fold_i}"
        checkpoint = fold_dir / "best.pt"
        if not checkpoint.exists():
            print(f"  Fold {fold_i}: checkpoint not found, skipping")
            continue

        print(f"\n  Evaluating fold {fold_i}...")
        set_seeds(cfg.training.seed + fold_i)

        val_ids = set(ids[val_idx])
        train_ids = set(ids[train_idx])
        train_df = df[df["patient_id"].isin(train_ids)]
        val_df = df[df["patient_id"].isin(val_ids)].copy()

        train_clin = [clinical[i] for i in train_df.index]
        val_clin = [clinical[i] for i in val_df.index]
        age_mean, age_std = compute_age_stats(train_clin)

        val_ds = POAFDataset(
            xml_paths=val_df["xml_path"].tolist(),
            labels=val_df["label"].tolist(),
            clinical=val_clin,
            target_samples=cfg.ecg.target_samples,
            target_sr=cfg.ecg.target_sr,
            augment=False,
            age_mean=age_mean,
            age_std=age_std,
        )
        val_loader = create_dataloader(val_ds, cfg.training.batch_size, is_train=False)

        mcfg = cfg.model
        model = POAFModel(
            stem_channels=mcfg.stem_channels,
            block_channels=mcfg.block_channels,
            kernel_sizes=mcfg.kernel_sizes,
            n_blocks_per_stage=mcfg.n_blocks_per_stage,
            dropout=mcfg.dropout,
            n_attention_heads=mcfg.n_attention_heads,
            attention_dropout=mcfg.attention_dropout,
            age_dim=mcfg.age_dim,
            sex_dim=mcfg.sex_dim,
            fusion_hidden=mcfg.fusion_hidden,
            fusion_dropout=mcfg.fusion_dropout,
        ).to(device)

        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )

        y_true, y_prob = validate(model, val_loader, device)
        metrics = compute_metrics(y_true, y_prob, bootstrap_ci=True)
        metrics["fold"] = fold_i

        print(
            f"  Fold {fold_i}: AUC={metrics['auc']:.4f} "
            f"[{metrics['auc_lower']:.4f}-{metrics['auc_upper']:.4f}] "
            f"AUPRC={metrics['auprc']:.4f} "
            f"Sens={metrics['sensitivity']:.3f} Spec={metrics['specificity']:.3f}"
        )

        fold_results.append(metrics)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if not fold_results:
        print("No folds evaluated.")
        return

    # Pooled evaluation with bootstrap CI
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)
    pooled = compute_metrics(all_y_true, all_y_prob, bootstrap_ci=True)

    print(f"\n{'=' * 60}")
    print(f"  {cohort.upper()} — POOLED RESULTS")
    print(f"{'=' * 60}")
    print(f"  AUC:  {pooled['auc']:.4f} [{pooled['auc_lower']:.4f}-{pooled['auc_upper']:.4f}]")
    print(f"  AUPRC: {pooled['auprc']:.4f}")
    print(f"  Sens:  {pooled['sensitivity']:.3f}")
    print(f"  Spec:  {pooled['specificity']:.3f}")
    print(f"  PPV:   {pooled['ppv']:.3f}")
    print(f"  NPV:   {pooled['npv']:.3f}")
    print(f"  F1:    {pooled['f1']:.3f}")

    aucs = [r["auc"] for r in fold_results]
    print(f"  Mean AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    # Save detailed results
    eval_dir = run_dir / "evaluation"
    eval_dir.mkdir(exist_ok=True)

    results = {
        "cohort": cohort,
        "pooled": pooled,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "per_fold": fold_results,
    }
    with open(eval_dir / "detailed_results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_roc_curve(
        all_y_true, all_y_prob, fold_results,
        title=f"{cohort.upper()} — ROC (Bootstrap CI)",
        save_path=str(eval_dir / "roc_bootstrap.png"),
    )
    plot_pr_curve(
        all_y_true, all_y_prob,
        title=f"{cohort.upper()} — Precision-Recall",
        save_path=str(eval_dir / "pr_curve.png"),
    )

    print(f"\n  Results saved to: {eval_dir}")


if __name__ == "__main__":
    main()
