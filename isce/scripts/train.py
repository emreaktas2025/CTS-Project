"""
POAF Pipeline: ECG + Age + Sex → POAF Prediction.
5-fold stratified cross-validation for CABG, Valve, or entire dataset (all).

Usage (run from project root: cd isce):
    python scripts/train.py                           # both cohorts (CABG + Valve)
    python scripts/train.py --cohort cabg              # CABG only
    python scripts/train.py --cohort valve             # Valve only
    python scripts/train.py --cohort all               # entire dataset → output/phase11
    python scripts/train.py --lr 3e-4 --epochs 50      # override hyperparams
"""
import argparse
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from src.dataset import POAFDataset, compute_age_stats, create_dataloader
from src.evaluation import generate_cv_summary
from src.training import train_fold
from src.utils import get_device, save_config, set_seeds, setup_logging


def load_cohort(csv_path: str, xml_dir: str) -> pd.DataFrame:
    """
    Load cohort CSV, resolve XML paths to existing files.

    Returns DataFrame with: patient_id, xml_path, label, gender, age_at_surgery.
    """
    df = pd.read_csv(csv_path)

    # Ensure required columns
    for col in ["gender", "age_at_surgery"]:
        if col not in df.columns:
            df[col] = None
    if "patient_id" not in df.columns:
        df["patient_id"] = df["xml_path"].apply(lambda x: os.path.basename(str(x)))

    # Build lookup of available XMLs
    available = {}
    if os.path.exists(xml_dir):
        available = {f: os.path.join(xml_dir, f) for f in os.listdir(xml_dir) if f.endswith(".xml")}

    # Resolve paths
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

    # Keep only rows with existing XML files
    cols = ["patient_id", "label", "xml_path"] + [
        c for c in ["gender", "age_at_surgery"] if c in df.columns
    ]
    df = df[cols].copy()
    ok = df["xml_path"].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
    df = df[ok].copy()
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    return df


def load_cohort_timewindow(csv_path: str, xml_dir: str, time_col: str) -> pd.DataFrame:
    """
    Load cohort_all.csv, filter to patients with ECG in the given time window,
    and use the existing 'label' column as the binary POAF target.

    Returns DataFrame with: patient_id, xml_path, label, gender, age_at_surgery.
    """
    df = pd.read_csv(csv_path)

    # Filter to patients in this time window
    df[time_col] = df[time_col].astype(str).str.strip().str.lower() == "true"
    df = df[df[time_col]].copy()

    # Ensure required columns
    for col in ["gender", "age_at_surgery"]:
        if col not in df.columns:
            df[col] = None
    if "patient_id" not in df.columns:
        df["patient_id"] = df["xml_path"].apply(lambda x: os.path.basename(str(x)))

    # Build lookup of available XMLs
    available = {}
    if os.path.exists(xml_dir):
        available = {f: os.path.join(xml_dir, f) for f in os.listdir(xml_dir) if f.endswith(".xml")}

    # Resolve paths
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

    # Keep only rows with existing XML files
    cols = ["patient_id", "label", "xml_path"] + [
        c for c in ["gender", "age_at_surgery"] if c in df.columns
    ]
    df = df[cols].copy()
    ok = df["xml_path"].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
    df = df[ok].copy()
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    return df


def run_cv_timewindow(time_col: str, cfg: Config, device, logger, seed: int = 42) -> dict:
    """Run 5-fold stratified CV for a time-window subset of cohort_all."""
    csv_path = str(cfg.paths.labels_all)
    xml_dir = str(cfg.paths.xml_dir)

    df = load_cohort_timewindow(csv_path, xml_dir, time_col)
    logger.info(f"{time_col}: {len(df)} patients, POAF={df['label'].mean():.1%}")

    clinical = [
        {"gender": r.get("gender"), "age_at_surgery": r.get("age_at_surgery")}
        for _, r in df.iterrows()
    ]

    ids = df["patient_id"].values
    labels = df["label"].values
    skf = StratifiedKFold(n_splits=cfg.training.n_folds, shuffle=True,
                          random_state=seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv_dir = cfg.paths.output_dir / f"run_{timestamp}_s{seed}" / f"cv_{time_col}"
    cv_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, cv_dir / "config.json")

    aug_params = {
        "noise_std": cfg.augment.noise_std,
        "noise_prob": cfg.augment.noise_prob,
        "scale_range": cfg.augment.scale_range,
        "scale_prob": cfg.augment.scale_prob,
        "shift_max": cfg.augment.shift_max,
        "shift_prob": cfg.augment.shift_prob,
        "lead_dropout_prob": cfg.augment.lead_dropout_prob,
        "cutout_prob": cfg.augment.cutout_prob,
        "cutout_max_len": cfg.augment.cutout_max_len,
    }

    fold_results = []
    all_y_true, all_y_prob = [], []

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(ids, labels), 1):
        logger.info(f"\n{'─' * 50}\n  Fold {fold_i}/{cfg.training.n_folds}\n{'─' * 50}")

        set_seeds(seed + fold_i)

        train_ids = set(ids[train_idx])
        val_ids = set(ids[val_idx])
        train_df = df[df["patient_id"].isin(train_ids)].copy()
        val_df = df[df["patient_id"].isin(val_ids)].copy()

        train_clin = [clinical[i] for i in train_df.index]
        val_clin = [clinical[i] for i in val_df.index]

        age_mean, age_std = compute_age_stats(train_clin)

        train_ds = POAFDataset(
            xml_paths=train_df["xml_path"].tolist(),
            labels=train_df["label"].tolist(),
            clinical=train_clin,
            target_samples=cfg.ecg.target_samples,
            target_sr=cfg.ecg.target_sr,
            augment=True,
            augment_params=aug_params,
            age_mean=age_mean,
            age_std=age_std,
        )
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

        train_loader = create_dataloader(
            train_ds, cfg.training.batch_size, is_train=True,
            num_workers=cfg.training.num_workers,
        )
        val_loader = create_dataloader(
            val_ds, cfg.training.batch_size, is_train=False,
            num_workers=cfg.training.num_workers,
        )

        result = train_fold(fold_i, train_loader, val_loader, cfg, device, cv_dir)
        fold_results.append(result)
        all_y_true.extend(result["y_true"])
        all_y_prob.extend(result["y_prob"])

    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)
    summary = generate_cv_summary(fold_results, all_y_true, all_y_prob, time_col, cv_dir)

    return summary


def run_cv(cohort: str, cfg: Config, device, logger, seed: int = 42) -> dict:
    """Run 5-fold stratified CV for one cohort with a given seed."""
    if cohort == "cabg":
        csv_path = str(cfg.paths.labels_cabg)
    elif cohort == "valve":
        csv_path = str(cfg.paths.labels_valve)
    else:
        csv_path = str(cfg.paths.labels_all)
    xml_dir = str(cfg.paths.xml_dir)

    df = load_cohort(csv_path, xml_dir)
    logger.info(f"{cohort.upper()}: {len(df)} patients, POAF={df['label'].mean():.1%}")

    # Clinical records
    clinical = [
        {"gender": r.get("gender"), "age_at_surgery": r.get("age_at_surgery")}
        for _, r in df.iterrows()
    ]

    ids = df["patient_id"].values
    labels = df["label"].values
    skf = StratifiedKFold(n_splits=cfg.training.n_folds, shuffle=True,
                          random_state=seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv_dir = cfg.paths.output_dir / f"run_{timestamp}_s{seed}" / f"cv_{cohort}"
    cv_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, cv_dir / "config.json")

    # Augmentation params from config
    aug_params = {
        "noise_std": cfg.augment.noise_std,
        "noise_prob": cfg.augment.noise_prob,
        "scale_range": cfg.augment.scale_range,
        "scale_prob": cfg.augment.scale_prob,
        "shift_max": cfg.augment.shift_max,
        "shift_prob": cfg.augment.shift_prob,
        "lead_dropout_prob": cfg.augment.lead_dropout_prob,
        "cutout_prob": cfg.augment.cutout_prob,
        "cutout_max_len": cfg.augment.cutout_max_len,
    }

    fold_results = []
    all_y_true, all_y_prob = [], []

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(ids, labels), 1):
        logger.info(f"\n{'─' * 50}\n  Fold {fold_i}/{cfg.training.n_folds}\n{'─' * 50}")

        set_seeds(seed + fold_i)

        train_ids = set(ids[train_idx])
        val_ids = set(ids[val_idx])
        train_df = df[df["patient_id"].isin(train_ids)].copy()
        val_df = df[df["patient_id"].isin(val_ids)].copy()

        train_clin = [clinical[i] for i in train_df.index]
        val_clin = [clinical[i] for i in val_df.index]

        # Compute age stats from train set only
        age_mean, age_std = compute_age_stats(train_clin)

        train_ds = POAFDataset(
            xml_paths=train_df["xml_path"].tolist(),
            labels=train_df["label"].tolist(),
            clinical=train_clin,
            target_samples=cfg.ecg.target_samples,
            target_sr=cfg.ecg.target_sr,
            augment=True,
            augment_params=aug_params,
            age_mean=age_mean,
            age_std=age_std,
        )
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

        train_loader = create_dataloader(
            train_ds, cfg.training.batch_size, is_train=True,
            num_workers=cfg.training.num_workers,
        )
        val_loader = create_dataloader(
            val_ds, cfg.training.batch_size, is_train=False,
            num_workers=cfg.training.num_workers,
        )

        result = train_fold(fold_i, train_loader, val_loader, cfg, device, cv_dir)
        fold_results.append(result)
        all_y_true.extend(result["y_true"])
        all_y_prob.extend(result["y_prob"])

    # Generate CV summary
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)
    summary = generate_cv_summary(fold_results, all_y_true, all_y_prob, cohort, cv_dir)

    return summary


TIME_WINDOWS = ["In_lt48hr", "In_lt7days", "In_lt14days", "In_lt30days"]


def main():
    parser = argparse.ArgumentParser(description="Train POAF prediction model")
    parser.add_argument("--mode", choices=["cohort", "timewindow"], default="cohort",
                        help="'cohort' for CABG/Valve split, 'timewindow' for time-window analysis")
    parser.add_argument("--cohort", choices=["cabg", "valve", "both", "all"], default="both",
                        help="Cohort to train: cabg, valve, both (cabg+valve), or all (entire dataset → phase11)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Single seed override (default: use cfg.training.seed)")
    parser.add_argument("--n_folds", type=int, default=None)
    parser.add_argument("--repeat", action="store_true",
                        help="Run repeated k-fold with all cv_seeds (3 seeds)")
    args = parser.parse_args()

    cfg = Config()

    # Override from CLI
    if args.lr is not None:
        cfg.training.lr = args.lr
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.n_folds is not None:
        cfg.training.n_folds = args.n_folds

    # Determine seeds to run
    if args.seed is not None:
        seeds = [args.seed]
    elif args.repeat:
        seeds = cfg.training.cv_seeds
    else:
        seeds = [cfg.training.seed]

    cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.paths.output_dir)

    device = get_device()

    if args.mode == "timewindow":
        all_results = {}
        for tw in TIME_WINDOWS:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"  TIME WINDOW: {tw} — seeds: {seeds}")
            logger.info(f"{'=' * 60}")

            seed_results = []
            for seed in seeds:
                logger.info(f"\n--- Seed {seed} ---")
                set_seeds(seed)
                result = run_cv_timewindow(tw, cfg, device, logger, seed=seed)
                seed_results.append(result)
                logger.info(f"  Seed {seed}: pooled AUC = {result['pooled']['auc']:.4f}")

            seed_aucs = [r["pooled"]["auc"] for r in seed_results]
            all_results[tw] = {
                "per_seed": seed_results,
                "seed_aucs": seed_aucs,
                "mean_auc": float(np.mean(seed_aucs)),
                "std_auc": float(np.std(seed_aucs)),
                "pooled": seed_results[0]["pooled"],
            }

        # Final report
        logger.info(f"\n{'=' * 60}")
        logger.info("  FINAL RESULTS — TIME WINDOW ANALYSIS")
        logger.info(f"{'=' * 60}")
        for tw, result in all_results.items():
            if len(seeds) > 1:
                logger.info(
                    f"  {tw}: mean AUC = {result['mean_auc']:.4f} "
                    f"± {result['std_auc']:.4f} "
                    f"(seeds: {[f'{a:.4f}' for a in result['seed_aucs']]})"
                )
            else:
                p = result["pooled"]
                logger.info(
                    f"  {tw}: AUC={p['auc']:.4f} "
                    f"[{p['auc_lower']:.4f}-{p['auc_upper']:.4f}]"
                )
    else:
        if args.cohort == "both":
            cohorts = ["cabg", "valve"]
        elif args.cohort == "all":
            cohorts = ["all"]
        else:
            cohorts = [args.cohort]
        all_results = {}
        base_output = cfg.paths.output_dir

        for cohort in cohorts:
            cfg.paths.output_dir = base_output / "phase13" if cohort == "all" else base_output
            cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"\n{'=' * 60}")
            logger.info(f"  {cohort.upper()} COHORT — seeds: {seeds}")
            logger.info(f"{'=' * 60}")

            seed_results = []
            for seed in seeds:
                logger.info(f"\n--- Seed {seed} ---")
                set_seeds(seed)
                result = run_cv(cohort, cfg, device, logger, seed=seed)
                seed_results.append(result)
                logger.info(f"  Seed {seed}: pooled AUC = {result['pooled']['auc']:.4f}")

            seed_aucs = [r["pooled"]["auc"] for r in seed_results]
            all_results[cohort] = {
                "per_seed": seed_results,
                "seed_aucs": seed_aucs,
                "mean_auc": float(np.mean(seed_aucs)),
                "std_auc": float(np.std(seed_aucs)),
                "pooled": seed_results[0]["pooled"],
            }

        # Final report
        logger.info(f"\n{'=' * 60}")
        logger.info("  FINAL RESULTS")
        logger.info(f"{'=' * 60}")
        for cohort, result in all_results.items():
            if len(seeds) > 1:
                logger.info(
                    f"  {cohort.upper()}: mean AUC = {result['mean_auc']:.4f} "
                    f"± {result['std_auc']:.4f} "
                    f"(seeds: {[f'{a:.4f}' for a in result['seed_aucs']]})"
                )
            else:
                p = result["pooled"]
                logger.info(
                    f"  {cohort.upper()}: AUC={p['auc']:.4f} "
                    f"[{p['auc_lower']:.4f}-{p['auc_upper']:.4f}]"
                )


if __name__ == "__main__":
    main()
