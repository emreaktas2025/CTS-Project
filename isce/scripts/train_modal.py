"""
POAF Pipeline: Modal cloud GPU training.

Imports the same src/ modules used locally, runs on A10G GPU via Modal.

Usage (run from project root: cd isce):
    modal run scripts/train_modal.py                 # single seed, cohort mode
    modal run scripts/train_modal.py --cohort cabg --epochs 50
    modal run scripts/train_modal.py --cohort all    # entire dataset → phase11
    modal run scripts/train_modal.py --repeat
    modal run scripts/train_modal.py --mode timewindow
"""
import modal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Modal app setup
app = modal.App("poaf-isce-pipeline")

vol = modal.Volume.from_name("poaf-data", create_if_missing=True)

# Build image with local source baked in
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "torchaudio",
        "numpy", "pandas", "scikit-learn",
        "scipy", "matplotlib", "seaborn", "tqdm",
        "openpyxl",
    )
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(PROJECT_ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_file(str(PROJECT_ROOT / "config.py"), remote_path="/app/config.py")
)

VOLUME_PATH = "/data"


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={VOLUME_PATH: vol},
)
def train_remote(
    cohort: str = "both", epochs: int = None, lr: float = None,
    repeat: bool = False, mode: str = "cohort",
):
    """Run training on Modal GPU."""
    import os
    import sys

    import numpy as np

    sys.path.insert(0, "/app")

    # Debug: discover volume layout
    print("=== Volume layout ===")
    for entry in sorted(os.listdir(VOLUME_PATH)):
        full = os.path.join(VOLUME_PATH, entry)
        if os.path.isdir(full):
            print(f"  {entry}/")
            for sub in sorted(os.listdir(full))[:10]:
                subfull = os.path.join(full, sub)
                tag = "/" if os.path.isdir(subfull) else ""
                print(f"    {sub}{tag}")
        else:
            print(f"  {entry}")

    from config import Config
    from src.utils import get_device, set_seeds, setup_logging

    cfg = Config()

    # Override paths for Modal volume
    if os.path.exists(os.path.join(VOLUME_PATH, "data", "processed")):
        data_root = Path(VOLUME_PATH) / "data"
    elif os.path.exists(os.path.join(VOLUME_PATH, "processed")):
        data_root = Path(VOLUME_PATH)
    else:
        import subprocess
        result = subprocess.run(
            ["find", VOLUME_PATH, "-name", "labels_cabg_only.csv", "-maxdepth", 5],
            capture_output=True, text=True
        )
        print(f"Find result: {result.stdout.strip()}")
        found = result.stdout.strip().split("\n")[0] if result.stdout.strip() else ""
        if found:
            data_root = Path(found).parent.parent
        else:
            raise FileNotFoundError(
                f"Cannot find labels_cabg_only.csv anywhere under {VOLUME_PATH}. "
                "Upload data to the Modal volume first."
            )

    print(f"Detected data root: {data_root}")
    cfg.paths.xml_dir = data_root / "raw" / "xml_deidentified"
    cfg.paths.labels_cabg = data_root / "processed" / "labels_cabg_only.csv"
    cfg.paths.labels_valve = data_root / "processed" / "labels_valve_only.csv"
    cfg.paths.labels_all = data_root / "processed" / "cohort_all.csv"

    # Set output dir based on mode and cohort
    if mode == "timewindow":
        cfg.paths.output_dir = Path(VOLUME_PATH) / "output" / "phase9_timewindow"
    elif cohort == "all":
        cfg.paths.output_dir = Path(VOLUME_PATH) / "output" / "phase13"
    else:
        cfg.paths.output_dir = Path(VOLUME_PATH) / "output"

    print(f"Labels CABG exists: {cfg.paths.labels_cabg.exists()}")
    print(f"Labels Valve exists: {cfg.paths.labels_valve.exists()}")
    print(f"Labels All exists: {cfg.paths.labels_all.exists()}")
    print(f"XML dir exists: {cfg.paths.xml_dir.exists()}")

    if epochs is not None:
        cfg.training.epochs = epochs
    if lr is not None:
        cfg.training.lr = lr

    seeds = cfg.training.cv_seeds if repeat else [cfg.training.seed]

    cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.paths.output_dir)

    device = get_device()

    results = {}

    if mode == "timewindow":
        from scripts.train import TIME_WINDOWS, run_cv_timewindow

        for tw in TIME_WINDOWS:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"  TIME WINDOW: {tw} — seeds: {seeds}")
            logger.info(f"{'=' * 60}")

            seed_results = []
            for seed in seeds:
                logger.info(f"\n--- Seed {seed} ---")
                set_seeds(seed)
                r = run_cv_timewindow(tw, cfg, device, logger, seed=seed)
                seed_results.append(r)
                logger.info(f"  Seed {seed}: pooled AUC = {r['pooled']['auc']:.4f}")

            seed_aucs = [r["pooled"]["auc"] for r in seed_results]
            results[tw] = {
                "per_seed": seed_results,
                "seed_aucs": seed_aucs,
                "mean_auc": float(np.mean(seed_aucs)),
                "std_auc": float(np.std(seed_aucs)),
                "pooled": seed_results[0]["pooled"],
            }

        logger.info(f"\n{'=' * 60}")
        logger.info("  FINAL RESULTS — TIME WINDOW ANALYSIS")
        logger.info(f"{'=' * 60}")
        for tw, r in results.items():
            if len(seeds) > 1:
                logger.info(
                    f"  {tw}: mean AUC = {r['mean_auc']:.4f} ± {r['std_auc']:.4f} "
                    f"(seeds: {[f'{a:.4f}' for a in r['seed_aucs']]})"
                )
            else:
                p = r["pooled"]
                logger.info(
                    f"  {tw}: AUC={p['auc']:.4f} [{p['auc_lower']:.4f}-{p['auc_upper']:.4f}]"
                )
    else:
        from scripts.train import run_cv

        if cohort == "both":
            cohorts = ["cabg", "valve"]
        elif cohort == "all":
            cohorts = ["all"]
        else:
            cohorts = [cohort]

        for c in cohorts:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"  {c.upper()} COHORT — seeds: {seeds}")
            logger.info(f"{'=' * 60}")

            seed_results = []
            for seed in seeds:
                logger.info(f"\n--- Seed {seed} ---")
                set_seeds(seed)
                r = run_cv(c, cfg, device, logger, seed=seed)
                seed_results.append(r)
                logger.info(f"  Seed {seed}: pooled AUC = {r['pooled']['auc']:.4f}")

            seed_aucs = [r["pooled"]["auc"] for r in seed_results]
            results[c] = {
                "per_seed": seed_results,
                "seed_aucs": seed_aucs,
                "mean_auc": float(np.mean(seed_aucs)),
                "std_auc": float(np.std(seed_aucs)),
                "pooled": seed_results[0]["pooled"],
            }

        logger.info(f"\n{'=' * 60}")
        logger.info("  FINAL RESULTS")
        logger.info(f"{'=' * 60}")
        for c, r in results.items():
            if len(seeds) > 1:
                logger.info(
                    f"  {c.upper()}: mean AUC = {r['mean_auc']:.4f} ± {r['std_auc']:.4f} "
                    f"(seeds: {[f'{a:.4f}' for a in r['seed_aucs']]})"
                )
            else:
                p = r["pooled"]
                logger.info(
                    f"  {c.upper()}: AUC={p['auc']:.4f} [{p['auc_lower']:.4f}-{p['auc_upper']:.4f}]"
                )

    vol.commit()
    logger.info("Done! Results saved to Modal volume.")

    return results


@app.local_entrypoint()
def main(
    cohort: str = "both",
    epochs: int = None,
    lr: float = None,
    repeat: bool = False,
    mode: str = "cohort",
):
    result = train_remote.remote(
        cohort=cohort, epochs=epochs, lr=lr, repeat=repeat, mode=mode,
    )
    print("\nResults returned from Modal:")
    for c, r in result.items():
        if "seed_aucs" in r and len(r["seed_aucs"]) > 1:
            print(
                f"  {c}: mean AUC = {r['mean_auc']:.4f} ± {r['std_auc']:.4f} "
                f"(seeds: {[f'{a:.4f}' for a in r['seed_aucs']]})"
            )
        else:
            p = r["pooled"]
            print(f"  {c}: AUC={p['auc']:.4f} [{p['auc_lower']:.4f}-{p['auc_upper']:.4f}]")
