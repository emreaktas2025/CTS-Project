#!/usr/bin/env python3
"""
POAF DXL Traditional ML Baseline Pipeline

Method 2 in three-method comparison:
- Method 1: CNN on raw ECG + demographics
- Method 2: Traditional ML on DXL features (this script)
- Method 3: Traditional ML on Nate algorithm features (future)

Usage:
  python run_dxl_baseline.py --cohort all
  python run_dxl_baseline.py --data-source cts_master --data data/CTS_Master_v7.csv --cohort cabg
  python run_dxl_baseline.py --data-source urmc_tripled --data data/URMC_CTS_TripledSamples --cohort all
  python run_dxl_baseline.py --cohort all --models xgb   # XGBoost only, both cohorts

Output (unified layout):
  {output_dir}/{cohort}/{model}/cv_results.json
  {output_dir}/summary.csv
  {output_dir}/run.log (if logging to file)

See NEW_DATA_HOW_IT_WORKS.md and ORIGINAL_PIPELINE_AND_REDO.md for data sources and pipeline details.
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from src.config import Config, DEFAULT_CTS_MASTER_PATH, DEFAULT_URMC_DATA_DIR
from src.pipeline import run_pipeline


def setup_logging(output_dir: str, to_file: bool = True) -> None:
    """Configure root logger: stdout + optional run.log under output_dir."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in root.handlers[:]:
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    if to_file and output_dir:
        log_path = Path(output_dir) / "run.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        root.addHandler(fh)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run POAF DXL Traditional ML Baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-source",
        type=str,
        choices=["cts_master", "urmc_tripled"],
        default="cts_master",
        help="Data source: cts_master (single CSV) or urmc_tripled (measurements + labels)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="",
        help="Path to CTS_Master CSV (cts_master) or directory with URMC CSVs (urmc_tripled)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Path to labels.csv (urmc_tripled only; default: data/processed/labels.csv)",
    )
    parser.add_argument(
        "--cohort",
        type=str,
        choices=["cabg", "valve", "all", "full"],
        default="all",
        help="Cohort to run: cabg, valve, all (cabg+valve separately), or full (all patients combined)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--no-run-subdir",
        action="store_true",
        help="Do not create a run subdir under output_dir (e.g. outputs/urmc_tripled)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        choices=["lr", "rf", "xgb"],
        default=None,
        help="Models to run (default: lr rf xgb). Use e.g. --models xgb for XGBoost only.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    if not args.data:
        args.data = DEFAULT_CTS_MASTER_PATH if args.data_source == "cts_master" else DEFAULT_URMC_DATA_DIR
    if args.data_source == "cts_master":
        # When cohort is full, use CTS file with more rows (CTS_Key/CTS_Number) so more cohort_all subjects match
        if args.cohort == "full":
            full_cts = script_dir.parent / "feature_selection" / "outputs" / "phase_05_fs" / "CTS_Master_v5.csv"
            if full_cts.exists():
                data_path = str(full_cts)
            else:
                full_cts = script_dir.parent / "feature_selection" / "outputs" / "phase_07_fs" / "CTS_Master_v7.csv"
                data_path = str(full_cts) if full_cts.exists() else str(script_dir / args.data)
        else:
            data_path = str(script_dir / args.data)
        data_dir = ""
        labels_path = ""
    else:
        data_path = ""
        data_dir = str(script_dir / args.data)
        labels_path = str(script_dir / args.labels) if args.labels else ""

    models = args.models if args.models is not None else ["lr", "rf", "xgb"]
    config = Config(
        data_source=args.data_source,
        data_path=data_path,
        data_dir=data_dir,
        labels_path=labels_path or "",
        output_dir=args.output_dir,
        cohort=args.cohort,
        seed=args.seed,
        use_run_subdir=not args.no_run_subdir,
        models=models,
    )
    config.resolve_paths(script_dir)

    if config.use_run_subdir:
        run_name = f"{config.data_source}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        config.output_dir = str(Path(config.output_dir) / run_name)

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(config.output_dir, to_file=True)

    logger = logging.getLogger(__name__)
    logger.info("POAF DXL Baseline Pipeline")
    logger.info("Timestamp: %s", datetime.now().isoformat())
    logger.info("Data source: %s", config.data_source)
    logger.info("Output dir: %s", config.output_dir)
    logger.info("Cohort: %s, seed: %s, models: %s", config.cohort, config.seed, config.models)

    run_pipeline(config)
    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
