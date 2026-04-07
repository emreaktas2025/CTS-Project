"""
Run the full 18-phase Feature Selection Pipeline in order.
Outputs go to outputs/; replication report to outputs/replication_report.md.
"""
import sys
import warnings
from pathlib import Path

# Suppress noisy sklearn/numpy warnings so phase progress is visible
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", message=".*Features .* are constant.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Mean of empty slice.*", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*", category=RuntimeWarning)

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from scripts import data_discovery
from scripts.phase_01_integrate import run_phase_01
from scripts.phase_02_age_temporal import run_phase_02
from scripts.phase_03_audit_clinical import run_phase_03
from scripts.phase_04_encode_target import run_phase_04
from scripts.phase_05_harmonize_clinical import run_phase_05
from scripts.phase_06_preop_exclude_arrhythmia import run_phase_06
from scripts.phase_07_cohort_flags import run_phase_07
from scripts.phase_08_views import run_phase_08
from scripts.phase_09_splits import run_phase_09
from scripts.phase_10_low_variance import run_phase_10
from scripts.phase_11_correlation_encode import run_phase_11
from scripts.phase_12_univariate_mrmr import run_phase_12
from scripts.phase_13_l1_stability import run_phase_13
from scripts.phase_14_lightgbm import run_phase_14
from scripts.phase_15_bootstrap_robustness import run_phase_15
from scripts.phase_16_final_selection import run_phase_16
from scripts.phase_17_nested_cv import run_phase_17
from scripts.phase_18_benchmark import run_phase_18


def write_replication_report():
    out_dir = config.OUTPUTS_DIR
    lines = [
        "# Feature Selection Pipeline: Replication Report\n\n",
        "## Summary\n",
        "This report summarizes the replication of the 18-phase feature selection and model evaluation pipeline on the URMC_CTS_TripledSamples dataset (Global, CABG, Valve cohorts).\n\n",
    ]
    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        p15 = out_dir / "phase_15_fs" / cohort_name
        p16 = out_dir / "phase_16_fs" / cohort_name
        p17 = out_dir / "phase_17_fs" / cohort_name / "nested_cv_leaderboard.csv"
        p18 = out_dir / "phase_18_fs" / cohort_name / "test_benchmark.csv"
        lines.append(f"## Cohort: {cohort_name}\n\n")
        if p15.exists():
            lines.append("### Phase 15: Robustness\n")
            for view in view_list:
                f = p15 / f"{view}_evidence_robust.csv"
                if f.exists():
                    df = __import__("pandas").read_csv(f)
                    n_robust = (df["robust"] == 1).sum()
                    lines.append(f"- {view}: {n_robust} robust features\n")
        if p16.exists():
            lines.append("\n### Phase 16: Final feature counts\n")
            for view in view_list:
                he = p16 / f"{view}_high_evidence.txt"
                if he.exists():
                    n = len(he.read_text().strip().splitlines())
                    lines.append(f"- {view} High-Evidence: {n} features\n")
        if p17.exists():
            lines.append("\n### Phase 17: Nested CV leaderboard\n")
            df = __import__("pandas").read_csv(p17)
            lines.append(df.to_string() + "\n\n")
        if p18.exists():
            lines.append("### Phase 18: Test set benchmark\n")
            df = __import__("pandas").read_csv(p18)
            lines.append(df.to_string() + "\n\n")
    lines.append("## Limitations\n")
    lines.append("- Thresholds and quantiles may need tuning for this dataset size.\n")
    report_path = out_dir / "replication_report.md"
    report_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    return report_path


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Data discovery...")
    data_discovery.main()
    print("Phase 1...")
    run_phase_01()
    print("Phase 2...")
    run_phase_02()
    print("Phase 3...")
    run_phase_03()
    print("Phase 4...")
    run_phase_04()
    print("Phase 5...")
    run_phase_05()
    print("Phase 6...")
    run_phase_06()
    print("Phase 7...")
    run_phase_07()
    print("Phase 8...")
    run_phase_08()
    print("Phase 9...")
    run_phase_09()
    print("Phase 10...")
    run_phase_10()
    print("Phase 11...")
    run_phase_11()
    print("Phase 12...")
    run_phase_12()
    print("Phase 13...")
    run_phase_13()
    print("Phase 14...")
    run_phase_14()
    print("Phase 15...")
    run_phase_15()
    print("Phase 16...")
    run_phase_16()
    print("Phase 17...")
    run_phase_17()
    print("Phase 18...")
    run_phase_18()
    print("Writing replication report...")
    write_replication_report()
    print("Done.")


if __name__ == "__main__":
    main()
