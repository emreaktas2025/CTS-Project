"""
XML Audit: Check parsing quality for all ECGs in both cohorts.

For each patient, calls parse_philips_xml() and reports:
  - Parser tier used (repbeat / mainwaveform / rhythmdata / error)
  - Complete parse failures (zero-filled arrays)
  - Number of all-zero leads
  - Sampling rate and sample count
  - Whether failures are biased toward POAF+ or POAF-

Saves per-patient audit CSVs and prints a summary table.

Usage:
    cd isce
    python -m scripts.xml_audit
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from tqdm import tqdm

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg
from src.xml_parser import parse_philips_xml


def load_cohort(csv_path: str, xml_dir: str) -> pd.DataFrame:
    """Load cohort CSV and resolve XML paths to existing files."""
    df = pd.read_csv(csv_path)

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

    if "patient_id" not in df.columns:
        df["patient_id"] = df["xml_path"].apply(lambda x: os.path.basename(str(x)))

    ok = df["xml_path"].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
    df = df[ok].copy()
    df = df.drop_duplicates(subset=["patient_id"], keep="first")
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    return df


def audit_cohort(df: pd.DataFrame, cohort_name: str) -> pd.DataFrame:
    """
    Audit every XML in the cohort. Returns DataFrame with audit columns.
    """
    records = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Auditing {cohort_name}"):
        xml_path = row["xml_path"]
        patient_id = row["patient_id"]
        label = row["label"]

        ecg, meta = parse_philips_xml(xml_path)

        is_failure = bool(ecg.max() == 0 and ecg.min() == 0)
        n_zero_leads = int(np.sum(np.all(ecg == 0, axis=1)))
        parser_used = meta.get("parser", "error")
        if "error" in meta:
            parser_used = "error"
        n_samples = meta.get("n_samples", ecg.shape[1])
        sampling_rate = meta.get("sampling_rate", 0)

        records.append({
            "patient_id": patient_id,
            "label": label,
            "parser_used": parser_used,
            "n_samples": n_samples,
            "sampling_rate": sampling_rate,
            "n_zero_leads": n_zero_leads,
            "is_complete_failure": is_failure,
        })

    return pd.DataFrame(records)


def print_cohort_report(audit_df: pd.DataFrame, cohort_name: str) -> None:
    """Print detailed audit report for one cohort."""
    n = len(audit_df)
    n_fail = int(audit_df["is_complete_failure"].sum())
    n_zero_lead = int((audit_df["n_zero_leads"] > 0).sum())

    print(f"\n{'='*60}")
    print(f"  {cohort_name.upper()} Audit Report")
    print(f"{'='*60}")
    print(f"  Total patients:           {n}")
    print(f"  Complete failures:         {n_fail} ({100*n_fail/n:.1f}%)")
    print(f"  At least 1 zero lead:     {n_zero_lead} ({100*n_zero_lead/n:.1f}%)")

    # Parser tier breakdown
    print(f"\n  Parser tier breakdown:")
    for tier in ["repbeat", "mainwaveform", "rhythmdata", "error"]:
        count = int((audit_df["parser_used"] == tier).sum())
        if count > 0:
            print(f"    {tier:<16}: {count:>5} ({100*count/n:.1f}%)")

    # Failure rate by POAF status
    pos = audit_df[audit_df["label"] == 1]
    neg = audit_df[audit_df["label"] == 0]
    fail_pos = int(pos["is_complete_failure"].sum())
    fail_neg = int(neg["is_complete_failure"].sum())

    print(f"\n  Failure rate by POAF status:")
    print(f"    POAF+ ({len(pos):>4}): {fail_pos} failures ({100*fail_pos/max(len(pos),1):.1f}%)")
    print(f"    POAF- ({len(neg):>4}): {fail_neg} failures ({100*fail_neg/max(len(neg),1):.1f}%)")

    # Chi-square test if there are any failures
    if n_fail > 0 and len(pos) > 0 and len(neg) > 0:
        table = [
            [fail_pos, len(pos) - fail_pos],
            [fail_neg, len(neg) - fail_neg],
        ]
        if all(cell > 0 for row in table for cell in row):
            chi2, p, _, _ = chi2_contingency(table)
            print(f"    Chi-square p-value: {p:.4f}")
        else:
            print(f"    Chi-square: insufficient data (some cells are zero)")

    # List first 10 failed files
    failures = audit_df[audit_df["is_complete_failure"]]
    if len(failures) > 0:
        print(f"\n  First {min(10, len(failures))} failed files:")
        for _, row in failures.head(10).iterrows():
            print(f"    [{row['label']}] {row['patient_id']}")


def main():
    xml_dir = str(cfg.paths.xml_dir)
    output_dir = cfg.paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    cohorts = {
        "cabg": str(cfg.paths.labels_cabg),
        "valve": str(cfg.paths.labels_valve),
    }

    summaries = []

    for cohort_name, csv_path in cohorts.items():
        df = load_cohort(csv_path, xml_dir)
        audit_df = audit_cohort(df, cohort_name)

        # Save audit CSV
        out_path = output_dir / f"xml_audit_{cohort_name}.csv"
        audit_df.to_csv(out_path, index=False)
        print(f"\n  Saved: {out_path}")

        print_cohort_report(audit_df, cohort_name)

        n = len(audit_df)
        n_fail = int(audit_df["is_complete_failure"].sum())
        n_zero_lead = int((audit_df["n_zero_leads"] > 0).sum())
        n_repbeat = int((audit_df["parser_used"] == "repbeat").sum())

        summaries.append({
            "cohort": cohort_name,
            "total": n,
            "failures": n_fail,
            "fail_pct": f"{100*n_fail/n:.1f}%",
            "zero_lead": n_zero_lead,
            "zero_lead_pct": f"{100*n_zero_lead/n:.1f}%",
            "repbeat_pct": f"{100*n_repbeat/n:.1f}%",
        })

    # Final comparison table
    print(f"\n\n{'='*70}")
    print(f"{'Cohort':<8} {'Total':>6} {'Failures':>9} {'Fail%':>7} "
          f"{'ZeroLead':>9} {'ZL%':>7} {'Repbeat%':>9}")
    print(f"{'-'*70}")
    for s in summaries:
        print(f"{s['cohort']:<8} {s['total']:>6} {s['failures']:>9} {s['fail_pct']:>7} "
              f"{s['zero_lead']:>9} {s['zero_lead_pct']:>7} {s['repbeat_pct']:>9}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
