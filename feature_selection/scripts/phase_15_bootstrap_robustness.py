"""
Phase 15: Merge evidence from univariate, mRMR, L1, LightGBM; bootstrap uncertainty;
union/consensus rules (4 methods) with data-driven or fixed thresholds; single source of truth for Phase 16.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_15():
    out_dir = config.OUTPUTS_DIR / "phase_15_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        p12 = config.OUTPUTS_DIR / "phase_12_fs" / cohort_name
        p13 = config.OUTPUTS_DIR / "phase_13_fs" / cohort_name
        p14 = config.OUTPUTS_DIR / "phase_14_fs" / cohort_name
        if not p12.exists() or not p13.exists() or not p14.exists():
            continue
        out_c = out_dir / cohort_name
        out_c.mkdir(parents=True, exist_ok=True)

        for view_name in view_list:
            u = pd.read_csv(p12 / f"{view_name}_univariate_mrmr.csv")
            l1 = pd.read_csv(p13 / f"{view_name}_l1_stability.csv")
            lgb = pd.read_csv(p14 / f"{view_name}_lightgbm.csv")

            m = u[["feature", "mi", "auc", "mrmr_rank"]].merge(
                l1[["feature", "l1_selection_freq", "l1_mean_abs_coef"]], on="feature", how="outer"
            ).merge(lgb[["feature", "lgbm_gain", "lgbm_perm_importance"]], on="feature", how="outer")

            n_boot = config.BOOTSTRAP_ITERATIONS
            alpha = 1 - config.BOOTSTRAP_CI
            n = len(m)
            robust_count = np.zeros(n)
            for b in range(n_boot):
                idx = np.random.RandomState(config.RANDOM_STATE + b).choice(n, size=n, replace=True)
                mb = m.iloc[idx]
                # Thresholds: 90th for positive metrics, 10th for mrmr_rank
                l1_low = mb["l1_selection_freq"].quantile(alpha / 2)
                perm_low = mb["lgbm_perm_importance"].quantile(alpha / 2)
                mi_low = mb["mi"].quantile(alpha / 2)
                auc_low = mb["auc"].quantile(alpha / 2)
                mrmr_high = mb["mrmr_rank"].quantile(1 - alpha / 2)
                for i in range(len(m)):
                    r = 0
                    if m["l1_selection_freq"].iloc[i] > l1_low:
                        r += 1
                    if m["lgbm_perm_importance"].iloc[i] > perm_low:
                        r += 1
                    if m["mi"].iloc[i] > mi_low:
                        r += 1
                    if m["auc"].iloc[i] > auc_low:
                        r += 1
                    if m["mrmr_rank"].iloc[i] < mrmr_high:
                        r += 1
                    if r >= config.ROBUSTNESS_MIN_METRICS:
                        robust_count[i] += 1
            m["robust_frac"] = robust_count / n_boot
            m["robust"] = (m["robust_frac"] >= 0.5).astype(int)
            m["tier"] = "Tier3"
            m.loc[m["robust"] == 1, "tier"] = "Tier1"

            # Union/consensus: 4 methods, single source of truth for Phase 16 (data-driven or fixed thresholds)
            use_dd = getattr(config, "USE_DATA_DRIVEN_THRESHOLDS", True)
            mrmr = m["mrmr_rank"].fillna(np.inf)
            l1 = m["l1_selection_freq"].fillna(0)
            perm = m["lgbm_perm_importance"].fillna(0)
            mi = m["mi"].fillna(0)
            auc = m["auc"].fillna(0)
            thresholds = {}
            if use_dd:
                q_mrmr = getattr(config, "HE_MRMR_TOP_QUANTILE", 0.25)
                q_high = getattr(config, "HE_L1_QUANTILE", 0.75)
                thr_mrmr = m["mrmr_rank"].quantile(q_mrmr)
                thr_l1 = m["l1_selection_freq"].quantile(q_high)
                thr_perm = m["lgbm_perm_importance"].quantile(getattr(config, "HE_LGBM_PERM_QUANTILE", 0.75))
                thr_mi = m["mi"].quantile(getattr(config, "HE_MI_QUANTILE", 0.75))
                thr_auc = m["auc"].quantile(getattr(config, "HE_AUC_QUANTILE", 0.75))
                # When L1 threshold is degenerate (e.g. 90th percentile = 1.0), almost all features pass.
                # Use rank-based L1: top (1 - q_high) fraction by l1_selection_freq get meets_l1 = 1.
                l1_degen = getattr(config, "HE_L1_DEGENERATE_THRESHOLD", 0.98)
                if thr_l1 >= l1_degen:
                    n_top = max(1, int(len(m) * (1 - q_high)))
                    # rank descending (highest freq = 1); take top n_top
                    l1_rank = m["l1_selection_freq"].rank(method="first", ascending=False)
                    meets_l1 = (l1_rank <= n_top).astype(int)
                    thresholds = {"thr_mrmr": float(thr_mrmr), "thr_l1": f"rank_top_{n_top}_of_{len(m)}", "thr_perm": float(thr_perm), "thr_mi": float(thr_mi), "thr_auc": float(thr_auc), "data_driven": True, "l1_rank_based": True}
                else:
                    meets_l1 = (l1 >= thr_l1).astype(int)
                    thresholds = {"thr_mrmr": float(thr_mrmr), "thr_l1": float(thr_l1), "thr_perm": float(thr_perm), "thr_mi": float(thr_mi), "thr_auc": float(thr_auc), "data_driven": True}
                meets_mrmr = (mrmr <= thr_mrmr).astype(int)
                meets_lgbm = (perm >= thr_perm).astype(int)
                meets_univariate = ((mi >= thr_mi) | (auc >= thr_auc)).astype(int)
                (out_c / f"{view_name}_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
            else:
                thr_mrmr = getattr(config, "HE_MRMR_RANK_MAX", 100)
                thr_l1 = getattr(config, "HE_L1_FREQ_MIN", 0.6)
                thr_perm = getattr(config, "HE_LGBM_PERM_MIN", 0.001)
                thr_mi = getattr(config, "HE_MI_MIN", 0.01)
                thr_auc = getattr(config, "HE_AUC_MIN", 0.60)
                thresholds = {"thr_mrmr": thr_mrmr, "thr_l1": thr_l1, "thr_perm": thr_perm, "thr_mi": thr_mi, "thr_auc": thr_auc, "data_driven": False}
                meets_mrmr = (mrmr <= thr_mrmr).astype(int)
                meets_l1 = (l1 >= thr_l1).astype(int)
                meets_lgbm = (perm >= thr_perm).astype(int)
                meets_univariate = ((mi >= thr_mi) | (auc >= thr_auc)).astype(int)
                (out_c / f"{view_name}_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
            n_methods = meets_mrmr + meets_l1 + meets_lgbm + meets_univariate
            is_core = m.get("is_core_clinical", pd.Series(0, index=m.index))
            if is_core.isna().all():
                is_core = pd.Series(0, index=m.index)
            he_min = getattr(config, "HIGH_EVIDENCE_MIN_METHODS", 1)
            if he_min <= 1:
                is_high_evidence = ((meets_mrmr == 1) | (meets_l1 == 1) | (meets_lgbm == 1) | (meets_univariate == 1) | (is_core == 1)).astype(int)
            else:
                is_high_evidence = ((n_methods >= he_min) | (is_core == 1)).astype(int)
            min_methods = getattr(config, "CONSENSUS_MIN_METHODS", 2)
            is_consensus_feature = (n_methods >= min_methods).astype(int)
            m["meets_mrmr_rank"] = meets_mrmr
            m["meets_l1_freq"] = meets_l1
            m["meets_lgbm_perm"] = meets_lgbm
            m["meets_univariate"] = meets_univariate
            m["n_methods_supported"] = n_methods
            m["is_high_evidence"] = is_high_evidence
            m["is_consensus_feature"] = is_consensus_feature
            m.to_csv(out_c / f"{view_name}_evidence_robust.csv", index=False)
        print(f"Phase 15: {cohort_name} done")
    print(f"Phase 15: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_15()
