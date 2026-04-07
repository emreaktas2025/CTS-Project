"""
Phase 16: Export only. Read Phase 15 evidence (is_high_evidence, is_consensus_feature);
filter, sort, rank_in_list; write high_evidence_summary, consensus_summary CSVs and .txt lists.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _fallback_method_flags(df):
    """Only when Phase 15 CSV lacks new columns: compute flags using fixed config (backward compat)."""
    mrmr = df["mrmr_rank"].fillna(np.inf)
    l1 = df["l1_selection_freq"].fillna(0)
    perm = df["lgbm_perm_importance"].fillna(0)
    mi = df["mi"].fillna(0)
    auc = df["auc"].fillna(0)
    meets_mrmr = (mrmr <= getattr(config, "HE_MRMR_RANK_MAX", 100)).astype(int)
    meets_l1 = (l1 >= getattr(config, "HE_L1_FREQ_MIN", 0.6)).astype(int)
    meets_lgbm = (perm >= getattr(config, "HE_LGBM_PERM_MIN", 0.001)).astype(int)
    mi_min = getattr(config, "HE_MI_MIN", 0.01)
    auc_min = getattr(config, "HE_AUC_MIN", 0.60)
    meets_univariate = ((mi >= mi_min) | (auc >= auc_min)).astype(int)
    return meets_mrmr, meets_l1, meets_lgbm, meets_univariate


def run_phase_16():
    out_dir = config.OUTPUTS_DIR / "phase_16_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    p15 = config.OUTPUTS_DIR / "phase_15_fs"
    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    min_methods = getattr(config, "CONSENSUS_MIN_METHODS", 2)
    max_he = getattr(config, "MAX_HIGH_EVIDENCE", 50)
    max_con = getattr(config, "MAX_CONSENSUS", 30)

    for cohort_name in cohorts:
        if not (p15 / cohort_name).exists():
            continue
        out_c = out_dir / cohort_name
        out_c.mkdir(parents=True, exist_ok=True)
        definitions = {}

        for view_name in view_list:
            path = p15 / cohort_name / f"{view_name}_evidence_robust.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)

            # Use Phase 15 flags if present; else fallback (old run without new columns)
            if "is_high_evidence" not in df.columns or "is_consensus_feature" not in df.columns:
                meets_mrmr, meets_l1, meets_lgbm, meets_univariate = _fallback_method_flags(df)
                n_methods = meets_mrmr + meets_l1 + meets_lgbm + meets_univariate
                is_core = df.get("is_core_clinical", pd.Series(0, index=df.index))
                if is_core.isna().all():
                    is_core = pd.Series(0, index=df.index)
                df = df.copy()
                df["meets_mrmr_rank"] = meets_mrmr
                df["meets_l1_freq"] = meets_l1
                df["meets_lgbm_perm"] = meets_lgbm
                df["meets_univariate"] = meets_univariate
                df["n_methods_supported"] = n_methods
                df["is_high_evidence"] = ((meets_mrmr == 1) | (meets_l1 == 1) | (meets_lgbm == 1) | (meets_univariate == 1) | (is_core == 1)).astype(int)
                df["is_consensus_feature"] = (n_methods >= min_methods).astype(int)

            # High-Evidence summary: all rows with is_high_evidence == 1, sorted for explainable order
            he_df = df[df["is_high_evidence"] == 1].copy()
            if len(he_df) > 0:
                he_df = he_df.sort_values(
                    by=["n_methods_supported", "l1_selection_freq", "lgbm_perm_importance", "mrmr_rank"],
                    ascending=[False, False, False, True],
                    na_position="last",
                ).reset_index(drop=True)
                he_df["rank_in_list"] = np.arange(1, len(he_df) + 1)
                out_path = out_c / f"{view_name}_high_evidence_summary.csv"
                he_df.to_csv(out_path, index=False)
                # Legacy-format export (past pipeline schema): num_cohorts_present, selection_freq_l1, mean_perm_imp, mi_score, auc_score, weighted_consensus, stability_weight, is_robust
                n_cohorts = 1  # per-cohort export; cross-cohort merge could set this higher
                legacy = pd.DataFrame({
                    "feature": he_df["feature"],
                    "num_cohorts_present": n_cohorts,
                    "selection_freq_l1": he_df["l1_selection_freq"].round(4),
                    "mean_perm_imp": he_df["lgbm_perm_importance"].round(6),
                    "mi_score": he_df["mi"].round(6),
                    "auc_score": he_df["auc"].round(4),
                    "weighted_consensus": (he_df["n_methods_supported"] / 4.0).round(2),
                    "stability_weight": (he_df["robust_frac"].fillna(0) * 1.5).round(1),
                    "is_robust": he_df["robust"].fillna(0).astype(int).astype(bool),
                })
                legacy.to_csv(out_c / f"{view_name}_high_evidence_legacy.csv", index=False)
                # Share-friendly: basic feature list + necessary metrics only (for colleagues)
                share_he = pd.DataFrame({
                    "feature": he_df["feature"],
                    "rank": np.arange(1, len(he_df) + 1),
                    "l1_freq": he_df["l1_selection_freq"].round(3),
                    "perm_importance": he_df["lgbm_perm_importance"].round(4),
                    "mi": he_df["mi"].round(4),
                    "auc": he_df["auc"].round(3),
                    "n_methods": he_df["n_methods_supported"].astype(int),
                    "is_robust": he_df["robust"].fillna(0).astype(int).astype(bool),
                })
                share_he.to_csv(out_c / f"{view_name}_high_evidence_share.csv", index=False)
                # .txt list for Phase 17/18 (optionally capped)
                he_features = he_df["feature"].tolist()
                if max_he and len(he_features) > max_he:
                    he_features_capped = he_features[:max_he]
                else:
                    he_features_capped = he_features
                (out_c / f"{view_name}_high_evidence.txt").write_text("\n".join(he_features_capped), encoding="utf-8")
                definitions[f"{view_name}_high_evidence"] = {"criteria": "union_rule", "n_total": len(he_features), "n_in_txt": len(he_features_capped)}
            else:
                # No feature met union rule: empty summary CSV; .txt fallback so Phase 17/18 can run
                he_df_empty = pd.DataFrame(columns=df.columns.tolist() + ["rank_in_list"])
                he_df_empty.to_csv(out_c / f"{view_name}_high_evidence_summary.csv", index=False)
                fallback_n = max(10, max_he or 50)
                fallback = df.nlargest(fallback_n, "mi")["feature"].tolist()
                (out_c / f"{view_name}_high_evidence.txt").write_text("\n".join(fallback), encoding="utf-8")

            # Consensus summary: all rows with is_consensus_feature == 1
            con_df = df[df["is_consensus_feature"] == 1].copy()
            if len(con_df) > 0:
                con_df = con_df.sort_values(
                    by=["n_methods_supported", "l1_selection_freq", "lgbm_perm_importance", "mrmr_rank"],
                    ascending=[False, False, False, True],
                    na_position="last",
                ).reset_index(drop=True)
                con_df["rank_in_list"] = np.arange(1, len(con_df) + 1)
                out_path = out_c / f"{view_name}_consensus_summary.csv"
                con_df.to_csv(out_path, index=False)
                # Share-friendly: basic feature list + necessary metrics only (for colleagues)
                share_con = pd.DataFrame({
                    "feature": con_df["feature"],
                    "rank": np.arange(1, len(con_df) + 1),
                    "l1_freq": con_df["l1_selection_freq"].round(3),
                    "perm_importance": con_df["lgbm_perm_importance"].round(4),
                    "mi": con_df["mi"].round(4),
                    "auc": con_df["auc"].round(3),
                    "n_methods": con_df["n_methods_supported"].astype(int),
                    "is_robust": con_df["robust"].fillna(0).astype(int).astype(bool),
                })
                share_con.to_csv(out_c / f"{view_name}_consensus_share.csv", index=False)
                con_features = con_df["feature"].tolist()
                if max_con and len(con_features) > max_con:
                    con_features_capped = con_features[:max_con]
                else:
                    con_features_capped = con_features
                (out_c / f"{view_name}_consensus.txt").write_text("\n".join(con_features_capped), encoding="utf-8")
                definitions[f"{view_name}_consensus"] = {"criteria": ">=2_methods", "n_total": len(con_features), "n_in_txt": len(con_features_capped)}
            else:
                con_df = pd.DataFrame()
                (out_c / f"{view_name}_consensus.txt").write_text("", encoding="utf-8")

        if definitions:
            (out_c / "subset_definitions.json").write_text(json.dumps(definitions, indent=2), encoding="utf-8")
        print(f"Phase 16: {cohort_name} done")
    print(f"Phase 16: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_16()
