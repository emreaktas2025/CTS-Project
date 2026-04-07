"""
Phase 12: Univariate screening (MI, F-stat, AUC); filter to top 300 or threshold; mRMR ranking.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _mi_rank(feature_names, mi_values):
    """Rank by MI (higher = better rank 1). Used as proxy for mRMR when full mRMR is slow."""
    order = np.argsort(-np.asarray(mi_values))
    return {feature_names[i]: r + 1 for r, i in enumerate(order)}


def run_phase_12():
    out_dir = config.OUTPUTS_DIR / "phase_12_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_base = config.OUTPUTS_DIR / "phase_11_fs"
    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        enc_dir = enc_base / cohort_name / "views_enc"
        if not enc_dir.exists():
            continue
        out_c = out_dir / cohort_name
        out_c.mkdir(parents=True, exist_ok=True)

        for view_name in view_list:
            train_path = enc_dir / f"{view_name}_train.csv"
            if not train_path.exists():
                continue
            train_df = pd.read_csv(train_path)
            feature_cols = [c for c in train_df.columns if c not in ("CTS_Key", "target")]
            X = train_df[feature_cols]
            y = train_df["target"]

            # Univariate: MI, F-stat, AUC
            mi = mutual_info_classif(X.fillna(0), y, random_state=config.RANDOM_STATE)
            f_stat, p_val = f_classif(X.fillna(0), y)
            auc_scores = []
            for c in feature_cols:
                try:
                    auc_scores.append(roc_auc_score(y, X[c].fillna(X[c].median())))
                except Exception:
                    auc_scores.append(0.5)
            auc_scores = np.array(auc_scores)

            # Filter: top 300 by MI or MI >= 0.001 or AUC >= 0.52
            order_mi = np.argsort(-np.array(mi))
            top_idx = list(order_mi[: config.TOP_N_MI])
            for i in order_mi:
                if i not in top_idx and (mi[i] >= config.MI_THRESHOLD or auc_scores[i] >= config.AUC_THRESHOLD):
                    top_idx.append(i)
            top_idx = top_idx[: config.TOP_N_MI]
            feature_sub = [feature_cols[i] for i in top_idx]
            # Use MI-based ranking as proxy for mRMR (full mRMR is O(k^2) and slow)
            mrmr_rank = _mi_rank(feature_cols, mi)

            # Build output table
            result = pd.DataFrame({
                "feature": feature_cols,
                "mi": mi,
                "f_stat": f_stat,
                "auc": auc_scores,
            })
            result["mrmr_rank"] = result["feature"].map(mrmr_rank).fillna(999).astype(int)
            result = result.sort_values("mrmr_rank")
            result.to_csv(out_c / f"{view_name}_univariate_mrmr.csv", index=False)
        print(f"Phase 12: {cohort_name} done")
    print(f"Phase 12: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_12()
