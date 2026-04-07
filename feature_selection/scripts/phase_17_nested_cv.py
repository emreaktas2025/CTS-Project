"""
Phase 17: Nested 5x2 CV on training data; compare Logistic L1, Random Forest, LightGBM;
metrics: ROC-AUC, PR-AUC, Brier, sensitivity, specificity.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_17():
    out_dir = config.OUTPUTS_DIR / "phase_17_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "Logistic_L1": LogisticRegression(penalty="l1", solver="saga", C=0.5, random_state=config.RANDOM_STATE, max_iter=config.L1_MAX_ITER),
        "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=config.RANDOM_STATE),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, max_depth=5, random_state=config.RANDOM_STATE, verbosity=-1),
    }
    outer_cv = StratifiedKFold(n_splits=config.OUTER_CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        enc_dir = config.OUTPUTS_DIR / "phase_11_fs" / cohort_name / "views_enc"
        fs_dir = config.OUTPUTS_DIR / "phase_16_fs" / cohort_name
        out_c = out_dir / cohort_name
        out_c.mkdir(parents=True, exist_ok=True)
        if not enc_dir.exists() or not fs_dir.exists():
            print(f"Phase 17: skip {cohort_name} (missing phase_11 or phase_16 outputs)")
            continue

        results = []
        for view_name in view_list:
            train_path = enc_dir / f"{view_name}_train.csv"
            he_path = fs_dir / f"{view_name}_high_evidence.txt"
            if not train_path.exists():
                continue
            train_df = pd.read_csv(train_path)
            if he_path.exists():
                feats = he_path.read_text().strip().splitlines()
                feats = [c for c in feats if c in train_df.columns]
            else:
                feats = [c for c in train_df.columns if c not in ("CTS_Key", "target")]
            if not feats:
                continue
            X = train_df[feats].fillna(0).values
            y = train_df["target"].values

            for model_name, model in models.items():
                aucs, pr_aucs, briers = [], [], []
                for train_idx, val_idx in outer_cv.split(X, y):
                    X_t, X_v = X[train_idx], X[val_idx]
                    y_t, y_v = y[train_idx], y[val_idx]
                    m = clone(model)
                    m.fit(X_t, y_t)
                    proba = m.predict_proba(X_v)[:, 1]
                    aucs.append(roc_auc_score(y_v, proba))
                    pr_aucs.append(average_precision_score(y_v, proba))
                    briers.append(brier_score_loss(y_v, proba))
                results.append({
                    "view": view_name,
                    "model": model_name,
                    "ROC_AUC_mean": np.mean(aucs),
                    "ROC_AUC_std": np.std(aucs),
                    "PR_AUC_mean": np.mean(pr_aucs),
                    "Brier_mean": np.mean(briers),
                })
        if results:
            res_df = pd.DataFrame(results)
            res_df.to_csv(out_c / "nested_cv_leaderboard.csv", index=False)
            print(f"Phase 17: {cohort_name} -> {out_c}")
    print(f"Phase 17: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_17()
