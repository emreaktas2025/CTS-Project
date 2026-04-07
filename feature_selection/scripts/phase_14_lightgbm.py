"""
Phase 14: LightGBM importance (gain + permutation on top 300); 15 CV folds (5x3).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import lightgbm as lgb
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_14():
    out_dir = config.OUTPUTS_DIR / "phase_14_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_base = config.OUTPUTS_DIR / "phase_11_fs"
    rkf = RepeatedStratifiedKFold(n_splits=config.LGBM_N_SPLITS, n_repeats=config.LGBM_N_REPEATS, random_state=config.RANDOM_STATE)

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
            # LightGBM rejects special chars (e.g. brackets) in feature names; use safe names for fit
            safe_names = [f"f{i}" for i in range(len(feature_cols))]
            X = train_df[feature_cols].fillna(0)
            X.columns = safe_names
            y = train_df["target"]

            n_folds = config.LGBM_N_SPLITS * config.LGBM_N_REPEATS
            gain_sum = np.zeros(len(feature_cols))
            perm_sum = np.zeros(len(feature_cols))

            for train_idx, val_idx in rkf.split(X, y):
                X_t, X_v = X.iloc[train_idx], X.iloc[val_idx]
                y_t, y_v = y.iloc[train_idx], y.iloc[val_idx]
                model = lgb.LGBMClassifier(n_estimators=100, max_depth=5, random_state=config.RANDOM_STATE, verbosity=-1)
                model.fit(X_t, y_t)
                imp = model.feature_importances_
                gain_sum += imp
                # Permutation importance on validation
                base_auc = roc_auc_score(y_v, model.predict_proba(X_v)[:, 1])
                for i in range(len(feature_cols)):
                    X_shuf = X_v.copy()
                    X_shuf.iloc[:, i] = X_shuf.iloc[:, i].sample(frac=1, random_state=config.RANDOM_STATE).values
                    perm_auc = roc_auc_score(y_v, model.predict_proba(X_shuf)[:, 1])
                    perm_sum[i] += base_auc - perm_auc
            gain_mean = gain_sum / n_folds
            perm_mean = perm_sum / n_folds
            result = pd.DataFrame({
                "feature": feature_cols,
                "lgbm_gain": gain_mean,
                "lgbm_perm_importance": perm_mean,
            })
            result.to_csv(out_c / f"{view_name}_lightgbm.csv", index=False)
        print(f"Phase 14: {cohort_name} done")
    print(f"Phase 14: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_14()
