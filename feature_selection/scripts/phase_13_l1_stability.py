"""
Phase 13: L1 logistic stability selection (5x10 CV); C=1.0 clinical-only, C=0.25 ECG views;
rank by selection frequency and mean |coefficient|.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_13():
    out_dir = config.OUTPUTS_DIR / "phase_13_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_base = config.OUTPUTS_DIR / "phase_11_fs"
    rkf = RepeatedStratifiedKFold(n_splits=config.L1_N_SPLITS, n_repeats=config.L1_N_REPEATS, random_state=config.RANDOM_STATE)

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
            X = train_df[feature_cols].fillna(0).values
            y = train_df["target"].values

            C = config.L1_C_CLINICAL if "Clinical" in view_name and "ECG" not in view_name else config.L1_C_ECG
            n_folds = config.L1_N_SPLITS * config.L1_N_REPEATS
            selected_count = np.zeros(len(feature_cols))
            coef_sum = np.zeros(len(feature_cols))

            for train_idx, _ in rkf.split(X, y):
                X_fold, y_fold = X[train_idx], y[train_idx]
                model = LogisticRegression(penalty="l1", solver="saga", C=C, random_state=config.RANDOM_STATE, max_iter=config.L1_MAX_ITER)
                model.fit(X_fold, y_fold)
                selected_count += (np.abs(model.coef_[0]) > 1e-6).astype(float)
                coef_sum += np.abs(model.coef_[0])

            freq = selected_count / n_folds
            mean_coef = coef_sum / n_folds
            result = pd.DataFrame({
                "feature": feature_cols,
                "l1_selection_freq": freq,
                "l1_mean_abs_coef": mean_coef,
            })
            result.to_csv(out_c / f"{view_name}_l1_stability.csv", index=False)
        print(f"Phase 13: {cohort_name} done")
    print(f"Phase 13: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_13()
