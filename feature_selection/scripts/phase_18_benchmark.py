"""
Phase 18: Train final L1 Logistic on full training set (C from grid); evaluate on held-out test set;
report ROC-AUC, PR-AUC, accuracy, sensitivity, specificity, Brier; export coefficients and odds ratios.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def run_phase_18():
    out_dir = config.OUTPUTS_DIR / "phase_18_fs"
    out_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.model_selection import cross_val_score

    cohorts = getattr(config, "COHORTS", ["Global", "CABG", "Valve"])
    view_list = getattr(config, "VIEWS", ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"])
    for cohort_name in cohorts:
        enc_dir = config.OUTPUTS_DIR / "phase_11_fs" / cohort_name / "views_enc"
        fs_dir = config.OUTPUTS_DIR / "phase_16_fs" / cohort_name
        out_c = out_dir / cohort_name
        out_c.mkdir(parents=True, exist_ok=True)
        if not enc_dir.exists() or not fs_dir.exists():
            print(f"Phase 18: skip {cohort_name} (missing phase_11 or phase_16 outputs)")
            continue

        test_results = []
        for view_name in view_list:
            train_path = enc_dir / f"{view_name}_train.csv"
            test_path = enc_dir / f"{view_name}_test.csv"
            he_path = fs_dir / f"{view_name}_high_evidence.txt"
            if not train_path.exists() or not test_path.exists():
                continue
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            if he_path.exists():
                feats = [c for c in he_path.read_text().strip().splitlines() if c in train_df.columns]
            else:
                feats = [c for c in train_df.columns if c not in ("CTS_Key", "target")]
            if not feats:
                continue
            X_train = train_df[feats].fillna(0)
            y_train = train_df["target"]
            X_test = test_df[feats].fillna(0)
            y_test = test_df["target"]

            best_c = 0.5
            best_auc = 0
            for C in config.L1_C_GRID:
                m = LogisticRegression(penalty="l1", solver="saga", C=C, random_state=config.RANDOM_STATE, max_iter=config.L1_MAX_ITER)
                scores = cross_val_score(m, X_train, y_train, cv=5, scoring="roc_auc")
                if scores.mean() > best_auc:
                    best_auc = scores.mean()
                    best_c = C
            model = LogisticRegression(penalty="l1", solver="saga", C=best_c, random_state=config.RANDOM_STATE, max_iter=config.L1_MAX_ITER)
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            pred = (proba >= 0.5).astype(int)
            tn = ((pred == 0) & (y_test == 0)).sum()
            tp = ((pred == 1) & (y_test == 1)).sum()
            fn = ((pred == 0) & (y_test == 1)).sum()
            fp = ((pred == 1) & (y_test == 0)).sum()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            test_results.append({
                "view": view_name,
                "n_features": len(feats),
                "CV_AUC": best_auc,
                "Test_ROC_AUC": roc_auc_score(y_test, proba),
                "Test_PR_AUC": average_precision_score(y_test, proba),
                "Test_Brier": brier_score_loss(y_test, proba),
                "Accuracy": accuracy_score(y_test, pred),
                "Sensitivity": sens,
                "Specificity": spec,
            })
            coef_df = pd.DataFrame({"feature": feats, "coefficient": model.coef_[0]})
            coef_df["odds_ratio"] = np.exp(coef_df["coefficient"])
            coef_df.to_csv(out_c / f"{view_name}_coefficients.csv", index=False)
        if test_results:
            res_df = pd.DataFrame(test_results)
            res_df.to_csv(out_c / "test_benchmark.csv", index=False)
            print(f"Phase 18: {cohort_name} -> {out_c}")
    print(f"Phase 18: outputs -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    run_phase_18()
