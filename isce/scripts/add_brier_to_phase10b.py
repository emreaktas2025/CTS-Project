"""
One-off: compute Brier score from existing phase10b cv_results.json
(y_true, y_prob per fold) and add to pooled, per_fold, and summary.
"""
import json
from pathlib import Path

import numpy as np

PHASE10B = Path(__file__).resolve().parents[1] / "output" / "phase10b"


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((y_true - y_prob) ** 2))


def add_brier_to_cv_results(json_path: Path) -> None:
    with open(json_path) as f:
        data = json.load(f)

    per_fold = data["per_fold"]
    all_y_true, all_y_prob = [], []

    for fold in per_fold:
        y_true = fold["y_true"]
        y_prob = fold["y_prob"]
        brier = brier_score(y_true, y_prob)
        fold["brier"] = brier
        all_y_true.extend(y_true)
        all_y_prob.extend(y_prob)

    data["pooled"]["brier"] = brier_score(all_y_true, all_y_prob)
    briers = [f["brier"] for f in per_fold]
    data["mean_brier"] = float(np.mean(briers))
    data["std_brier"] = float(np.std(briers))

    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)

    cohort = data["cohort"]
    print(f"{cohort}: pooled Brier={data['pooled']['brier']:.4f}, "
          f"mean Brier={data['mean_brier']:.4f} ± {data['std_brier']:.4f}")
    for fold in per_fold:
        print(f"  Fold {fold['fold']}: Brier={fold['brier']:.4f}")


def main():
    for name in ("cv_cabg", "cv_valve"):
        path = PHASE10B / name / "cv_results.json"
        if not path.exists():
            print(f"Skip (not found): {path}")
            continue
        print(f"\n{name}:")
        add_brier_to_cv_results(path)
    print("\nDone.")


if __name__ == "__main__":
    main()
