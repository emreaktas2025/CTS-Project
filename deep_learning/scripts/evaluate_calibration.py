"""
Calibration evaluation for POAF prediction models.

Computes calibration curves and Brier scores to assess
how well predicted probabilities match observed frequencies.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from typing import Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Calculate Brier score (mean squared error of probabilities).
    
    Args:
        y_true: True binary labels (0/1)
        y_proba: Predicted probabilities
        
    Returns:
        Brier score (lower is better, range [0, 1])
    """
    return float(np.mean((y_proba - y_true) ** 2))


def plot_calibration_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    save_path: Optional[str] = None,
    title: str = "Calibration Curve"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Plot calibration curve (reliability diagram).
    
    Args:
        y_true: True binary labels (0/1)
        y_proba: Predicted probabilities
        n_bins: Number of bins for calibration curve
        save_path: Path to save plot (None = don't save)
        title: Plot title
        
    Returns:
        Tuple of (fraction_of_positives, mean_predicted_value)
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_proba, n_bins=n_bins, strategy='uniform'
    )
    
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info(f"Saved calibration curve to {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    return fraction_of_positives, mean_predicted_value


def evaluate_calibration(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10
) -> Dict[str, float]:
    """
    Evaluate calibration metrics.
    
    Args:
        y_true: True binary labels (0/1)
        y_proba: Predicted probabilities
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary with calibration metrics:
        - brier_score: Brier score
        - ece: Expected Calibration Error (approximate)
    """
    # Brier score
    brier = calculate_brier_score(y_true, y_proba)
    
    # Expected Calibration Error (ECE)
    # ECE = sum(|acc(b) - conf(b)| * |b| / n) over bins
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_proba, n_bins=n_bins, strategy='uniform'
    )
    
    # Calculate ECE
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper, acc, conf in zip(
        bin_lowers, bin_uppers, fraction_of_positives, mean_predicted_value
    ):
        # Find samples in this bin
        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            ece += np.abs(acc - conf) * prop_in_bin
    
    return {
        'brier_score': brier,
        'ece': ece
    }


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python evaluate_calibration.py <y_true.npy> <y_proba.npy> [output_path]")
        sys.exit(1)
    
    y_true = np.load(sys.argv[1])
    y_proba = np.load(sys.argv[2])
    output_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    metrics = evaluate_calibration(y_true, y_proba)
    print(f"Calibration Metrics:")
    print(f"  Brier Score: {metrics['brier_score']:.4f}")
    print(f"  ECE: {metrics['ece']:.4f}")
    
    plot_calibration_curve(
        y_true, y_proba,
        save_path=output_path,
        title="Calibration Curve"
    )
