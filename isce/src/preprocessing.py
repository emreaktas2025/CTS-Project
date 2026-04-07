"""
ECG signal preprocessing and augmentation.

Preprocessing: per-lead z-score normalization.
Augmentation: noise, scaling, shift, lead dropout, cutout.
"""
import numpy as np
from typing import Tuple


def z_score_normalize(ecg: np.ndarray) -> np.ndarray:
    """
    Per-lead z-score normalization.

    Args:
        ecg: (n_leads, length) float32
    Returns:
        Normalized ECG. Leads with std < 1e-6 are left unchanged.
    """
    mean = ecg.mean(axis=1, keepdims=True)
    std = ecg.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (ecg - mean) / std


def augment_ecg(
    ecg: np.ndarray,
    noise_std: float = 0.05,
    noise_prob: float = 0.5,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    scale_prob: float = 0.5,
    shift_max: int = 15,
    shift_prob: float = 0.3,
    lead_dropout_prob: float = 0.1,
    cutout_prob: float = 0.2,
    cutout_max_len: int = 50,
) -> np.ndarray:
    """
    Apply stochastic augmentations (training only).

    1. Additive Gaussian noise
    2. Random amplitude scaling
    3. Circular temporal shift
    4. Lead dropout (zero out a random lead)
    5. Cutout (zero out a random time segment)
    """
    ecg = ecg.copy()

    # Gaussian noise
    if np.random.rand() < noise_prob:
        ecg += np.random.normal(0, noise_std, ecg.shape).astype(np.float32)

    # Amplitude scaling
    if np.random.rand() < scale_prob:
        scale = np.random.uniform(scale_range[0], scale_range[1])
        ecg *= scale

    # Temporal shift
    if np.random.rand() < shift_prob:
        shift = np.random.randint(-shift_max, shift_max + 1)
        if shift != 0:
            ecg = np.roll(ecg, shift, axis=1)

    # Lead dropout — zero out one random lead
    if np.random.rand() < lead_dropout_prob:
        lead_idx = np.random.randint(0, ecg.shape[0])
        ecg[lead_idx] = 0.0

    # Cutout — zero out a random contiguous segment
    if np.random.rand() < cutout_prob:
        length = np.random.randint(1, cutout_max_len + 1)
        start = np.random.randint(0, max(1, ecg.shape[1] - length))
        ecg[:, start:start + length] = 0.0

    return ecg
