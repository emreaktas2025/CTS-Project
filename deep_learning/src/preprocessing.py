"""
Preprocessing utilities for ECG signals.

Includes normalization, filtering, and signal enhancement.
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def z_score_normalize(ecg: np.ndarray, axis: int = 1) -> np.ndarray:
    """
    Z-score normalization per lead.
    
    Args:
        ecg: ECG array of shape (12, length) or (batch, 12, length)
        axis: Axis along which to normalize (1 for per-lead, 2 for per-sample)
        
    Returns:
        Normalized ECG array
    """
    if len(ecg.shape) == 2:
        # Single ECG: (12, length)
        mean = np.mean(ecg, axis=axis, keepdims=True)
        std = np.std(ecg, axis=axis, keepdims=True)
        std = np.where(std == 0, 1.0, std)  # Avoid division by zero
        return (ecg - mean) / std
    else:
        # Batch: (batch, 12, length)
        mean = np.mean(ecg, axis=axis, keepdims=True)
        std = np.std(ecg, axis=axis, keepdims=True)
        std = np.where(std == 0, 1.0, std)
        return (ecg - mean) / std


def bandpass_filter(
    ecg: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    sampling_rate: float = 500.0,
    order: int = 4
) -> np.ndarray:
    """
    Apply bandpass filter to ECG signals.
    
    Args:
        ecg: ECG array of shape (12, length) or (batch, 12, length)
        lowcut: Low cutoff frequency in Hz
        highcut: High cutoff frequency in Hz
        sampling_rate: Sampling rate in Hz
        order: Filter order
        
    Returns:
        Filtered ECG array
    """
    nyquist = sampling_rate / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Design Butterworth bandpass filter
    b, a = signal.butter(order, [low, high], btype='band')
    
    if len(ecg.shape) == 2:
        # Single ECG: (12, length)
        filtered = np.zeros_like(ecg)
        for i in range(ecg.shape[0]):
            filtered[i, :] = signal.filtfilt(b, a, ecg[i, :])
        return filtered
    else:
        # Batch: (batch, 12, length)
        filtered = np.zeros_like(ecg)
        for b_idx in range(ecg.shape[0]):
            for lead_idx in range(ecg.shape[1]):
                filtered[b_idx, lead_idx, :] = signal.filtfilt(
                    b, a, ecg[b_idx, lead_idx, :]
                )
        return filtered


def enforce_fixed_length(
    ecg: np.ndarray,
    target_length: int = 1200
) -> np.ndarray:
    """
    Enforce fixed length by center-cropping or center-padding.
    
    Args:
        ecg: ECG array of shape (12, n_samples)
        target_length: Target length (default: 1200)
        
    Returns:
        ECG array of shape (12, target_length)
    """
    n_leads, n_samples = ecg.shape
    
    if n_samples == target_length:
        return ecg
    
    # Create output array
    ecg_fixed = np.zeros((n_leads, target_length), dtype=ecg.dtype)
    
    if n_samples > target_length:
        # Center-crop
        start = (n_samples - target_length) // 2
        ecg_fixed[:] = ecg[:, start:start + target_length]
    else:
        # Center-pad with zeros
        start = (target_length - n_samples) // 2
        ecg_fixed[:, start:start + n_samples] = ecg
    
    return ecg_fixed


def remove_baseline_wander(
    ecg: np.ndarray,
    sampling_rate: float = 500.0,
    cutoff: float = 0.5
) -> np.ndarray:
    """
    Remove baseline wander using high-pass filter.
    
    Args:
        ecg: ECG array of shape (12, length) or (batch, 12, length)
        sampling_rate: Sampling rate in Hz
        cutoff: High-pass cutoff frequency in Hz
        
    Returns:
        ECG with baseline wander removed
    """
    nyquist = sampling_rate / 2.0
    high = cutoff / nyquist
    
    # Design high-pass filter
    b, a = signal.butter(4, high, btype='high')
    
    if len(ecg.shape) == 2:
        # Single ECG: (12, length)
        filtered = np.zeros_like(ecg)
        for i in range(ecg.shape[0]):
            filtered[i, :] = signal.filtfilt(b, a, ecg[i, :])
        return filtered
    else:
        # Batch: (batch, 12, length)
        filtered = np.zeros_like(ecg)
        for b_idx in range(ecg.shape[0]):
            for lead_idx in range(ecg.shape[1]):
                filtered[b_idx, lead_idx, :] = signal.filtfilt(
                    b, a, ecg[b_idx, lead_idx, :]
                )
        return filtered


def preprocess_ecg(
    ecg: np.ndarray,
    normalize: bool = True,
    apply_filter: bool = True,
    remove_baseline: bool = True,
    sampling_rate: float = 500.0,
    lowcut: float = 0.5,
    highcut: float = 40.0
) -> np.ndarray:
    """
    Complete preprocessing pipeline for ECG signals.
    
    Args:
        ecg: ECG array of shape (12, length) or (batch, 12, length)
        normalize: Whether to apply z-score normalization
        apply_filter: Whether to apply bandpass filter
        remove_baseline: Whether to remove baseline wander (default: True)
        sampling_rate: Sampling rate in Hz
        lowcut: Low cutoff frequency for bandpass filter
        highcut: High cutoff frequency for bandpass filter
        
    Returns:
        Preprocessed ECG array
    """
    processed = ecg.copy()
    
    # Remove baseline wander first (now default: True)
    if remove_baseline:
        processed = remove_baseline_wander(processed, sampling_rate)
    
    # Apply bandpass filter
    if apply_filter:
        processed = bandpass_filter(processed, lowcut, highcut, sampling_rate)
    
    # Normalize
    if normalize:
        processed = z_score_normalize(processed)
    
    return processed


def add_gaussian_noise(ecg: np.ndarray, std: float = 0.02) -> np.ndarray:
    """
    Add Gaussian noise for data augmentation.
    
    Args:
        ecg: ECG array
        std: Standard deviation of noise
        
    Returns:
        ECG with added noise
    """
    noise = np.random.normal(0, std, ecg.shape).astype(ecg.dtype)
    return ecg + noise


def scale_signal(ecg: np.ndarray, scale_range: Tuple[float, float] = (0.98, 1.02)) -> np.ndarray:
    """
    Scale signal amplitude for data augmentation.
    
    Args:
        ecg: ECG array
        scale_range: (min_scale, max_scale)
        
    Returns:
        Scaled ECG
    """
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return ecg * scale


def apply_atrial_lead_emphasis(ecg: np.ndarray, emphasis_factor: float = 1.15) -> np.ndarray:
    """
    Apply lead-specific emphasis for POAF prediction.
    
    Atrial leads (V1, II, aVF) are emphasized.
    Other leads are slightly down-weighted to reduce noise.
    
    Args:
        ecg: ECG array of shape (12, length)
        emphasis_factor: Factor to emphasize atrial leads (default: 1.15, less aggressive)
        Lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
        
    Returns:
        ECG with lead-specific emphasis
    """
    # Lead indices: I=0, II=1, III=2, aVR=3, aVL=4, aVF=5, V1=6, V2=7, V3=8, V4=9, V5=10, V6=11
    atrial_leads = [6, 1, 5]  # V1, II, aVF
    other_leads = [0, 2, 3, 4, 7, 8, 9, 10, 11]  # All others
    
    emphasized = ecg.copy()
    
    # Emphasize atrial leads (less aggressive to avoid over-emphasis)
    for lead_idx in atrial_leads:
        emphasized[lead_idx, :] *= emphasis_factor
    
    # Slightly down-weight other leads (less aggressive)
    other_factor = 1.0 - (emphasis_factor - 1.0) * 0.5  # Proportional down-weighting
    for lead_idx in other_leads:
        emphasized[lead_idx, :] *= other_factor
    
    return emphasized


def detect_r_peaks(
    ecg_lead: np.ndarray,
    sampling_rate: float = 500.0,
    min_distance: int = 200
) -> np.ndarray:
    """
    Detect R-peaks in a single ECG lead using Pan-Tompkins algorithm.
    
    Args:
        ecg_lead: Single lead ECG signal (1D array)
        sampling_rate: Sampling rate in Hz
        min_distance: Minimum distance between peaks (samples)
        
    Returns:
        Array of R-peak indices
    """
    # Use lead II or V1 for best R-peak detection (typically lead II)
    # Apply derivative filter to emphasize QRS
    diff_signal = np.diff(ecg_lead)
    squared = diff_signal ** 2
    
    # Moving average filter
    window_size = int(0.15 * sampling_rate)  # 150ms window
    if window_size < 1:
        window_size = 1
    
    # Simple moving average
    ma_filter = np.ones(window_size) / window_size
    filtered = np.convolve(squared, ma_filter, mode='same')
    
    # Find peaks
    threshold = np.percentile(filtered, 75)  # Use 75th percentile as threshold
    
    peaks, _ = find_peaks(
        filtered,
        height=threshold,
        distance=min_distance
    )
    
    return peaks


def extract_beats(
    ecg: np.ndarray,
    r_peaks: np.ndarray,
    beat_length: int = 400,
    sampling_rate: float = 500.0
) -> np.ndarray:
    """
    Extract individual beats centered around R-peaks.
    
    Args:
        ecg: ECG array of shape (12, length)
        r_peaks: Array of R-peak indices
        beat_length: Length of each beat window (samples)
        sampling_rate: Sampling rate in Hz
        
    Returns:
        Array of beats of shape (n_beats, 12, beat_length)
    """
    n_leads, signal_length = ecg.shape
    beats = []
    
    # Extract window around each R-peak
    half_window = beat_length // 2
    
    for r_peak in r_peaks:
        start = max(0, r_peak - half_window)
        end = min(signal_length, r_peak + half_window)
        
        if end - start < beat_length:
            # Pad if needed
            beat = np.zeros((n_leads, beat_length), dtype=ecg.dtype)
            beat_start = max(0, half_window - r_peak)
            beat_end = beat_start + (end - start)
            beat[:, beat_start:beat_end] = ecg[:, start:end]
        else:
            beat = ecg[:, start:end]
            if beat.shape[1] > beat_length:
                # Crop if too long
                beat = beat[:, :beat_length]
        
        beats.append(beat)
    
    if len(beats) == 0:
        # Return empty array with correct shape
        return np.zeros((0, n_leads, beat_length), dtype=ecg.dtype)
    
    return np.array(beats)


def compute_median_beat(beats: np.ndarray) -> np.ndarray:
    """
    Compute median beat from multiple beats.
    
    Args:
        beats: Array of beats of shape (n_beats, 12, beat_length)
        
    Returns:
        Median beat of shape (12, beat_length)
    """
    if len(beats) == 0:
        return np.zeros((12, 400), dtype=beats.dtype if len(beats.shape) > 0 else np.float32)
    
    # Align beats if needed (simple median)
    median_beat = np.median(beats, axis=0)
    
    return median_beat


def extract_beat_features(
    ecg: np.ndarray,
    sampling_rate: float = 500.0,
    use_lead_ii: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract beat-level features: median beat, first beat, last beat.
    
    Args:
        ecg: ECG array of shape (12, length)
        sampling_rate: Sampling rate in Hz
        use_lead_ii: Whether to use lead II for R-peak detection
        
    Returns:
        Tuple of (median_beat, first_beat, last_beat), each of shape (12, beat_length)
        If no beats found, returns zeros
    """
    # Use lead II (index 1) or V1 (index 6) for R-peak detection
    detection_lead_idx = 1 if use_lead_ii else 6
    
    # Detect R-peaks
    r_peaks = detect_r_peaks(ecg[detection_lead_idx, :], sampling_rate)
    
    if len(r_peaks) < 2:
        # Not enough beats, return zeros
        beat_length = 400
        zeros = np.zeros((12, beat_length), dtype=ecg.dtype)
        return zeros, zeros, zeros
    
    # Extract all beats
    beats = extract_beats(ecg, r_peaks, beat_length=400, sampling_rate=sampling_rate)
    
    if len(beats) == 0:
        beat_length = 400
        zeros = np.zeros((12, beat_length), dtype=ecg.dtype)
        return zeros, zeros, zeros
    
    # Compute median beat
    median_beat = compute_median_beat(beats)
    
    # Get first and last beats
    first_beat = beats[0]
    last_beat = beats[-1]
    
    return median_beat, first_beat, last_beat


def mask_noisy_leads(ecg: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """
    Mask leads that are too flat or noisy (>threshold fraction zeros/flat).
    
    Args:
        ecg: ECG array of shape (12, length)
        threshold: Fraction of signal that can be flat/zero before masking
        
    Returns:
        ECG with noisy leads zeroed out
    """
    masked = ecg.copy()
    
    for lead_idx in range(ecg.shape[0]):
        lead_signal = ecg[lead_idx, :]
        
        # Check for flat signal (low variance)
        signal_std = np.std(lead_signal)
        signal_range = np.max(lead_signal) - np.min(lead_signal)
        
        # Check for too many zeros
        zero_fraction = np.sum(np.abs(lead_signal) < 1e-6) / len(lead_signal)
        
        # Mask if too flat or too many zeros
        if signal_std < 0.1 or signal_range < 0.5 or zero_fraction > threshold:
            masked[lead_idx, :] = 0.0
    
    return masked


def preprocess_ecg_enhanced(
    ecg: np.ndarray,
    normalize: bool = True,
    apply_filter: bool = True,
    remove_baseline: bool = True,
    emphasize_atrial_leads: bool = True,
    mask_noisy: bool = True,
    sampling_rate: float = 500.0,
    lowcut: float = 0.5,
    highcut: float = 40.0
) -> np.ndarray:
    """
    Enhanced preprocessing pipeline with lead-specific emphasis.
    
    Args:
        ecg: ECG array of shape (12, length) or (batch, 12, length)
        normalize: Whether to apply z-score normalization
        apply_filter: Whether to apply bandpass filter
        remove_baseline: Whether to remove baseline wander
        emphasize_atrial_leads: Whether to emphasize atrial leads (V1, II, aVF)
        mask_noisy: Whether to mask noisy/flat leads
        sampling_rate: Sampling rate in Hz
        lowcut: Low cutoff frequency for bandpass filter
        highcut: High cutoff frequency for bandpass filter
        
    Returns:
        Preprocessed ECG array
    """
    processed = ecg.copy()
    
    # Remove baseline wander first
    if remove_baseline:
        processed = remove_baseline_wander(processed, sampling_rate)
    
    # Apply bandpass filter
    if apply_filter:
        processed = bandpass_filter(processed, lowcut, highcut, sampling_rate)
    
    # Mask noisy leads (before normalization to avoid affecting other leads)
    if mask_noisy and len(processed.shape) == 2:
        processed = mask_noisy_leads(processed)
    
    # Normalize
    if normalize:
        processed = z_score_normalize(processed)
    
    # Apply atrial lead emphasis (after normalization, less aggressive)
    if emphasize_atrial_leads and len(processed.shape) == 2:
        processed = apply_atrial_lead_emphasis(processed, emphasis_factor=1.15)
    
    return processed

