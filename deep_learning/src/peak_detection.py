"""
R-peak detection for ECG signals.

Uses NeuroKit2 if available, otherwise falls back to a simple
Pan-Tompkins-like threshold-based detector.
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from typing import Optional, Tuple
import logging

try:
    import neurokit2 as nk
    HAS_NEUROKIT2 = True
except ImportError:
    HAS_NEUROKIT2 = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def detect_r_peaks_simple(
    ecg_lead: np.ndarray,
    sampling_rate: float = 500.0,
    min_distance_ms: float = 200.0
) -> np.ndarray:
    """
    Simple threshold-based R-peak detection (Pan-Tompkins-like).
    
    Args:
        ecg_lead: 1D ECG signal (single lead)
        sampling_rate: Sampling rate in Hz
        min_distance_ms: Minimum distance between peaks in milliseconds
        
    Returns:
        Array of R-peak indices
    """
    # Normalize the signal
    ecg_norm = (ecg_lead - np.mean(ecg_lead)) / (np.std(ecg_lead) + 1e-8)
    
    # Apply bandpass filter (5-15 Hz) to emphasize QRS complex
    nyquist = sampling_rate / 2.0
    low = 5.0 / nyquist
    high = 15.0 / nyquist
    b, a = signal.butter(4, [low, high], btype='band')
    ecg_filtered = signal.filtfilt(b, a, ecg_norm)
    
    # Square the signal to emphasize peaks
    ecg_squared = ecg_filtered ** 2
    
    # Moving average filter (window ~150ms)
    window_size = int(0.15 * sampling_rate)
    if window_size < 1:
        window_size = 1
    ecg_mavg = np.convolve(ecg_squared, np.ones(window_size) / window_size, mode='same')
    
    # Adaptive threshold
    threshold = np.mean(ecg_mavg) + 0.5 * np.std(ecg_mavg)
    
    # Find peaks
    min_distance = int(min_distance_ms * sampling_rate / 1000.0)
    if min_distance < 1:
        min_distance = 1
    
    peaks, properties = find_peaks(
        ecg_mavg,
        height=threshold,
        distance=min_distance
    )
    
    return peaks


def detect_r_peaks(
    ecg: np.ndarray,
    sampling_rate: float = 500.0,
    min_distance_ms: float = 200.0,
    prefer_lead: int = 1  # Lead II (index 1 in 12-lead)
) -> np.ndarray:
    """
    Detect R-peaks in a 12-lead ECG.
    
    Strategy:
    1. Try lead II first (index 1)
    2. If insufficient peaks (< 3), fall back to lead V1 (index 6)
    3. If still insufficient, try all leads and merge
    
    Args:
        ecg: ECG array of shape (12, length)
        sampling_rate: Sampling rate in Hz
        min_distance_ms: Minimum distance between peaks in milliseconds
        prefer_lead: Preferred lead index (default: 1 for Lead II)
        
    Returns:
        Array of R-peak indices (sorted, unique)
    """
    if ecg.shape[0] != 12:
        raise ValueError(f"Expected 12 leads, got {ecg.shape[0]}")
    
    n_samples = ecg.shape[1]
    
    # Try NeuroKit2 first if available
    if HAS_NEUROKIT2:
        try:
            # NeuroKit2 expects (length, n_leads) format
            ecg_transposed = ecg.T  # (length, 12)
            _, rpeaks_dict = nk.ecg_peaks(ecg_transposed, sampling_rate=sampling_rate)
            
            if 'ECG_R_Peaks' in rpeaks_dict:
                peaks = np.array(rpeaks_dict['ECG_R_Peaks'], dtype=np.int64)
                if len(peaks) >= 3:
                    # Remove peaks too close together
                    min_distance = int(min_distance_ms * sampling_rate / 1000.0)
                    if min_distance > 0:
                        peaks_filtered = [peaks[0]]
                        for p in peaks[1:]:
                            if p - peaks_filtered[-1] >= min_distance:
                                peaks_filtered.append(p)
                        peaks = np.array(peaks_filtered, dtype=np.int64)
                    return peaks
        except Exception as e:
            logger.warning(f"NeuroKit2 detection failed: {e}. Falling back to simple detector.")
    
    # Fallback: Simple threshold-based detection
    # Try preferred lead first (Lead II)
    peaks = detect_r_peaks_simple(
        ecg[prefer_lead, :],
        sampling_rate=sampling_rate,
        min_distance_ms=min_distance_ms
    )
    
    # If insufficient peaks, try V1 (index 6)
    if len(peaks) < 3:
        logger.info(f"Lead {prefer_lead} found only {len(peaks)} peaks. Trying V1 (lead 6).")
        peaks_v1 = detect_r_peaks_simple(
            ecg[6, :],
            sampling_rate=sampling_rate,
            min_distance_ms=min_distance_ms
        )
        if len(peaks_v1) > len(peaks):
            peaks = peaks_v1
    
    # If still insufficient, try all leads and merge
    if len(peaks) < 3:
        logger.info(f"Still insufficient peaks ({len(peaks)}). Trying all leads.")
        all_peaks = []
        for lead_idx in range(12):
            lead_peaks = detect_r_peaks_simple(
                ecg[lead_idx, :],
                sampling_rate=sampling_rate,
                min_distance_ms=min_distance_ms
            )
            all_peaks.extend(lead_peaks)
        
        if len(all_peaks) > 0:
            all_peaks = np.array(all_peaks, dtype=np.int64)
            # Remove duplicates and sort
            all_peaks = np.unique(all_peaks)
            # Remove peaks too close together
            min_distance = int(min_distance_ms * sampling_rate / 1000.0)
            if min_distance > 0 and len(all_peaks) > 1:
                peaks_filtered = [all_peaks[0]]
                for p in all_peaks[1:]:
                    if p - peaks_filtered[-1] >= min_distance:
                        peaks_filtered.append(p)
                peaks = np.array(peaks_filtered, dtype=np.int64)
            else:
                peaks = all_peaks
    
    # Ensure peaks are within valid range
    peaks = peaks[(peaks >= 0) & (peaks < n_samples)]
    
    if len(peaks) < 1:
        logger.warning(f"No R-peaks detected. Returning empty array.")
        return np.array([], dtype=np.int64)
    
    return peaks

