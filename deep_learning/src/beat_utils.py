"""
Utilities for R-peak detection and median beat alignment.

Provides functions to:
- Find R-peak in a median beat signal
- Align median beat around R-peak with configurable window
- Resample to target sampling rate
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STANDARD_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def find_r_peak_index(
    lead_signal: np.ndarray,
    sampling_rate: float,
    lowcut: float = 5.0,
    highcut: float = 40.0
) -> int:
    """
    Find R-peak index in a single lead signal using robust heuristic.
    
    Strategy:
    1. Apply bandpass filter (5-40 Hz) to emphasize QRS
    2. Take absolute value or square signal
    3. Locate global maximum or strong local maximum
    
    Args:
        lead_signal: 1D ECG signal (single lead)
        sampling_rate: Sampling rate in Hz
        lowcut: Low cutoff frequency for bandpass filter (Hz)
        highcut: High cutoff frequency for bandpass filter (Hz)
        
    Returns:
        Index of R-peak (int)
    """
    if len(lead_signal) == 0:
        raise ValueError("Empty lead signal")
    
    # Check if signal is too flat
    signal_std = np.std(lead_signal)
    if signal_std < 1e-6:
        # Task 4: Use argmax(|signal|) instead of midpoint for flat signals
        logger.warning("Signal is flat, using argmax(|signal|) as R-peak")
        abs_signal = np.abs(lead_signal)
        return int(np.argmax(abs_signal))
    
    # Apply bandpass filter to emphasize QRS complex
    nyquist = sampling_rate / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist
    
    if low >= high or low >= 1.0 or high >= 1.0:
        # Invalid filter parameters, skip filtering
        filtered = lead_signal
    else:
        try:
            b, a = signal.butter(4, [low, high], btype='band')
            filtered = signal.filtfilt(b, a, lead_signal)
        except Exception as e:
            logger.warning(f"Filtering failed: {e}, using original signal")
            filtered = lead_signal
    
    # Square the signal to emphasize peaks
    squared = filtered ** 2
    
    # Find peaks with minimum distance constraint
    min_distance = int(0.2 * sampling_rate)  # 200ms minimum between peaks
    if min_distance < 1:
        min_distance = 1
    
    # Use adaptive threshold
    threshold = np.percentile(squared, 75)  # 75th percentile
    
    peaks, properties = find_peaks(
        squared,
        height=threshold,
        distance=min_distance
    )
    
    if len(peaks) == 0:
        # No peaks found, use global maximum
        logger.warning("No peaks found, using global maximum")
        r_idx = int(np.argmax(np.abs(filtered)))
    else:
        # Use the peak with highest amplitude
        peak_heights = properties['peak_heights']
        max_peak_idx = np.argmax(peak_heights)
        r_idx = int(peaks[max_peak_idx])
    
    # Ensure index is within bounds
    r_idx = max(0, min(r_idx, len(lead_signal) - 1))
    
    return r_idx


def align_median_beat(
    beat_raw: np.ndarray,
    sampling_rate: float,
    pre_ms: float = 300.0,
    post_ms: float = 500.0,
    target_sampling_rate: Optional[float] = None,
    prefer_lead: int = 1  # Lead II (index 1)
) -> np.ndarray:
    """
    Align median beat around R-peak and optionally resample.
    
    Steps:
    1. Choose lead II (or fallback to V1/V5) for R-peak detection
    2. Find R-peak index
    3. Extract window: [r_idx - pre_samples : r_idx + post_samples]
    4. Pad with zeros if window goes out of bounds
    5. Optionally downsample to target_sampling_rate
    
    Args:
        beat_raw: np.ndarray, shape (12, L) in physical units
        sampling_rate: Original sampling rate in Hz
        pre_ms: Milliseconds before R-peak to include (default: 300ms for P-wave)
        post_ms: Milliseconds after R-peak to include (default: 500ms for QRS-T)
        target_sampling_rate: Target sampling rate for resampling (None = keep original)
        prefer_lead: Preferred lead index for R-peak detection (1 = Lead II)
        
    Returns:
        Aligned beat array of shape (12, target_length)
        where target_length = (pre_ms + post_ms) * target_sampling_rate / 1000
    """
    n_leads, n_samples = beat_raw.shape
    
    if n_samples == 0:
        raise ValueError("Empty beat signal")
    
    # Choose lead for R-peak detection
    # Try preferred lead first (Lead II)
    detection_lead_idx = prefer_lead
    
    # Check if preferred lead is valid and not too flat
    if detection_lead_idx >= n_leads:
        detection_lead_idx = 1  # Fallback to Lead II
    
    lead_signal = beat_raw[detection_lead_idx, :]
    signal_std = np.std(lead_signal)
    
    # Fallback to V1 (index 6) or V5 (index 10) if Lead II is too flat
    if signal_std < 1e-6 or np.max(np.abs(lead_signal)) < 1e-6:
        logger.info(f"Lead {detection_lead_idx} is too flat, trying V1 (index 6)")
        if n_leads > 6:
            lead_signal = beat_raw[6, :]
            detection_lead_idx = 6
            signal_std = np.std(lead_signal)
    
    if signal_std < 1e-6 or np.max(np.abs(lead_signal)) < 1e-6:
        logger.info(f"Lead {detection_lead_idx} is also flat, trying V5 (index 10)")
        if n_leads > 10:
            lead_signal = beat_raw[10, :]
            detection_lead_idx = 10
    
    # Find R-peak
    try:
        r_idx = find_r_peak_index(lead_signal, sampling_rate)
    except Exception as e:
        # Task 4: Fix R-peak failure fallback - use argmax(|Lead II|) instead of midpoint
        # This preserves P-wave alignment better than midpoint fallback
        logger.warning(f"R-peak detection failed: {e}, using argmax(|lead_signal|) fallback")
        abs_signal = np.abs(lead_signal)
        r_idx = int(np.argmax(abs_signal))
        
        # Validate fallback index is reasonable (not at edges)
        if r_idx < n_samples * 0.1 or r_idx > n_samples * 0.9:
            logger.warning(f"Fallback R-peak at edge ({r_idx}/{n_samples}), trying QRS-band energy")
            # Try QRS-band energy as secondary fallback
            try:
                from scipy import signal as scipy_signal
                nyquist = sampling_rate / 2.0
                sos = scipy_signal.butter(4, [5.0/nyquist, 40.0/nyquist], btype='band')
                filtered = scipy_signal.sosfilt(sos, lead_signal)
                energy = np.abs(filtered) ** 2
                r_idx = int(np.argmax(energy))
            except:
                # Final fallback: use midpoint only if edge detection fails
                r_idx = n_samples // 2
                logger.warning(f"All fallbacks failed, using midpoint {r_idx}")
    
    # Calculate window boundaries
    pre_samples = int(pre_ms * sampling_rate / 1000.0)
    post_samples = int(post_ms * sampling_rate / 1000.0)
    
    window_start = r_idx - pre_samples
    window_end = r_idx + post_samples
    
    # Extract window with padding if needed
    window_length = pre_samples + post_samples
    aligned_beat = np.zeros((n_leads, window_length), dtype=beat_raw.dtype)
    
    # Calculate source and destination indices
    src_start = max(0, window_start)
    src_end = min(n_samples, window_end)
    dst_start = max(0, -window_start)
    dst_end = dst_start + (src_end - src_start)
    
    # Copy valid portion
    if src_start < src_end:
        aligned_beat[:, dst_start:dst_end] = beat_raw[:, src_start:src_end]
    
    # Resample if target_sampling_rate is specified and different
    if target_sampling_rate is not None and target_sampling_rate != sampling_rate:
        target_length = int((pre_ms + post_ms) * target_sampling_rate / 1000.0)
        
        # Resample each lead
        resampled_beat = np.zeros((n_leads, target_length), dtype=beat_raw.dtype)
        
        for lead_idx in range(n_leads):
            # Use scipy.signal.resample_poly for robust resampling
            # This uses FIR filtering + decimation/interpolation
            try:
                resampled_beat[lead_idx, :] = signal.resample_poly(
                    aligned_beat[lead_idx, :],
                    target_length,
                    window_length
                )
            except Exception as e:
                logger.warning(f"Resampling failed for lead {lead_idx}: {e}, using linear interpolation")
                # Fallback to linear interpolation
                original_indices = np.linspace(0, window_length - 1, window_length)
                target_indices = np.linspace(0, window_length - 1, target_length)
                resampled_beat[lead_idx, :] = np.interp(
                    target_indices,
                    original_indices,
                    aligned_beat[lead_idx, :]
                )
        
        aligned_beat = resampled_beat
        logger.info(f"Resampled from {sampling_rate} Hz to {target_sampling_rate} Hz: "
                   f"{window_length} -> {target_length} samples")
    else:
        target_length = window_length
    
    return aligned_beat
