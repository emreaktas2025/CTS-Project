"""
P-wave feature extraction for POAF prediction.

Extracts clinically relevant P-wave features from aligned median beats:
- P-wave duration per lead
- P-wave dispersion (max - min duration across leads)
- PR interval
- P-terminal force in V1 (PTF-V1)
- P-wave amplitude
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from typing import Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STANDARD_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def find_p_wave_onset_offset(
    lead_signal: np.ndarray,
    r_peak_idx: int,
    sampling_rate: float,
    search_window_ms: float = 400.0
) -> Tuple[Optional[int], Optional[int]]:
    """
    Find P-wave onset and offset in a single lead.
    
    Strategy:
    1. Search in the region before R-peak (typically 200-400ms before R)
    2. Use derivative and amplitude thresholds
    3. Find local minima/maxima to approximate onset/offset
    
    Args:
        lead_signal: 1D ECG signal (single lead)
        r_peak_idx: Index of R-peak
        sampling_rate: Sampling rate in Hz
        search_window_ms: Milliseconds before R-peak to search (default: 400ms)
        
    Returns:
        Tuple of (onset_idx, offset_idx) or (None, None) if not found
    """
    if r_peak_idx <= 0:
        return None, None
    
    # Search window: search_window_ms before R-peak
    search_samples = int(search_window_ms * sampling_rate / 1000.0)
    search_start = max(0, r_peak_idx - search_samples)
    search_end = r_peak_idx
    
    if search_end <= search_start:
        return None, None
    
    # Extract search region
    search_region = lead_signal[search_start:search_end]
    
    if len(search_region) < 10:
        return None, None
    
    # Compute derivative to find sharp transitions
    derivative = np.diff(search_region)
    
    # Find significant changes (P-wave boundaries)
    # Use adaptive threshold based on signal amplitude
    signal_std = np.std(search_region)
    if signal_std < 1e-6:
        return None, None
    
    # Threshold for derivative (P-wave onset/offset should have significant slope)
    deriv_threshold = 0.3 * signal_std
    
    # Find local extrema in the search region
    # P-wave typically has a peak (positive or negative depending on lead)
    # Look for the peak first, then find onset/offset around it
    
    # Find peaks in the search region
    min_distance = int(0.05 * sampling_rate)  # 50ms minimum between peaks
    if min_distance < 1:
        min_distance = 1
    
    peaks, properties = find_peaks(
        np.abs(search_region),
        height=np.percentile(np.abs(search_region), 50),
        distance=min_distance
    )
    
    if len(peaks) == 0:
        # No clear peak, try to find onset/offset using derivative
        # Onset: first significant positive derivative (going up)
        # Offset: last significant negative derivative (going down)
        onset_candidates = np.where(derivative > deriv_threshold)[0]
        offset_candidates = np.where(derivative < -deriv_threshold)[0]
        
        if len(onset_candidates) > 0 and len(offset_candidates) > 0:
            # Use first onset and last offset
            onset_idx = search_start + onset_candidates[0]
            offset_idx = search_start + offset_candidates[-1]
            
            # Ensure offset is before onset (sanity check)
            if offset_idx < onset_idx:
                return None, None
            
            return onset_idx, offset_idx
        else:
            return None, None
    
    # Use the largest peak as P-wave peak
    peak_heights = properties['peak_heights']
    max_peak_idx = np.argmax(peak_heights)
    p_peak_idx = peaks[max_peak_idx]
    p_peak_abs_idx = search_start + p_peak_idx
    
    # Find onset: go backwards from peak to find where signal starts rising
    onset_idx = p_peak_abs_idx
    for i in range(p_peak_idx, 0, -1):
        if derivative[i - 1] < deriv_threshold * 0.5:
            onset_idx = search_start + i
            break
    
    # Find offset: go forwards from peak to find where signal returns to baseline
    offset_idx = p_peak_abs_idx
    for i in range(p_peak_idx, len(search_region) - 1):
        if derivative[i] > -deriv_threshold * 0.5:
            offset_idx = search_start + i
            break
    
    # Ensure valid ordering
    if offset_idx <= onset_idx:
        return None, None
    
    return onset_idx, offset_idx


def extract_pwave_features(
    beat_aligned: np.ndarray,
    sampling_rate: float,
    r_peak_idx: Optional[int] = None
) -> Dict[str, float]:
    """
    Extract P-wave features from aligned median beat.
    
    Features extracted:
    1. P-wave duration in lead II (ms)
    2. P-wave duration in lead V1 (ms)
    3. P-wave dispersion: max(P duration) - min(P duration) across leads (ms)
    4. PR interval in lead II: P onset to QRS onset (ms)
    5. P-terminal force in V1 (PTF-V1): area of negative P-wave segment (mV·ms)
    6. P-wave amplitude in lead II (mV)
    7. P-wave amplitude in lead V1 (mV)
    
    Args:
        beat_aligned: Aligned beat array of shape (12, T)
        sampling_rate: Sampling rate in Hz
        r_peak_idx: Index of R-peak (if None, will estimate from middle)
        
    Returns:
        Dictionary of feature names and values
    """
    n_leads, n_samples = beat_aligned.shape
    
    # Estimate R-peak if not provided (assume it's in the middle of the window)
    if r_peak_idx is None:
        # For a window with pre_ms=300 and post_ms=500, R-peak should be at ~300ms from start
        # Assuming typical sampling rate, estimate R-peak position
        r_peak_idx = n_samples // 2  # Rough estimate
    
    features = {}
    
    # Lead indices
    lead_ii_idx = 1  # Lead II
    lead_v1_idx = 6  # Lead V1
    
    # Extract P-wave features for lead II
    p_onset_ii, p_offset_ii = find_p_wave_onset_offset(
        beat_aligned[lead_ii_idx, :],
        r_peak_idx,
        sampling_rate
    )
    
    if p_onset_ii is not None and p_offset_ii is not None:
        p_duration_ii = (p_offset_ii - p_onset_ii) * 1000.0 / sampling_rate  # ms
        features['p_duration_ii_ms'] = p_duration_ii
        
        # P-wave amplitude in lead II
        p_wave_segment_ii = beat_aligned[lead_ii_idx, p_onset_ii:p_offset_ii]
        if len(p_wave_segment_ii) > 0:
            features['p_amplitude_ii_mv'] = float(np.max(p_wave_segment_ii) - np.min(p_wave_segment_ii))
        else:
            features['p_amplitude_ii_mv'] = 0.0
    else:
        features['p_duration_ii_ms'] = 0.0
        features['p_amplitude_ii_mv'] = 0.0
    
    # Extract P-wave features for lead V1
    p_onset_v1, p_offset_v1 = find_p_wave_onset_offset(
        beat_aligned[lead_v1_idx, :],
        r_peak_idx,
        sampling_rate
    )
    
    if p_onset_v1 is not None and p_offset_v1 is not None:
        p_duration_v1 = (p_offset_v1 - p_onset_v1) * 1000.0 / sampling_rate  # ms
        features['p_duration_v1_ms'] = p_duration_v1
        
        # P-wave amplitude in lead V1
        p_wave_segment_v1 = beat_aligned[lead_v1_idx, p_onset_v1:p_offset_v1]
        if len(p_wave_segment_v1) > 0:
            features['p_amplitude_v1_mv'] = float(np.max(p_wave_segment_v1) - np.min(p_wave_segment_v1))
        else:
            features['p_amplitude_v1_mv'] = 0.0
        
        # P-terminal force in V1 (PTF-V1): area of negative P-wave segment
        negative_segment = p_wave_segment_v1[p_wave_segment_v1 < 0]
        if len(negative_segment) > 0:
            # Area = sum of negative values * time_per_sample
            time_per_sample = 1000.0 / sampling_rate  # ms
            ptf_v1 = float(np.sum(negative_segment) * time_per_sample)  # mV·ms
            features['ptf_v1_mvms'] = ptf_v1
        else:
            features['ptf_v1_mvms'] = 0.0
    else:
        features['p_duration_v1_ms'] = 0.0
        features['p_amplitude_v1_mv'] = 0.0
        features['ptf_v1_mvms'] = 0.0
    
    # P-wave dispersion: max duration - min duration across all leads
    p_durations = []
    for lead_idx in range(n_leads):
        p_onset, p_offset = find_p_wave_onset_offset(
            beat_aligned[lead_idx, :],
            r_peak_idx,
            sampling_rate
        )
        if p_onset is not None and p_offset is not None:
            p_duration = (p_offset - p_onset) * 1000.0 / sampling_rate
            p_durations.append(p_duration)
    
    if len(p_durations) > 0:
        features['p_dispersion_ms'] = float(np.max(p_durations) - np.min(p_durations))
    else:
        features['p_dispersion_ms'] = 0.0
    
    # PR interval: P onset to QRS onset (approximate QRS onset as R-peak - 40ms)
    if p_onset_ii is not None:
        qrs_onset_estimate = r_peak_idx - int(0.04 * sampling_rate)  # 40ms before R
        if qrs_onset_estimate > p_onset_ii:
            pr_interval = (qrs_onset_estimate - p_onset_ii) * 1000.0 / sampling_rate  # ms
            features['pr_interval_ms'] = pr_interval
        else:
            features['pr_interval_ms'] = 0.0
    else:
        features['pr_interval_ms'] = 0.0
    
    # Fill missing features with zeros
    required_features = [
        'p_duration_ii_ms', 'p_duration_v1_ms', 'p_dispersion_ms',
        'pr_interval_ms', 'ptf_v1_mvms', 'p_amplitude_ii_mv', 'p_amplitude_v1_mv'
    ]
    
    for feat_name in required_features:
        if feat_name not in features:
            features[feat_name] = 0.0
    
    return features


def extract_pwave_feature_vector(
    beat_aligned: np.ndarray,
    sampling_rate: float,
    r_peak_idx: Optional[int] = None
) -> np.ndarray:
    """
    Extract P-wave features as a feature vector.
    
    Args:
        beat_aligned: Aligned beat array of shape (12, T)
        sampling_rate: Sampling rate in Hz
        r_peak_idx: Index of R-peak (if None, will estimate)
        
    Returns:
        Feature vector of shape (F,) where F is the number of features
    """
    features = extract_pwave_features(beat_aligned, sampling_rate, r_peak_idx)
    
    # Convert to vector in fixed order
    feature_vector = np.array([
        features['p_duration_ii_ms'],
        features['p_duration_v1_ms'],
        features['p_dispersion_ms'],
        features['pr_interval_ms'],
        features['ptf_v1_mvms'],
        features['p_amplitude_ii_mv'],
        features['p_amplitude_v1_mv']
    ], dtype=np.float32)
    
    return feature_vector
