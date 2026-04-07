"""
Extract fiducial-based P-wave features from Philips XML repbeat elements.

Uses actual fiducial annotations (pdur, print, qonset) from XML instead of
signal processing estimates.
"""

import xml.etree.ElementTree as ET
import numpy as np
import base64
from typing import Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PHILIPS_NS = {"p": "http://www3.medical.philips.com"}

STANDARD_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def extract_fiducial_features_from_xml(xml_path: str) -> Dict[str, float]:
    """
    Extract fiducial-based P-wave features directly from XML repbeat elements.
    
    Features extracted:
    1. P-wave duration in Lead II (pdur, ms)
    2. P-wave duration in Lead V1 (pdur, ms)
    3. PR interval proxy in Lead II (print, ms) - or estimate from qonset
    4. P-wave amplitude in Lead II (from waveform, mV)
    5. P-wave amplitude in Lead V1 (from waveform, mV)
    6. P-terminal force in V1 (PTF-V1, mV·ms) - computed from waveform
    7. P-wave dispersion: std of pdur across leads (ms)
    
    Args:
        xml_path: Path to Philips XML file
        
    Returns:
        Dictionary of feature names and values
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ns = {"ns": PHILIPS_NS["p"]}
        
        # Get sampling rate
        signal_char = root.find(".//ns:signalcharacteristics", ns)
        if signal_char is not None:
            sampling_rate_elem = signal_char.find("ns:samplingrate", ns)
            sampling_rate = int(sampling_rate_elem.text.strip()) if sampling_rate_elem is not None and sampling_rate_elem.text else 500
        else:
            sampling_rate = 500
        
        # Extract fiducials from repbeat elements
        repbeats = root.findall(".//ns:repbeat", ns)
        
        if not repbeats:
            logger.warning(f"No repbeat elements found in {xml_path}")
            return _get_default_features()
        
        # Build dictionary of lead -> fiducials
        lead_fiducials = {}
        lead_waveforms = {}
        
        for repbeat in repbeats:
            lead_name = repbeat.get("leadname")
            if not lead_name:
                continue
            
            # Extract fiducials
            fiducials = {}
            for child in repbeat:
                tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                if tag == "waveform":
                    # Decode waveform for amplitude calculation
                    text = "".join(child.itertext())
                    if text:
                        try:
                            cleaned = text.strip().replace("\n", "").replace("\r", "").replace(" ", "")
                            raw = base64.b64decode(cleaned)
                            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
                            # Get resolution for scaling
                            resolution_elem = signal_char.find("ns:resolution", ns) if signal_char is not None else None
                            resolution = float(resolution_elem.text.strip()) if resolution_elem is not None and resolution_elem.text else 5.0
                            arr = arr * resolution  # Scale to physical units
                            lead_waveforms[lead_name] = arr
                        except:
                            pass
                else:
                    fiducials[tag] = child.text if child.text else None
            
            lead_fiducials[lead_name] = fiducials
        
        # Extract features
        features = {}
        
        # Helper function to safely convert fiducial values
        def safe_int(value, default=0):
            """Convert fiducial value to int, handling 'Invalid' strings."""
            if value is None:
                return default
            value_str = str(value).strip()
            if value_str.lower() in ['invalid', 'nan', 'none', '']:
                return default
            try:
                return int(value_str)
            except (ValueError, TypeError):
                return default
        
        # 1. P-wave duration in Lead II
        if "II" in lead_fiducials and "pdur" in lead_fiducials["II"]:
            pdur_ii = safe_int(lead_fiducials["II"]["pdur"], default=0)
            # Convert samples to ms
            features['p_duration_ii_ms'] = pdur_ii * 1000.0 / sampling_rate if pdur_ii > 0 else 0.0
        else:
            features['p_duration_ii_ms'] = 0.0
        
        # 2. P-wave duration in Lead V1
        if "V1" in lead_fiducials and "pdur" in lead_fiducials["V1"]:
            pdur_v1 = safe_int(lead_fiducials["V1"]["pdur"], default=0)
            features['p_duration_v1_ms'] = pdur_v1 * 1000.0 / sampling_rate if pdur_v1 > 0 else 0.0
        else:
            features['p_duration_v1_ms'] = 0.0
        
        # 3. PR interval proxy (use print from Lead II, or estimate from qonset)
        if "II" in lead_fiducials:
            if "print" in lead_fiducials["II"] and lead_fiducials["II"]["print"]:
                print_ii = safe_int(lead_fiducials["II"]["print"], default=0)
                features['pr_interval_ms'] = print_ii * 1000.0 / sampling_rate if print_ii > 0 else 0.0
            elif "qonset" in lead_fiducials["II"] and lead_fiducials["II"]["qonset"]:
                # Estimate PR: if we have qonset, PR ≈ qonset - (qonset - pdur) = pdur (rough)
                # Better: use qonset as QRS onset, estimate P onset from pdur
                qonset_ii = safe_int(lead_fiducials["II"]["qonset"], default=0)
                if "pdur" in lead_fiducials["II"]:
                    pdur_ii_samples = safe_int(lead_fiducials["II"]["pdur"], default=0)
                    # P onset ≈ qonset - pdur (rough estimate)
                    pr_interval_samples = qonset_ii  # QRS onset to start
                    features['pr_interval_ms'] = pr_interval_samples * 1000.0 / sampling_rate if pr_interval_samples > 0 else 0.0
                else:
                    features['pr_interval_ms'] = 0.0
            else:
                features['pr_interval_ms'] = 0.0
        else:
            features['pr_interval_ms'] = 0.0
        
        # 4. P-wave amplitude in Lead II (from waveform)
        if "II" in lead_waveforms:
            waveform_ii = lead_waveforms["II"]
            # Find P-wave region (before QRS, estimate from fiducials)
            if "II" in lead_fiducials and "qonset" in lead_fiducials["II"]:
                qonset_ii = safe_int(lead_fiducials["II"]["qonset"], default=0)
                if qonset_ii > 0 and "pdur" in lead_fiducials["II"]:
                    pdur_ii_samples = safe_int(lead_fiducials["II"]["pdur"], default=0)
                    if pdur_ii_samples > 0:
                        p_start = max(0, qonset_ii - pdur_ii_samples)
                        p_end = qonset_ii
                        if p_end > p_start and p_end <= len(waveform_ii):
                            p_segment = waveform_ii[p_start:p_end]
                            features['p_amplitude_ii_mv'] = float(np.max(p_segment) - np.min(p_segment))
                        else:
                            features['p_amplitude_ii_mv'] = 0.0
                    else:
                        features['p_amplitude_ii_mv'] = 0.0
                else:
                    features['p_amplitude_ii_mv'] = 0.0
            else:
                # Fallback: use first 40% of waveform as P-wave region estimate
                p_end = int(len(waveform_ii) * 0.4)
                p_segment = waveform_ii[:p_end]
                features['p_amplitude_ii_mv'] = float(np.max(p_segment) - np.min(p_segment))
        else:
            features['p_amplitude_ii_mv'] = 0.0
        
        # 5. P-wave amplitude in Lead V1
        if "V1" in lead_waveforms:
            waveform_v1 = lead_waveforms["V1"]
            if "V1" in lead_fiducials and "qonset" in lead_fiducials["V1"]:
                qonset_v1 = safe_int(lead_fiducials["V1"]["qonset"], default=0)
                if qonset_v1 > 0 and "pdur" in lead_fiducials["V1"]:
                    pdur_v1_samples = safe_int(lead_fiducials["V1"]["pdur"], default=0)
                    if pdur_v1_samples > 0:
                        p_start = max(0, qonset_v1 - pdur_v1_samples)
                        p_end = qonset_v1
                        if p_end > p_start and p_end <= len(waveform_v1):
                            p_segment = waveform_v1[p_start:p_end]
                            features['p_amplitude_v1_mv'] = float(np.max(p_segment) - np.min(p_segment))
                        else:
                            features['p_amplitude_v1_mv'] = 0.0
                    else:
                        features['p_amplitude_v1_mv'] = 0.0
                else:
                    features['p_amplitude_v1_mv'] = 0.0
            else:
                p_end = int(len(waveform_v1) * 0.4)
                p_segment = waveform_v1[:p_end]
                features['p_amplitude_v1_mv'] = float(np.max(p_segment) - np.min(p_segment))
        else:
            features['p_amplitude_v1_mv'] = 0.0
        
        # 6. P-terminal force in V1 (PTF-V1)
        if "V1" in lead_waveforms and "V1" in lead_fiducials:
            waveform_v1 = lead_waveforms["V1"]
            if "qonset" in lead_fiducials["V1"] and "pdur" in lead_fiducials["V1"]:
                qonset_v1 = safe_int(lead_fiducials["V1"]["qonset"], default=0)
                pdur_v1_samples = safe_int(lead_fiducials["V1"]["pdur"], default=0)
                if qonset_v1 > 0 and pdur_v1_samples > 0:
                    p_start = max(0, qonset_v1 - pdur_v1_samples)
                    p_end = qonset_v1
                    if p_end > p_start and p_end <= len(waveform_v1):
                        p_segment = waveform_v1[p_start:p_end]
                        # PTF-V1: area of negative P-wave segment
                        negative_segment = p_segment[p_segment < 0]
                        if len(negative_segment) > 0:
                            time_per_sample = 1000.0 / sampling_rate  # ms
                            features['ptf_v1_mvms'] = float(np.sum(negative_segment) * time_per_sample)
                        else:
                            features['ptf_v1_mvms'] = 0.0
                    else:
                        features['ptf_v1_mvms'] = 0.0
                else:
                    features['ptf_v1_mvms'] = 0.0
            else:
                features['ptf_v1_mvms'] = 0.0
        else:
            features['ptf_v1_mvms'] = 0.0
        
        # 7. P-wave dispersion: std of pdur across all leads
        pdur_values = []
        for lead_name in STANDARD_LEADS:
            if lead_name in lead_fiducials and "pdur" in lead_fiducials[lead_name]:
                pdur_samples = safe_int(lead_fiducials[lead_name]["pdur"], default=0)
                if pdur_samples > 0:  # Only include valid values
                    pdur_ms = pdur_samples * 1000.0 / sampling_rate
                    pdur_values.append(pdur_ms)
        
        if len(pdur_values) > 1:
            features['p_dispersion_ms'] = float(np.std(pdur_values))
        elif len(pdur_values) == 1:
            features['p_dispersion_ms'] = 0.0
        else:
            features['p_dispersion_ms'] = 0.0
        
        return features
        
    except Exception as e:
        # Don't log warnings for "Invalid" values - they're expected for some ECGs
        # These are handled gracefully by returning default zeros
        error_msg = str(e)
        if "Invalid" not in error_msg and "invalid literal" not in error_msg.lower():
            logger.warning(f"Error extracting fiducial features from {xml_path}: {e}")
        return _get_default_features()


def _get_default_features() -> Dict[str, float]:
    """Return default feature values when extraction fails."""
    return {
        'p_duration_ii_ms': 0.0,
        'p_duration_v1_ms': 0.0,
        'pr_interval_ms': 0.0,
        'p_amplitude_ii_mv': 0.0,
        'p_amplitude_v1_mv': 0.0,
        'ptf_v1_mvms': 0.0,
        'p_dispersion_ms': 0.0
    }


def extract_fiducial_feature_vector(xml_path: str) -> np.ndarray:
    """
    Extract fiducial-based features as a feature vector.
    
    Args:
        xml_path: Path to Philips XML file
        
    Returns:
        Feature vector of shape (7,) with features in fixed order:
        [p_duration_ii_ms, p_duration_v1_ms, pr_interval_ms, 
         p_amplitude_ii_mv, p_amplitude_v1_mv, ptf_v1_mvms, p_dispersion_ms]
    """
    features = extract_fiducial_features_from_xml(xml_path)
    
    feature_vector = np.array([
        features['p_duration_ii_ms'],
        features['p_duration_v1_ms'],
        features['pr_interval_ms'],
        features['p_amplitude_ii_mv'],
        features['p_amplitude_v1_mv'],
        features['ptf_v1_mvms'],
        features['p_dispersion_ms']
    ], dtype=np.float32)
    
    return feature_vector
