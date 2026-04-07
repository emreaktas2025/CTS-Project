"""
Comprehensive feature extraction from Philips XML files.

Extracts:
1. Fiducial-based P-wave features (7 features)
2. Cross-lead measurements (axes, rates, intervals, spatial vectors)
3. Per-lead P-wave features from all 12 leads
"""

import xml.etree.ElementTree as ET
import numpy as np
from typing import Dict, Optional
import logging

from .fiducial_features import extract_fiducial_features_from_xml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PHILIPS_NS = {"p": "http://www3.medical.philips.com"}

STANDARD_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def safe_float(value, default=0.0):
    """Safely convert value to float."""
    if value is None:
        return default
    value_str = str(value).strip()
    if value_str.lower() in ['invalid', 'nan', 'none', '', 'indeterminate']:
        return default
    try:
        return float(value_str)
    except (ValueError, TypeError):
        return default


def safe_int(value, default=0):
    """Safely convert value to int."""
    if value is None:
        return default
    value_str = str(value).strip()
    if value_str.lower() in ['invalid', 'nan', 'none', '']:
        return default
    try:
        return int(value_str)
    except (ValueError, TypeError):
        return default


def extract_cross_lead_features(xml_path: str) -> Dict[str, float]:
    """
    Extract cross-lead measurements from XML.
    
    Returns dictionary with ~30 features including:
    - P/QRS/T wave axes
    - Heart rates and variability
    - Intervals (PR, QRS, QT, QTc)
    - Spatial vectorcardiographic features
    - QT dispersion
    """
    features = {}
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ns = {"ns": PHILIPS_NS["p"]}
        
        # Get sampling rate for conversion
        signal_char = root.find(".//ns:signalcharacteristics", ns)
        if signal_char is not None:
            sampling_rate_elem = signal_char.find("ns:samplingrate", ns)
            sampling_rate = int(sampling_rate_elem.text.strip()) if sampling_rate_elem is not None and sampling_rate_elem.text else 500
        else:
            sampling_rate = 500
        
        # Find crossleadmeasurements
        cross_lead = root.find(".//ns:crossleadmeasurements", ns)
        if cross_lead is None:
            return _get_default_cross_lead_features()
        
        # P-wave axes
        features['p_front_axis'] = safe_float(cross_lead.findtext("ns:pfrontaxis", default="0", namespaces=ns))
        features['p_horiz_axis'] = safe_float(cross_lead.findtext("ns:phorizaxis", default="0", namespaces=ns))
        
        # QRS axes
        features['qrs_front_axis'] = safe_float(cross_lead.findtext("ns:qrsfrontaxis", default="0", namespaces=ns))
        features['qrs_horiz_axis'] = safe_float(cross_lead.findtext("ns:qrshorizaxis", default="0", namespaces=ns))
        
        # T-wave axes
        features['t_front_axis'] = safe_float(cross_lead.findtext("ns:tfrontaxis", default="0", namespaces=ns))
        features['t_horiz_axis'] = safe_float(cross_lead.findtext("ns:thorizaxis", default="0", namespaces=ns))
        
        # ST segment axes
        features['st_front_axis'] = safe_float(cross_lead.findtext("ns:stfrontaxis", default="0", namespaces=ns))
        st_horiz = cross_lead.findtext("ns:sthorizaxis", default="0", namespaces=ns)
        features['st_horiz_axis'] = safe_float(st_horiz) if st_horiz and st_horiz.lower() != 'indeterminate' else 0.0
        
        # Heart rates
        features['atrial_rate'] = safe_float(cross_lead.findtext("ns:atrialrate", default="0", namespaces=ns))
        features['mean_vent_rate'] = safe_float(cross_lead.findtext("ns:meanventrate", default="0", namespaces=ns))
        features['low_vent_rate'] = safe_float(cross_lead.findtext("ns:lowventrate", default="0", namespaces=ns))
        features['high_vent_rate'] = safe_float(cross_lead.findtext("ns:highventrate", default="0", namespaces=ns))
        
        # Intervals (convert from samples to ms)
        mean_print = safe_int(cross_lead.findtext("ns:meanprint", default="0", namespaces=ns))
        features['mean_pr_interval_ms'] = mean_print * 1000.0 / sampling_rate if mean_print > 0 else 0.0
        
        mean_prseg = safe_int(cross_lead.findtext("ns:meanprseg", default="0", namespaces=ns))
        features['mean_pr_seg_ms'] = mean_prseg * 1000.0 / sampling_rate if mean_prseg > 0 else 0.0
        
        mean_qrsdur = safe_int(cross_lead.findtext("ns:meanqrsdur", default="0", namespaces=ns))
        features['mean_qrs_dur_ms'] = mean_qrsdur * 1000.0 / sampling_rate if mean_qrsdur > 0 else 0.0
        
        mean_qtint = safe_int(cross_lead.findtext("ns:meanqtint", default="0", namespaces=ns))
        features['mean_qt_interval_ms'] = mean_qtint * 1000.0 / sampling_rate if mean_qtint > 0 else 0.0
        
        mean_qtc = safe_int(cross_lead.findtext("ns:meanqtc", default="0", namespaces=ns))
        features['mean_qtc_ms'] = mean_qtc * 1000.0 / sampling_rate if mean_qtc > 0 else 0.0
        
        # QT dispersion
        qt_disp = safe_int(cross_lead.findtext("ns:qtintdispersion", default="0", namespaces=ns))
        features['qt_dispersion_ms'] = qt_disp * 1000.0 / sampling_rate if qt_disp > 0 else 0.0
        
        # Spatial P-wave vectors (transverse plane)
        features['trans_p_init_angle'] = safe_float(cross_lead.findtext("ns:transpinitangle", default="0", namespaces=ns))
        features['trans_p_max_angle'] = safe_float(cross_lead.findtext("ns:transpmaxangle", default="0", namespaces=ns))
        features['trans_p_max_mag'] = safe_float(cross_lead.findtext("ns:transpmaxmag", default="0", namespaces=ns))
        features['trans_p_term_angle'] = safe_float(cross_lead.findtext("ns:transptermangle", default="0", namespaces=ns))
        features['trans_p_term_mag'] = safe_float(cross_lead.findtext("ns:transptermmag", default="0", namespaces=ns))
        
        # Spatial QRS vectors
        features['trans_qrs_max_angle'] = safe_float(cross_lead.findtext("ns:transqrsmaxangle", default="0", namespaces=ns))
        features['trans_qrs_max_mag'] = safe_float(cross_lead.findtext("ns:transqrsmaxmag", default="0", namespaces=ns))
        
        # Spatial T-wave vectors
        features['trans_t_max_angle'] = safe_float(cross_lead.findtext("ns:transtmaxangle", default="0", namespaces=ns))
        features['trans_t_max_mag'] = safe_float(cross_lead.findtext("ns:transtmaxmag", default="0", namespaces=ns))
        
        # Frontal plane P-wave vectors
        features['front_p_max_angle'] = safe_float(cross_lead.findtext("ns:frontpmaxangle", default="0", namespaces=ns))
        features['front_p_max_mag'] = safe_float(cross_lead.findtext("ns:frontpmaxmag", default="0", namespaces=ns))
        
        # Rhythm characteristics
        features['ectopic_rhythm'] = safe_int(cross_lead.findtext("ns:ectopicrhythm", default="0", namespaces=ns))
        features['number_of_complexes'] = safe_int(cross_lead.findtext("ns:numberofcomplexes", default="0", namespaces=ns))
        
        # I40 axis (40ms into QRS)
        features['i40_front_axis'] = safe_float(cross_lead.findtext("ns:i40frontaxis", default="0", namespaces=ns))
        features['i40_horiz_axis'] = safe_float(cross_lead.findtext("ns:i40horizaxis", default="0", namespaces=ns))
        
        # T40 axis (40ms into T-wave)
        features['t40_front_axis'] = safe_float(cross_lead.findtext("ns:t40frontaxis", default="0", namespaces=ns))
        features['t40_horiz_axis'] = safe_float(cross_lead.findtext("ns:t40horizaxis", default="0", namespaces=ns))
        
        return features
        
    except Exception as e:
        logger.warning(f"Error extracting cross-lead features from {xml_path}: {e}")
        return _get_default_cross_lead_features()


def extract_per_lead_pwave_features(xml_path: str) -> Dict[str, float]:
    """
    Extract P-wave features from all 12 leads.
    
    Returns dictionary with statistics across leads:
    - Mean/std/max/min P-duration
    - Mean/std/max/min P-amplitude
    - Mean/std P-area
    - P-wave features from key leads (II, III, aVF, V1, V2)
    """
    features = {}
    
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
        
        # Extract from leadmeasurements
        lead_measurements = root.findall(".//ns:leadmeasurement", ns)
        
        p_durations = []
        p_amplitudes = []
        p_areas = []
        
        lead_features = {}
        
        for lead_meas in lead_measurements:
            lead_name = lead_meas.get("leadname")
            if not lead_name or lead_name not in STANDARD_LEADS:
                continue
            
            # Extract P-wave measurements
            pamp = safe_int(lead_meas.findtext("ns:pamp", default="0", namespaces=ns))
            pdur = safe_int(lead_meas.findtext("ns:pdur", default="0", namespaces=ns))
            parea = safe_int(lead_meas.findtext("ns:parea", default="0", namespaces=ns))
            
            # Convert to physical units
            resolution_elem = signal_char.find("ns:resolution", ns) if signal_char is not None else None
            resolution = float(resolution_elem.text.strip()) if resolution_elem is not None and resolution_elem.text else 5.0
            
            if pdur > 0:
                pdur_ms = pdur * 1000.0 / sampling_rate
                p_durations.append(pdur_ms)
                lead_features[f'p_dur_{lead_name.lower()}_ms'] = pdur_ms
            
            if pamp != 0:
                pamp_mv = pamp * resolution / 1000.0  # Convert to mV
                p_amplitudes.append(abs(pamp_mv))
                lead_features[f'p_amp_{lead_name.lower()}_mv'] = abs(pamp_mv)
            
            if parea != 0:
                parea_mvms = parea * resolution * 1000.0 / sampling_rate / 1000.0  # Convert to mV·ms
                p_areas.append(abs(parea_mvms))
        
        # Statistics across all leads
        if len(p_durations) > 0:
            features['p_dur_mean_ms'] = float(np.mean(p_durations))
            features['p_dur_std_ms'] = float(np.std(p_durations)) if len(p_durations) > 1 else 0.0
            features['p_dur_max_ms'] = float(np.max(p_durations))
            features['p_dur_min_ms'] = float(np.min(p_durations))
        else:
            features['p_dur_mean_ms'] = 0.0
            features['p_dur_std_ms'] = 0.0
            features['p_dur_max_ms'] = 0.0
            features['p_dur_min_ms'] = 0.0
        
        if len(p_amplitudes) > 0:
            features['p_amp_mean_mv'] = float(np.mean(p_amplitudes))
            features['p_amp_std_mv'] = float(np.std(p_amplitudes)) if len(p_amplitudes) > 1 else 0.0
            features['p_amp_max_mv'] = float(np.max(p_amplitudes))
            features['p_amp_min_mv'] = float(np.min(p_amplitudes))
        else:
            features['p_amp_mean_mv'] = 0.0
            features['p_amp_std_mv'] = 0.0
            features['p_amp_max_mv'] = 0.0
            features['p_amp_min_mv'] = 0.0
        
        if len(p_areas) > 0:
            features['p_area_mean_mvms'] = float(np.mean(p_areas))
            features['p_area_std_mvms'] = float(np.std(p_areas)) if len(p_areas) > 1 else 0.0
        else:
            features['p_area_mean_mvms'] = 0.0
            features['p_area_std_mvms'] = 0.0
        
        # Key lead features (II, III, aVF, V1, V2)
        for lead in ['II', 'III', 'aVF', 'V1', 'V2']:
            lead_key = lead.lower()
            features[f'p_dur_{lead_key}_ms'] = lead_features.get(f'p_dur_{lead_key}_ms', 0.0)
            features[f'p_amp_{lead_key}_mv'] = lead_features.get(f'p_amp_{lead_key}_mv', 0.0)
        
        return features
        
    except Exception as e:
        logger.warning(f"Error extracting per-lead P-wave features from {xml_path}: {e}")
        return _get_default_per_lead_features()


def _get_default_cross_lead_features() -> Dict[str, float]:
    """Return default cross-lead features."""
    return {
        'p_front_axis': 0.0, 'p_horiz_axis': 0.0,
        'qrs_front_axis': 0.0, 'qrs_horiz_axis': 0.0,
        't_front_axis': 0.0, 't_horiz_axis': 0.0,
        'st_front_axis': 0.0, 'st_horiz_axis': 0.0,
        'atrial_rate': 0.0, 'mean_vent_rate': 0.0,
        'low_vent_rate': 0.0, 'high_vent_rate': 0.0,
        'mean_pr_interval_ms': 0.0, 'mean_pr_seg_ms': 0.0,
        'mean_qrs_dur_ms': 0.0, 'mean_qt_interval_ms': 0.0,
        'mean_qtc_ms': 0.0, 'qt_dispersion_ms': 0.0,
        'trans_p_init_angle': 0.0, 'trans_p_max_angle': 0.0,
        'trans_p_max_mag': 0.0, 'trans_p_term_angle': 0.0,
        'trans_p_term_mag': 0.0,
        'trans_qrs_max_angle': 0.0, 'trans_qrs_max_mag': 0.0,
        'trans_t_max_angle': 0.0, 'trans_t_max_mag': 0.0,
        'front_p_max_angle': 0.0, 'front_p_max_mag': 0.0,
        'ectopic_rhythm': 0.0, 'number_of_complexes': 0.0,
        'i40_front_axis': 0.0, 'i40_horiz_axis': 0.0,
        't40_front_axis': 0.0, 't40_horiz_axis': 0.0,
    }


def _get_default_per_lead_features() -> Dict[str, float]:
    """Return default per-lead features."""
    features = {
        'p_dur_mean_ms': 0.0, 'p_dur_std_ms': 0.0,
        'p_dur_max_ms': 0.0, 'p_dur_min_ms': 0.0,
        'p_amp_mean_mv': 0.0, 'p_amp_std_mv': 0.0,
        'p_amp_max_mv': 0.0, 'p_amp_min_mv': 0.0,
        'p_area_mean_mvms': 0.0, 'p_area_std_mvms': 0.0,
    }
    for lead in ['ii', 'iii', 'avf', 'v1', 'v2']:
        features[f'p_dur_{lead}_ms'] = 0.0
        features[f'p_amp_{lead}_mv'] = 0.0
    return features


def extract_comprehensive_features(xml_path: str) -> Dict[str, float]:
    """
    Extract all features from XML: fiducial + cross-lead + per-lead.
    
    Returns combined dictionary with ~50+ features.
    """
    # Fiducial features (7)
    fiducial = extract_fiducial_features_from_xml(xml_path)
    
    # Cross-lead features (~30)
    cross_lead = extract_cross_lead_features(xml_path)
    
    # Per-lead P-wave features (~20)
    per_lead = extract_per_lead_pwave_features(xml_path)
    
    # Combine all
    all_features = {**fiducial, **cross_lead, **per_lead}
    
    return all_features


def extract_comprehensive_feature_vector(xml_path: str) -> np.ndarray:
    """
    Extract all features as a fixed-size feature vector.
    
    Returns:
        Feature vector of shape (N,) where N ~ 57 features
    """
    features = extract_comprehensive_features(xml_path)
    
    # Define fixed order for consistency
    feature_order = [
        # Fiducial features (7)
        'p_duration_ii_ms', 'p_duration_v1_ms', 'pr_interval_ms',
        'p_amplitude_ii_mv', 'p_amplitude_v1_mv', 'ptf_v1_mvms', 'p_dispersion_ms',
        # Cross-lead axes (8)
        'p_front_axis', 'p_horiz_axis',
        'qrs_front_axis', 'qrs_horiz_axis',
        't_front_axis', 't_horiz_axis',
        'st_front_axis', 'st_horiz_axis',
        # Heart rates (4)
        'atrial_rate', 'mean_vent_rate', 'low_vent_rate', 'high_vent_rate',
        # Intervals (6)
        'mean_pr_interval_ms', 'mean_pr_seg_ms', 'mean_qrs_dur_ms',
        'mean_qt_interval_ms', 'mean_qtc_ms', 'qt_dispersion_ms',
        # Spatial vectors (10)
        'trans_p_init_angle', 'trans_p_max_angle', 'trans_p_max_mag',
        'trans_p_term_angle', 'trans_p_term_mag',
        'trans_qrs_max_angle', 'trans_qrs_max_mag',
        'trans_t_max_angle', 'trans_t_max_mag',
        'front_p_max_angle', 'front_p_max_mag',
        # Rhythm (2)
        'ectopic_rhythm', 'number_of_complexes',
        # I40/T40 axes (4)
        'i40_front_axis', 'i40_horiz_axis',
        't40_front_axis', 't40_horiz_axis',
        # Per-lead statistics (10)
        'p_dur_mean_ms', 'p_dur_std_ms', 'p_dur_max_ms', 'p_dur_min_ms',
        'p_amp_mean_mv', 'p_amp_std_mv', 'p_amp_max_mv', 'p_amp_min_mv',
        'p_area_mean_mvms', 'p_area_std_mvms',
        # Key leads (10)
        'p_dur_ii_ms', 'p_amp_ii_mv',
        'p_dur_iii_ms', 'p_amp_iii_mv',
        'p_dur_avf_ms', 'p_amp_avf_mv',
        'p_dur_v1_ms', 'p_amp_v1_mv',
        'p_dur_v2_ms', 'p_amp_v2_mv',
    ]
    
    feature_vector = np.array([features.get(key, 0.0) for key in feature_order], dtype=np.float32)
    
    return feature_vector

