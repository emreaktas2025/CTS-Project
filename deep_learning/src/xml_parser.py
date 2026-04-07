"""
XML Parser for Philips ECG XML files.

Extracts 12-lead ECG waveforms from Philips XML format and converts to numpy arrays.

Handles:
- mainwaveformformat + waveform elements (CTS XMLs)
- repbeat elements with leadname attributes (primary source)
- optional older rhythmdata paths (fallback)
"""

import xml.etree.ElementTree as ET
import base64
import numpy as np
from typing import Tuple, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PHILIPS_NS = {"p": "http://www3.medical.philips.com"}

STANDARD_LEADS: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def _decode_base64_waveform(text: str) -> np.ndarray:
    """
    Decode base64-like waveform text to float32 array of samples.
    """
    try:
        cleaned = (
            text.strip()
            .replace("\n", "")
            .replace("\r", "")
            .replace(" ", "")
        )
        raw = base64.b64decode(cleaned)
        arr = np.frombuffer(raw, dtype="<i2")  # little-endian 16-bit signed
        return arr.astype(np.float32)
    except Exception as e:
        logger.warning(f"Error decoding waveform: {e}")
        return np.array([], dtype=np.float32)


def _parse_repbeat_waveforms(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """
    Parse waveforms from repbeat elements (PRIMARY METHOD).
    
    This is the most reliable method because:
    - repbeat elements have explicit leadname attributes
    - All 12 leads are present even if mainwaveformformat is incomplete
    - Works for both CTS-style and legacy XMLs
    """
    metadata: Dict = {}
    ns = {"ns": PHILIPS_NS["p"]}

    # Get sampling rate and resolution
    signal_char = root.find(".//ns:signalcharacteristics", ns)
    if signal_char is not None:
        sampling_rate_elem = signal_char.find("ns:samplingrate", ns)
        if sampling_rate_elem is not None and sampling_rate_elem.text:
            metadata["sampling_rate"] = int(sampling_rate_elem.text.strip())
        else:
            metadata["sampling_rate"] = 500
        
        resolution_elem = signal_char.find("ns:resolution", ns)
        if resolution_elem is not None and resolution_elem.text:
            metadata["resolution"] = float(resolution_elem.text.strip())
        else:
            metadata["resolution"] = 5.0
    else:
        metadata["sampling_rate"] = 500
        metadata["resolution"] = 5.0

    # Extract waveforms from repbeat elements
    repbeats = root.findall(".//ns:repbeat", ns)
    
    if not repbeats:
        raise ValueError("No repbeat elements found")

    waveforms: Dict[str, np.ndarray] = {}
    lead_order_from_repbeat = []

    for repbeat in repbeats:
        lead_name = repbeat.get("leadname")
        if not lead_name:
            continue
        
        wf_elem = repbeat.find("ns:waveform", ns)
        if wf_elem is not None and wf_elem.text:
            text = "".join(wf_elem.itertext())
            arr = _decode_base64_waveform(text)
            if arr.size > 0:
                waveforms[lead_name] = arr
                lead_order_from_repbeat.append(lead_name)

    if not waveforms:
        raise ValueError("No waveforms found in repbeat elements")

    # Ensure all waveforms have same length
    lengths = [waveforms[l].shape[0] for l in waveforms]
    n_samples = min(lengths)
    if n_samples == 0:
        raise ValueError("All decoded waveforms are empty")

    # Build output array with standard 12-lead order
    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    missing = []
    available = []

    for i, lead in enumerate(STANDARD_LEADS):
        if lead in waveforms:
            out[i] = waveforms[lead][:n_samples]
            available.append(lead)
        else:
            missing.append(lead)

    if missing:
        logger.warning(f"Missing leads: {missing}. Available: {available}")

    # Scale by resolution
    out *= metadata["resolution"]

    metadata["n_samples"] = n_samples
    metadata["available_leads"] = available
    metadata["lead_order_from_repbeat"] = lead_order_from_repbeat
    metadata["actual_lengths"] = [waveforms[l].shape[0] for l in available if l in waveforms]

    return out, metadata


def _parse_main_waveforms(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """
    Parse Philips CTS-style XML using mainwaveformformat + waveform elements.
    
    NOTE: This method is less reliable because mainwaveformformat may be incomplete.
    We prefer _parse_repbeat_waveforms() which uses leadname attributes.
    """
    metadata: Dict = {}

    # sampling rate
    fs_elem = root.find(".//p:samplingrate", PHILIPS_NS)
    fs = int(fs_elem.text.strip()) if fs_elem is not None and fs_elem.text else 500
    metadata["sampling_rate"] = fs

    # resolution
    res_elem = root.find(".//p:resolution", PHILIPS_NS)
    resolution = float(res_elem.text.strip()) if res_elem is not None and res_elem.text else 5.0
    metadata["resolution"] = resolution

    # lead order from mainwaveformformat
    mwf = root.find(".//p:mainwaveformformat", PHILIPS_NS)
    if mwf is None or not mwf.text:
        raise ValueError("mainwaveformformat missing or empty")

    lead_order = mwf.text.strip().split()
    metadata["lead_order"] = lead_order

    # Find waveform elements
    # They might be direct children or in repbeat
    wave_elems = root.findall(".//p:waveform", PHILIPS_NS)
    
    # If we have repbeat elements, prefer those (they have leadname attributes)
    repbeats = root.findall(".//p:repbeat", PHILIPS_NS)
    if repbeats:
        logger.info("Found repbeat elements, using repbeat parser instead")
        raise ValueError("Use repbeat parser")

    if len(wave_elems) != len(lead_order):
        logger.warning(
            f"mainwaveformformat lists {len(lead_order)} leads but found {len(wave_elems)} waveform elements. "
            "Falling back to repbeat parser."
        )
        raise ValueError("Waveform count mismatch")

    # decode each lead
    lead_signals = []
    actual_lengths = []
    for w in wave_elems:
        text = "".join(w.itertext())
        arr = _decode_base64_waveform(text)
        if arr.size == 0:
            raise ValueError("Empty waveform after decode")
        lead_signals.append(arr)
        actual_lengths.append(arr.shape[0])

    # ensure all same length
    n_samples = min(actual_lengths)
    if n_samples == 0:
        raise ValueError("All decoded waveforms are empty")
    lead_signals = [ls[:n_samples] for ls in lead_signals]

    ecg = np.stack(lead_signals, axis=0)  # (n_leads, n_samples)
    metadata["n_samples"] = n_samples

    # map to standard 12-lead order
    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    missing = []
    for i, lead in enumerate(STANDARD_LEADS):
        if lead in lead_order:
            src_idx = lead_order.index(lead)
            out[i] = ecg[src_idx]
        else:
            missing.append(lead)

    if missing:
        logger.warning(f"Missing leads in mainwaveformformat: {missing}")

    # scale by resolution
    out *= resolution

    metadata["actual_lengths"] = actual_lengths
    metadata["available_leads"] = lead_order
    return out, metadata


def _parse_legacy_rhythmdata(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """
    Fallback: old-style rhythmdata parser (last resort).
    """
    metadata: Dict = {}
    ns = {"ns": PHILIPS_NS["p"]}

    signal_char = root.find(".//ns:signalcharacteristics", ns)
    if signal_char is not None:
        sampling_rate_elem = signal_char.find("ns:samplingrate", ns)
        if sampling_rate_elem is not None and sampling_rate_elem.text:
            metadata["sampling_rate"] = int(sampling_rate_elem.text.strip())
        else:
            metadata["sampling_rate"] = 500
        resolution_elem = signal_char.find("ns:resolution", ns)
        if resolution_elem is not None and resolution_elem.text:
            metadata["resolution"] = float(resolution_elem.text.strip())
        else:
            metadata["resolution"] = 5.0
    else:
        metadata["sampling_rate"] = 500
        metadata["resolution"] = 5.0

    waveforms: Dict[str, np.ndarray] = {}

    rhythm_data = root.find(".//ns:rhythmdata", ns)
    if rhythm_data is not None:
        for lead_elem in rhythm_data.findall("ns:leaddata", ns):
            lead_name = lead_elem.get("leadname")
            if not lead_name:
                continue
            wf_elem = lead_elem.find("ns:waveform", ns)
            if wf_elem is not None and wf_elem.text:
                text = "".join(wf_elem.itertext())
                arr = _decode_base64_waveform(text)
                if arr.size > 0:
                    waveforms[lead_name] = arr

    if not waveforms:
        raise ValueError("No waveforms found in rhythmdata")

    lengths = [waveforms[l].shape[0] for l in waveforms]
    n_samples = min(lengths)
    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    missing = []

    for i, lead in enumerate(STANDARD_LEADS):
        if lead in waveforms:
            out[i] = waveforms[lead][:n_samples]
        else:
            missing.append(lead)

    if missing:
        logger.warning(f"Missing leads in legacy XML: {missing}")

    out *= metadata["resolution"]
    metadata["n_samples"] = n_samples
    metadata["available_leads"] = list(waveforms.keys())
    return out, metadata


def parse_philips_xml(xml_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Main entry point.
    
    Strategy:
    1. Try repbeat parser first (most reliable - has leadname attributes)
    2. Try mainwaveformformat parser (if no repbeat)
    3. Fall back to rhythmdata parser (legacy)
    
    Returns:
        ecg: np.ndarray, shape (12, n_samples), scaled by resolution
        metadata: dict with sampling_rate, resolution, lead_order, etc.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # PRIMARY: Try repbeat parser (most reliable)
        try:
            ecg, meta = _parse_repbeat_waveforms(root)
            return ecg, meta
        except Exception as e:
            logger.debug(f"Repbeat parser failed for {xml_path}: {e}")

        # SECONDARY: Try mainwaveformformat parser
        try:
            ecg, meta = _parse_main_waveforms(root)
            return ecg, meta
        except Exception as e:
            logger.debug(f"Mainwaveformformat parser failed for {xml_path}: {e}")

        # FALLBACK: Try legacy rhythmdata parser
        try:
            ecg, meta = _parse_legacy_rhythmdata(root)
            return ecg, meta
        except Exception as e:
            logger.error(f"All parsers failed for {xml_path}: {e}")

        # If all fail, return zeros
        return np.zeros((12, 1), dtype=np.float32), {"error": "All parsers failed"}

    except Exception as e:
        logger.error(f"Error parsing XML file {xml_path}: {e}")
        return np.zeros((12, 1), dtype=np.float32), {"error": str(e)}


def load_median_beat_from_xml(xml_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Load median beat from Philips XML file.
    
    This function specifically extracts the repbeat (representative/median beat)
    from the XML, which is already an averaged beat for each lead.
    
    Args:
        xml_path: Path to Philips XML file
        
    Returns:
        Tuple of:
        - beat_raw: np.ndarray, shape (12, L) in physical units (µV or mV)
        - metadata: dict with sampling_rate, resolution, available_leads, etc.
    """
    # Use the existing parser which already prefers repbeat
    ecg, metadata = parse_philips_xml(xml_path)
    
    # The repbeat parser already extracts median beats, so we can return directly
    # If the parser used mainwaveformformat, we still return it (it's the full waveform)
    # The caller will handle R-peak alignment
    
    return ecg, metadata


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        xml_path = sys.argv[1]
        ecg, meta = parse_philips_xml(xml_path)
        print("Shape:", ecg.shape)
        print("Meta:", meta)
        print("Lead means:", ecg.mean(axis=1))
    else:
        print("Usage: python xml_parser.py <xml_path>")
