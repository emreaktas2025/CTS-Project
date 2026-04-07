"""
Philips ECG XML Parser.

Extracts 12-lead median beat (repbeat) waveforms from Philips XML format.
3-tier fallback: repbeat → mainwaveformformat → rhythmdata.

Key fix: reads sampling rate and resolution from <repbeats> element attributes
(not <signalcharacteristics>) since repbeats may have different values.
"""
import base64
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import resample

logger = logging.getLogger(__name__)

PHILIPS_NS = {"ns": "http://www3.medical.philips.com"}

STANDARD_LEADS: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def _decode_base64_waveform(text: str) -> np.ndarray:
    """Decode base64 little-endian int16 waveform to float32."""
    try:
        cleaned = text.strip().replace("\n", "").replace("\r", "").replace(" ", "")
        raw = base64.b64decode(cleaned)
        return np.frombuffer(raw, dtype="<i2").astype(np.float32)
    except Exception as e:
        logger.debug(f"Waveform decode error: {e}")
        return np.array([], dtype=np.float32)


def _get_signal_characteristics(root: ET.Element) -> Tuple[int, float]:
    """Fallback: read sampling rate and resolution from signalcharacteristics."""
    ns = PHILIPS_NS
    sc = root.find(".//ns:signalcharacteristics", ns)
    sr, res = 500, 5.0
    if sc is not None:
        sr_elem = sc.find("ns:samplingrate", ns)
        if sr_elem is not None and sr_elem.text:
            sr = int(sr_elem.text.strip())
        res_elem = sc.find("ns:resolution", ns)
        if res_elem is not None and res_elem.text:
            res = float(res_elem.text.strip())
    return sr, res


def _parse_repbeat_waveforms(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """
    PRIMARY: Extract median beats from <repbeat> elements.

    Reads samplespersec and resolution from the <repbeats> parent element
    attributes, which may differ from <signalcharacteristics>.
    """
    ns = PHILIPS_NS

    # Try to get repbeats-level attributes first
    repbeats_elem = root.find(".//ns:repbeats", ns)
    if repbeats_elem is not None:
        sr = int(repbeats_elem.get("samplespersec", "0"))
        res = float(repbeats_elem.get("resolution", "0"))
        # Fallback to signalcharacteristics if attributes are missing/zero
        if sr == 0 or res == 0:
            sr_fallback, res_fallback = _get_signal_characteristics(root)
            if sr == 0:
                sr = sr_fallback
            if res == 0:
                res = res_fallback
    else:
        sr, res = _get_signal_characteristics(root)

    repbeats = root.findall(".//ns:repbeat", ns)
    if not repbeats:
        raise ValueError("No repbeat elements found")

    waveforms: Dict[str, np.ndarray] = {}
    for rb in repbeats:
        lead_name = rb.get("leadname")
        if not lead_name:
            continue
        wf_elem = rb.find("ns:waveform", ns)
        if wf_elem is not None and wf_elem.text:
            text = "".join(wf_elem.itertext())
            arr = _decode_base64_waveform(text)
            if arr.size > 0:
                waveforms[lead_name] = arr

    if not waveforms:
        raise ValueError("No waveforms decoded from repbeat elements")

    n_samples = min(w.shape[0] for w in waveforms.values())
    if n_samples == 0:
        raise ValueError("All repbeat waveforms are empty")

    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    available = []
    for i, lead in enumerate(STANDARD_LEADS):
        if lead in waveforms:
            out[i] = waveforms[lead][:n_samples]
            available.append(lead)

    out *= res  # Scale to physical units

    metadata = {
        "sampling_rate": sr,
        "resolution": res,
        "n_samples": n_samples,
        "available_leads": available,
        "parser": "repbeat",
    }
    return out, metadata


def _parse_main_waveforms(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """SECONDARY: Parse from mainwaveformformat + waveform elements."""
    sr, res = _get_signal_characteristics(root)
    ns = PHILIPS_NS

    mwf = root.find(".//ns:mainwaveformformat", ns)
    if mwf is None or not mwf.text:
        raise ValueError("mainwaveformformat missing")

    # If repbeat exists, prefer that parser
    if root.findall(".//ns:repbeat", ns):
        raise ValueError("repbeat elements exist — use repbeat parser")

    lead_order = mwf.text.strip().split()
    wave_elems = root.findall(".//ns:waveform", ns)

    if len(wave_elems) != len(lead_order):
        raise ValueError(f"Lead count mismatch: {len(lead_order)} vs {len(wave_elems)}")

    signals = []
    for w in wave_elems:
        text = "".join(w.itertext())
        arr = _decode_base64_waveform(text)
        if arr.size == 0:
            raise ValueError("Empty waveform")
        signals.append(arr)

    n_samples = min(s.shape[0] for s in signals)
    signals = [s[:n_samples] for s in signals]
    ecg = np.stack(signals, axis=0)

    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    for i, lead in enumerate(STANDARD_LEADS):
        if lead in lead_order:
            out[i] = ecg[lead_order.index(lead)]

    out *= res

    return out, {"sampling_rate": sr, "resolution": res, "n_samples": n_samples,
                 "available_leads": lead_order, "parser": "mainwaveform"}


def _parse_legacy_rhythmdata(root: ET.Element) -> Tuple[np.ndarray, Dict]:
    """FALLBACK: Parse from rhythmdata/leaddata elements."""
    sr, res = _get_signal_characteristics(root)
    ns = PHILIPS_NS

    rhythm = root.find(".//ns:rhythmdata", ns)
    if rhythm is None:
        raise ValueError("No rhythmdata found")

    waveforms: Dict[str, np.ndarray] = {}
    for ld in rhythm.findall("ns:leaddata", ns):
        name = ld.get("leadname")
        if not name:
            continue
        wf = ld.find("ns:waveform", ns)
        if wf is not None and wf.text:
            arr = _decode_base64_waveform("".join(wf.itertext()))
            if arr.size > 0:
                waveforms[name] = arr

    if not waveforms:
        raise ValueError("No waveforms in rhythmdata")

    n_samples = min(w.shape[0] for w in waveforms.values())
    out = np.zeros((len(STANDARD_LEADS), n_samples), dtype=np.float32)
    for i, lead in enumerate(STANDARD_LEADS):
        if lead in waveforms:
            out[i] = waveforms[lead][:n_samples]

    out *= res

    return out, {"sampling_rate": sr, "resolution": res, "n_samples": n_samples,
                 "available_leads": list(waveforms.keys()), "parser": "rhythmdata"}


def parse_philips_xml(xml_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Parse Philips ECG XML with 3-tier fallback.

    Returns:
        ecg: (12, n_samples) float32 in physical units
        metadata: dict with sampling_rate, resolution, parser used, etc.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except Exception as e:
        logger.error(f"Cannot parse XML {xml_path}: {e}")
        return np.zeros((12, 1), dtype=np.float32), {"error": str(e)}

    for parser_fn in [_parse_repbeat_waveforms, _parse_main_waveforms, _parse_legacy_rhythmdata]:
        try:
            return parser_fn(root)
        except Exception:
            continue

    logger.error(f"All parsers failed for {xml_path}")
    return np.zeros((12, 1), dtype=np.float32), {"error": "All parsers failed"}


def load_median_beat(xml_path: str, target_samples: int = 600, target_sr: int = 500) -> np.ndarray:
    """
    Load median beat, resample to target_sr, pad/truncate to target_samples.

    Handles the fact that repbeats can be at 500Hz or 1000Hz by resampling.

    Returns:
        (12, target_samples) float32
    """
    ecg, meta = parse_philips_xml(xml_path)

    if ecg.shape[1] <= 1:
        return np.zeros((12, target_samples), dtype=np.float32)

    # Resample if source SR differs from target
    source_sr = meta.get("sampling_rate", target_sr)
    if source_sr != target_sr and source_sr > 0:
        n_out = int(ecg.shape[1] * target_sr / source_sr)
        ecg = resample(ecg, n_out, axis=1).astype(np.float32)

    # Pad or truncate
    n = ecg.shape[1]
    if n < target_samples:
        pad = np.zeros((12, target_samples), dtype=np.float32)
        pad[:, :n] = ecg
        return pad
    return ecg[:, :target_samples]
