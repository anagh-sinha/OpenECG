"""Stage 3: classic signal measurements (HR, intervals) with NeuroKit2."""
import numpy as np
import neurokit2 as nk
from .types import Digitized, Measurements


def measure(d: Digitized, lead: int = 1) -> Measurements:
    m = Measurements()
    # prefer the long rhythm strip (more beats = steadier numbers); fall back to one lead
    sig = getattr(d, "rhythm_strip", None)
    if sig is None or len(sig) < 3 * d.fs:
        sig = d.signal[lead]
    try:
        clean = nk.ecg_clean(sig, sampling_rate=d.fs)
        _, rp = nk.ecg_peaks(clean, sampling_rate=d.fs)
        r = rp["ECG_R_Peaks"]
        if len(r) < 3:
            m.notes.append("fewer than 3 beats detected")
            return m
        rr = np.diff(r) / d.fs
        m.hr_bpm = float(60 / np.mean(rr))
        m.rr_cv = float(np.std(rr) / np.mean(rr))
        _, w = nk.ecg_delineate(clean, rp, sampling_rate=d.fs, method="dwt")
        def med(a, b):
            x, y = np.array(w[a], float), np.array(w[b], float)
            k = ~np.isnan(x) & ~np.isnan(y)
            return float(np.median((y[k] - x[k]) / d.fs * 1000)) if k.any() else None
        m.qrs_ms = med("ECG_R_Onsets", "ECG_R_Offsets")
        m.pr_ms = med("ECG_P_Onsets", "ECG_R_Onsets")
        m.qt_ms = med("ECG_R_Onsets", "ECG_T_Offsets")
        if m.qt_ms is not None:
            m.qtc_ms = m.qt_ms / np.sqrt(60 / m.hr_bpm)
    except Exception as e:  # keep the pipeline alive on bad signals
        m.notes.append(f"measurement failed: {e}")
    return m
