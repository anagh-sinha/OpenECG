"""Stage 2: image -> 12-lead signal.

Baseline: classical trace extraction (dark pixels per column, grid-calibrated).
Designed to be swapped for a PhysioNet-Challenge-2024 model (e.g. WAVIE) behind the same function.
Assumes the standard 3x4 layout (rows: I aVR V1 V4 / II aVL V2 V5 / III aVF V3 V6) + optional rhythm strip.
"""
import cv2, numpy as np
from .types import Digitized

LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _grid_px_per_mm(img) -> float:
    """Estimate pixels per mm from the periodicity of the (red/pink) grid."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    grid = ((hsv[..., 1] > 40) & (hsv[..., 2] > 120)).astype(np.float32)
    prof = grid.mean(0) - grid.mean(0).mean()
    ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
    lo, hi = 4, max(6, len(prof) // 40)
    if hi <= lo + 1:
        return 0.0
    seg = ac[lo:hi]
    # smallest strong local peak = 1 mm squares (the biggest peak can be the 5 mm bold lines)
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1] and seg[i] >= 0.5 * seg.max()]
    k = (peaks[0] if peaks else int(np.argmax(seg))) + lo
    return float(k)


def _trace(band_rgb) -> np.ndarray:
    """Per-column vertical centre of the pen ink (dark and not pink, so the grid is ignored)."""
    hsv = cv2.cvtColor(band_rgb, cv2.COLOR_RGB2HSV)
    paper = np.median(hsv[..., 2])
    ink = ((hsv[..., 2] < 0.5 * paper) & (hsv[..., 1] < 110)).astype(np.float32)
    ys = np.arange(band_rgb.shape[0])[:, None]
    w = ink.sum(0)
    y = np.where(w > 0, (ink * ys).sum(0) / np.maximum(w, 1), np.nan)
    ok = ~np.isnan(y)
    if ok.sum() <= 10:
        return np.zeros(10)
    # keep the longest run of ink columns (bridging gaps <= 10 px); drops margins and stray pixels
    best, start, gap = (0, 0), None, 0
    for i, v in enumerate(list(ok) + [False] * 11):
        if v:
            start, gap, end = (i if start is None else start), 0, i
        elif start is not None:
            gap += 1
            if gap > 10:
                best = max(best, (end - start + 1, start)); start = None
    n, first = best
    y = y[first:first + n]
    idx = np.arange(len(y)); ok = ~np.isnan(y)
    return np.interp(idx, idx[ok], y[ok])


def digitize(img: np.ndarray, fs: int = 500, paper_speed_mm_s: float = 25, mm_per_mv: float = 10) -> Digitized:
    notes = []
    ppm = _grid_px_per_mm(img)
    H, W = img.shape[:2]
    if ppm < 3:
        ppm = W / 297.0                           # assume A4 landscape width
        notes.append("grid not detected; assumed A4 landscape scale")
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    n_rows = 3
    row_h = H // (n_rows + 1)                     # last quarter reserved for rhythm strip
    seg_w = W // 4
    out = {}
    for r in range(n_rows):
        for c in range(4):
            band = img[r * row_h:(r + 1) * row_h, c * seg_w:(c + 1) * seg_w]
            y = _trace(band)
            mv = -(y - np.median(y)) / (ppm * mm_per_mv)
            sec = len(y) / (ppm * paper_speed_mm_s)
            n = int(sec * fs)
            out[LAYOUT[r][c]] = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), mv)
    n = min(len(v) for v in out.values())
    # rhythm strip = longest, most useful for rhythm; store as lead II-length full strip in notes
    strip = _trace(img[3 * row_h:, :])
    rhythm = -(strip - np.median(strip)) / (ppm * mm_per_mv)
    rhythm = np.interp(np.linspace(0, len(rhythm) - 1, int(len(rhythm) / (ppm * paper_speed_mm_s) * fs)),
                       np.arange(len(rhythm)), rhythm)
    sig = np.stack([out[l][:n] for l in ORDER])
    d = Digitized(signal=sig, fs=fs, quality=0.3 if notes else 0.6, notes=notes)
    d.rhythm_strip = rhythm  # type: ignore[attr-defined]
    return d
