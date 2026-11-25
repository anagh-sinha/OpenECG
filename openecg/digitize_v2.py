"""Photo -> ECG signal, guided by the DINOv2 parser.

Steps (plain English)
  1. Parser says which way up the photo is -> rotate it upright.
  2. Parser again on the upright photo -> page type (3x4 page, 6x2 page, rhythm strip), a map of where each
     lead is, and where the pen trace is.
  3. For every lead box: find dark pen pixels (darker than the local paper, not grid-coloured), keep those the
     parser marked as trace, and follow the line column by column (tracking stops jumps to text or grid).
  4. Scale: the grid gives pixels per millimetre (25 mm = 1 s, 10 mm = 1 mV). If no grid is found, the
     page type gives the time span of each box (3x4 box = 2.5 s, 6x2 box = 5 s, strip = 10 s).
  5. Place every lead into a 12 x 5000 array (10 s at 500 Hz) at the time window the page shows it;
     the rest stays zero, exactly as in the "page" training versions of the cardiomyopathy model.
"""
import cv2, numpy as np
from . import parser as P
from .founder import ORDER, PAGE_3X4

FS, N = 500, 5000
BOX_SECONDS = {"3x4+rhythm": 2.5, "6x2": 5.0, "strip": 10.0}
LEADSET = {"3x4+rhythm": "page3x4", "6x2": "page6x2", "strip": "II"}


def grid_ppm(crop):
    """Pixels per mm from the periodicity of light grid lines (autocorrelation); 0 if no grid found."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = g - cv2.blur(g, (31, 31))
    best = 0.0
    for prof in (g.mean(0), g.mean(1)):
        prof = prof - prof.mean()
        if len(prof) < 60:
            continue
        ac = np.correlate(prof, prof, "full")[len(prof) - 1:]; ac = ac / (ac[0] + 1e-9)
        seg = ac[3:min(40, len(ac) - 1)]
        pk = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.15]
        if pk:
            best = max(best, float(pk[0] + 3))
    return best if 2.5 <= best <= 30 else 0.0


def page_ppm(up):
    """Pixels per mm for a whole photo. The strongest grid period may be the 1 mm or the 5 mm box; a phone photo
    covers about 80-450 mm of paper, so pick the reading that gives a plausible width (prefer ~250 mm)."""
    g = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY).astype(np.float32); g = g - cv2.blur(g, (41, 41))
    best = None
    for prof in (g.mean(0), g.mean(1)):
        prof = prof - prof.mean(); n = len(prof)
        ac = np.correlate(prof, prof, "full")[n - 1:]; ac = ac / (ac[0] + 1e-9)
        lags = [i for i in range(3, n // 8) if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.1]
        if lags:
            l = max(lags[:6], key=lambda i: ac[i])
            if best is None or ac[l] > best[1]:
                best = (l, ac[l])
    if best is None:
        return 0.0
    W = up.shape[1]; cands = [best[0], best[0] / 5]
    ok = [c for c in cands if 80 <= W / c <= 450 and c >= 1.5]
    return float(min(ok, key=lambda c: abs(W / c - 250))) if ok else 0.0


def follow_trace(crop, gate):
    """Column-by-column y position of the pen line inside one lead box (NaN where nothing found)."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32)
    dark = bg - g                                            # how much darker than the local paper
    sat = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    thr = max(25.0, np.percentile(dark, 97) * 0.5)
    ink = (dark > thr) & (sat < 120) & (gate > 0.15)
    H, W = ink.shape; y = np.full(W, np.nan); prev = None
    for x in range(W):
        ys = np.flatnonzero(ink[:, x])
        if len(ys) == 0:
            continue
        runs = np.split(ys, np.flatnonzero(np.diff(ys) > 2) + 1)  # separate blobs in this column
        if prev is None:
            r = max(runs, key=len)
        else:                                                # nearest blob to where the line was
            r = min(runs, key=lambda r: min(abs(r[0] - prev), abs(r[-1] - prev)))
        y[x] = (r[0] + r[-1]) / 2 if prev is None or len(r) < 4 else (r[np.argmin(abs(r - prev))] + (r[0] + r[-1]) / 2) / 2
        if prev is not None and len(r) > 3:                  # tall run = steep QRS: keep the far end too
            y[x] = r[0] if abs(r[0] - prev) > abs(r[-1] - prev) else r[-1]
        prev = y[x]
    return y


def trace_line(band):
    """Pen line in one row band: keep only the long connected ink pieces (the ECG), drop text, markers and specks;
    then per column take the point farthest from a running baseline (keeps QRS spike height)."""
    from scipy.ndimage import median_filter
    g = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32) - g
    sat = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)[..., 1]
    thr = max(30, 0.6 * np.percentile(dark, 99.5))            # pen ink is the darkest ~1%; grid lines are fainter
    ink = ((dark > thr) & (sat < 130)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nc, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    if nc < 2:
        return np.full(band.shape[1], np.nan)
    H, W = ink.shape
    score = st[1:, 2] * (1 + st[1:, 3] / H)                  # wide and with vertical swing = ECG line
    score = score * (st[1:, 3] < 0.9 * H)                     # a piece spanning the whole band is grid/edge
    if score.max() <= 0:
        return np.full(W, np.nan)
    keep = [i + 1 for i in np.flatnonzero((score >= 0.25 * score.max()) & (st[1:, 2] > 0.08 * W) & (st[1:, 3] > 0.05 * H))]
    if not keep:
        keep = [int(np.argmax(score)) + 1]
    m = np.isin(lab, keep)
    cols = m.any(0); ys = np.arange(H)[:, None]
    top = np.where(cols, np.where(m, ys, H).min(0), np.nan).astype(float)
    bot = np.where(cols, np.where(m, ys, -1).max(0), np.nan).astype(float)
    mid = (top + bot) / 2; idx = np.arange(W); ok = ~np.isnan(mid)
    if ok.sum() < 20:
        return np.full(W, np.nan)
    base = median_filter(np.interp(idx, idx[ok], mid[ok]), size=max(15, W // 40))
    y = np.where(np.abs(top - base) > np.abs(bot - base), top, bot)
    return np.where(ok, y, np.nan)


def to_signal(y, ppm_x, ppm_y, seconds=None):
    ok = ~np.isnan(y)
    if ok.sum() < 20:
        return None
    idx = np.arange(len(y)); y = np.interp(idx, idx[ok], y[ok])
    mv = -(y - np.median(y)) / (10 * ppm_y)                  # 10 mm per mV
    dur = len(y) / (25 * ppm_x) if seconds is None else seconds
    n = max(2, int(round(dur * FS)))
    return np.interp(np.linspace(0, len(mv) - 1, n), idx, mv)


def _rows(up, gate, layout):
    """Find horizontal trace rows: rows of the image with many dark pen pixels (inside the parser's trace area)."""
    g = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32) - g
    sat = cv2.cvtColor(up, cv2.COLOR_RGB2HSV)[..., 1]
    ink = (dark > max(25, np.percentile(dark, 97) * 0.5)) & (sat < 120)
    gm = cv2.dilate((gate > 0.2).astype(np.uint8), np.ones((25, 25)))
    if (ink & (gm > 0)).sum() > 0.2 * ink.sum():
        ink = ink & (gm > 0)
    prof = cv2.GaussianBlur(ink.sum(1).astype(np.float32)[:, None], (1, 0), sigmaX=1, sigmaY=up.shape[0] / 150)[:, 0]
    want = {"strip": 2, "3x4+rhythm": 4, "6x2": 6}[layout]
    from scipy.signal import find_peaks
    pk, pr = find_peaks(prof, distance=max(5, up.shape[0] // (want * 3)), prominence=prof.max() * 0.15)
    pk = sorted(pk[np.argsort(-pr["prominences"])][:want + 1])
    bands = []
    for j, c in enumerate(pk):
        lo = (pk[j - 1] + c) // 2 if j else max(0, c - up.shape[0] // (2 * len(pk) + 1))
        hi = (c + pk[j + 1]) // 2 if j + 1 < len(pk) else min(up.shape[0], c + up.shape[0] // (2 * len(pk) + 1))
        bands.append((int(lo), int(hi)))
    return bands, ink


def _skew(x):
    x = x[np.abs(x) > 0]
    return 0.0 if len(x) < 10 else float(((x - x.mean()) ** 3).mean() / (x.std() ** 3 + 1e-9))


def read_photo(img, _flipped=False, _k=None):
    """Hybrid reader (used for real photos): DINOv2 for orientation axis, page type and trace area;
    classical row finding; lead names from the standard page layout; 180-degree check from QRS polarity."""
    p0 = P.parse(img) if _k is None else None
    k = p0["orientation"] if _k is None else _k
    up = np.ascontiguousarray(np.rot90(img, -k))
    p = P.parse(up); layout = p["layout"]
    bands, ink = _rows(up, p["trace"], layout)
    ppm_page = page_ppm(up)
    sig = np.zeros((12, N), np.float32); traces = {}; boxes = []; strips = []
    rows3x4 = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    ncol = {"strip": 1, "3x4+rhythm": 4, "6x2": 2}[layout]
    for r, (y0, y1) in enumerate(bands):
        band = up[y0:y1]; yy = trace_line(band)
        ok = np.flatnonzero(~np.isnan(yy))
        if len(ok) < 50:
            continue
        x0, x1 = ok[0], ok[-1]
        full = to_signal(yy[x0:x1], ppm_page, ppm_page) if ppm_page else to_signal(yy[x0:x1], (x1 - x0) / 250, (x1 - x0) / 250, 10)
        if full is None:
            continue
        boxes.append((f"row {r + 1}", int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        is_rhythm = layout == "strip" or (layout == "3x4+rhythm" and r >= 3)
        if is_rhythm:
            strips.append(full); traces[f"rhythm {len(strips)}"] = full
            continue
        for c in range(ncol):                                # split the row into its lead boxes
            seg = full[c * len(full) // ncol:(c + 1) * len(full) // ncol]
            name = rows3x4[r][c] if layout == "3x4+rhythm" and r < 3 else (ORDER[r + 6 * c] if layout == "6x2" and r < 6 else None)
            if name is None:
                continue
            traces[name] = seg; i = ORDER.index(name)
            L = N // ncol
            sig[i, c * L:(c + 1) * L] = np.interp(np.linspace(0, len(seg) - 1, L), np.arange(len(seg)), seg)
    if strips:
        st = max(strips, key=len); sig[1] = (st[:N] if len(st) >= N else np.pad(st, (0, N - len(st))))
    elif layout == "3x4+rhythm" and "II" in traces:          # no rhythm strip: lead II window only
        pass
    # 180-degree check: QRS spikes in most leads point up; if the traced signal mostly points down, flip once
    allv = np.concatenate([v for v in traces.values()]) if traces else np.zeros(1)
    if not _flipped and _skew(allv) < -0.3:
        return read_photo(img, _flipped=True, _k=(k + 2) % 4)
    leadset = {"strip": "II", "3x4+rhythm": "page3x4", "6x2": "page6x2"}[layout]
    if layout == "3x4+rhythm" and not strips:
        leadset = "page3x4"
    return {"signal": sig, "leadset": leadset, "layout": layout, "orientation": k, "flipped_by_polarity": _flipped,
            "orientation_p": None if p0 is None else p0["orientation_p"], "traces": traces, "strips": strips,
            "boxes": boxes, "upright": up, "lead_map": p["lead"], "trace_map": p["trace"], "ppm": ppm_page,
            "quality": float(min(1.0, len(traces) / {"strip": 1, "3x4+rhythm": 13, "6x2": 12}[layout]))}


def read_photo_leadmap(img):
    """Full photo reader. Returns dict with 12x5000 signal, leadset name, parser outputs and diagnostics."""
    p0 = P.parse(img)
    k = p0["orientation"]
    up = np.ascontiguousarray(np.rot90(img, -k))             # undo the detected rotation
    p = P.parse(up)
    layout = p["layout"]; lead = p["lead"]; trace = p["trace"]
    sig = np.zeros((12, N), np.float32); traces = {}; boxes = []
    ppm_page = grid_ppm(up)
    for c in range(1, P.N_LEADCLS):
        m = (lead == c).astype(np.uint8)
        if m.sum() < 200:
            continue
        nc, lab, st, _ = cv2.connectedComponentsWithStats(m)
        comps = sorted([i for i in range(1, nc) if st[i, 4] > 0.3 * st[1:, 4].max()], key=lambda i: st[i, 1])
        for j, i in enumerate(comps[:2]):
            x, yb, w, h = st[i, :4]
            pad = int(0.15 * h); y0, y1 = max(0, yb - pad), min(up.shape[0], yb + h + pad)
            crop = up[y0:y1, x:x + w]; gate = cv2.dilate(trace[y0:y1, x:x + w], np.ones((9, 9)))
            yy = follow_trace(crop, gate)
            ppm = grid_ppm(crop) or ppm_page
            box_s = 10.0 if c == 13 else BOX_SECONDS[layout]
            s = to_signal(yy, ppm, ppm) if ppm else to_signal(yy, w / (25 * box_s), w / (25 * box_s), box_s)
            if s is None:
                continue
            name = P.LEAD_NAMES[c] + ("" if j == 0 else f" #{j + 1}")
            traces[name] = s; boxes.append((name, int(x), int(y0), int(w), int(y1 - y0)))
    # assemble the 12 x 5000 array according to the page type
    if layout == "3x4+rhythm":
        for r, row in enumerate(PAGE_3X4):
            for col, name in enumerate(row):
                if name in traces:
                    seg = traces[name]; seg = np.interp(np.linspace(0, len(seg) - 1, N // 4), np.arange(len(seg)), seg)
                    sig[ORDER.index(name), col * N // 4:(col + 1) * N // 4] = seg
    elif layout == "6x2":
        for i, name in enumerate(ORDER):
            if name in traces:
                seg = traces[name]; seg = np.interp(np.linspace(0, len(seg) - 1, N // 2), np.arange(len(seg)), seg)
                h = 0 if i < 6 else 1
                sig[i, h * N // 2:(h + 1) * N // 2] = seg
    rhythm = traces.get("rhythm II") if "rhythm II" in traces else traces.get("II")
    strips = [v for kk, v in traces.items() if kk.startswith("rhythm II")]
    if rhythm is not None:
        r = rhythm[:N] if len(rhythm) >= N else np.pad(rhythm, (0, N - len(rhythm)))
        if layout != "6x2":
            sig[1] = r
    return {"signal": sig, "leadset": LEADSET[layout], "layout": layout, "orientation": k,
            "orientation_p": p0["orientation_p"], "traces": traces, "strips": strips, "boxes": boxes,
            "upright": up, "lead_map": lead, "trace_map": trace, "ppm": ppm_page,
            "quality": float(min(1.0, len(traces) / (13 if layout == "3x4+rhythm" else 12 if layout == "6x2" else 1)))}


def heart_rate(strip, fs=FS):
    """Heart rate (beats per minute) from one strip with NeuroKit2; None if not measurable."""
    import neurokit2 as nk
    if strip is None or len(strip) < 2 * fs or np.std(strip) < 1e-3:
        return None
    best = None
    for s in (strip, -strip):                                # photo may be upside down: try both polarities
        try:
            cl = nk.ecg_clean(s, sampling_rate=fs)
            _, info = nk.ecg_peaks(cl, sampling_rate=fs)
            pk = info["ECG_R_Peaks"]
            if len(pk) >= 2:
                rr = np.diff(pk) / fs
                hr = 60 / np.median(rr); amp = np.median(cl[pk])
                if best is None or amp > best[1]:
                    best = (float(hr), amp)
        except Exception:
            pass
    return None if best is None else best[0]
