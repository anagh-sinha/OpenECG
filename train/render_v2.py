"""Make synthetic "messy phone photos" of real PTB-XL ECGs, with the exact answer for every pixel.

Plain English: we draw real ECG signals onto fake ECG paper in many styles, then damage the picture the way
real phones and real paper do. Because we drew it, we know exactly where the trace is and which lead every
part shows. That lets us train the DINOv2 photo parser without any hand labelling.
Variations (each picked at random per image):
  layout:      3x4 + rhythm strip (12-lead page) | 6x2 | 1 or 2 long single-lead strips (monitor style)
  paper:       pink/red, blue, green, grey or no grid; cream/white/thermal paper; ink colour and thickness
  orientation: rotated 0, 90, 180 or 270 degrees, plus a small tilt and perspective (phone angle)
  artefacts:   shadows, uneven light, blur, noise, JPEG, a pen or finger-like blob, handwriting scribbles
Outputs per image (448 x 448): RGB image, trace mask (1 = pen ink of the ECG), lead map (0 = no lead,
1..12 = I..V6 panel, 13 = long rhythm strip), orientation (0..3 = rotated k*90 deg anticlockwise), layout id.
Usage: python train/render_v2.py N_IMAGES OUT.npz
"""
import sys, os, cv2, numpy as np, pandas as pd, wfdb

ROOT = "/projectnb/ece601/anagh/data/ptbxl/"
ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
S = 448
LAYOUTS = ["3x4+rhythm", "6x2", "strip"]
GRIDS = [(250, 175, 185), (190, 205, 250), (185, 235, 190), (205, 205, 205), None]


def draw_page(sig, rng, layout):
    """Draw on a flat page; returns img, trace mask, lead map (same size)."""
    ppm = 4                                                  # pixels per mm
    H, W = 200 * ppm // 1, 280 * ppm // 1
    paper = np.array([rng.integers(225, 256), rng.integers(220, 256), rng.integers(205, 256)], np.uint8)
    img = np.empty((H, W, 3), np.uint8); img[:] = paper
    g = GRIDS[rng.integers(0, len(GRIDS))]
    if g is not None:
        gc = np.array(g) * rng.uniform(0.8, 1.0)
        for x in range(0, W, ppm):
            cv2.line(img, (x, 0), (x, H), (gc * (0.85 if x % (5 * ppm) == 0 else 1)).tolist(), 1)
        for y in range(0, H, ppm):
            cv2.line(img, (0, y), (W, y), (gc * (0.85 if y % (5 * ppm) == 0 else 1)).tolist(), 1)
    mask = np.zeros((H, W), np.uint8); lmap = np.zeros((H, W), np.uint8)
    ink = tuple(int(v) for v in rng.integers(0, 80, 3)); th = int(rng.integers(1, 4))
    gain = [5, 10, 10, 10, 20][rng.integers(0, 5)] * ppm   # pixels per mV

    def draw(part, ox, oy, lead_id, w_px, h_px):
        xs = (np.arange(len(part)) / 500 * 25 * ppm + ox).astype(int)
        ys = np.clip(oy - (part - np.median(part)) * gain, 0, H - 1).astype(int)
        pts = np.stack([xs, ys], 1).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, ink, th, cv2.LINE_AA)
        cv2.polylines(mask, [pts], False, 1, max(th, 2))
        cv2.rectangle(lmap, (int(ox), int(oy - h_px / 2)), (int(ox + w_px), int(oy + h_px / 2)), lead_id, -1)

    x0 = int(rng.integers(5, 15) * ppm)
    if layout == "3x4+rhythm":
        names = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
        rh = H // 4; sw = int(62.5 * ppm)
        for r in range(3):
            for c in range(4):
                li = ORDER.index(names[r][c])
                draw(sig[li, c * 1250:(c + 1) * 1250], x0 + c * sw, r * rh + rh // 2, li + 1, sw, rh)
                cv2.putText(img, names[r][c], (x0 + c * sw + 4, r * rh + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1)
        draw(sig[1], x0, 3 * rh + rh // 2, 13, 4 * sw, rh)
    elif layout == "6x2":
        rh = H // 6; sw = int(125 * ppm)
        for r in range(6):
            for c in range(2):
                li = r + 6 * c
                draw(sig[li, c * 2500:(c + 1) * 2500], x0 + c * sw, r * rh + rh // 2, li + 1, sw, rh)
                cv2.putText(img, ORDER[li], (x0 + c * sw + 4, r * rh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1)
    else:                                                    # monitor-style long strip(s) of lead II
        n = int(rng.integers(1, 3)); rh = H // n
        for r in range(n):
            draw(sig[1], x0, r * rh + rh // 2, 13, int(250 * ppm), rh * 0.8)
            cv2.putText(img, f"HR:{rng.integers(30, 250)} bpm  II", (x0, r * rh + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 1)
    for _ in range(rng.integers(0, 4)):                      # handwriting-like scribbles (not ECG)
        p = (rng.integers(0, W, 2) + np.cumsum(rng.normal(0, 6, (25, 2)), 0)).astype(np.int32)
        cv2.polylines(img, [p.reshape(-1, 1, 2)], False, (int(rng.integers(0, 90)), 30, int(rng.integers(60, 160))), 2)
    return img, mask, lmap


def photo(img, mask, lmap, rng, S=S):
    """Phone-photo damage, applied with identical geometry to image, mask and lead map."""
    H, W = img.shape[:2]
    pad = int(0.08 * max(H, W)); bg = tuple(int(v) for v in rng.integers(20, 220, 3))
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)
    mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    lmap = cv2.copyMakeBorder(lmap, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = img.shape[:2]
    ang = rng.uniform(-8, 8); j = rng.uniform(0, 0.07)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]]); dst = (src + rng.uniform(-j, j, (4, 2)) * [W, H]).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst) @ np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1), [0, 0, 1]])
    img = cv2.warpPerspective(img, M, (W, H), borderValue=bg)
    mask = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_NEAREST)
    lmap = cv2.warpPerspective(lmap, M, (W, H), flags=cv2.INTER_NEAREST)
    if rng.random() < 0.4:                                   # occluder: pen / finger-like blob
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        col = tuple(int(v) for v in rng.integers(10, 230, 3))
        if rng.random() < 0.5:
            cv2.line(img, c, (c[0] + int(rng.integers(-300, 300)), c[1] + int(rng.integers(-300, 300))), col, int(rng.integers(10, 30)))
        else:
            cv2.ellipse(img, c, (int(rng.integers(40, 120)), int(rng.integers(60, 200))), float(rng.uniform(0, 180)), 0, 360, col, -1)
    gx = np.linspace(rng.uniform(0.5, 1), rng.uniform(0.85, 1.1), W)[None, :, None]
    gy = np.linspace(rng.uniform(0.7, 1), rng.uniform(0.9, 1.1), H)[:, None, None]
    img = np.clip(img * gx * gy * rng.uniform(0.85, 1.1, 3), 0, 255).astype(np.uint8)   # shadow + colour cast
    if rng.random() < 0.15:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)    # photocopy / greyscale
    k = int(rng.integers(0, 4))                              # orientation: rotate k*90 deg anticlockwise
    img, mask, lmap = (np.rot90(a, k).copy() for a in (img, mask, lmap))
    # letterbox to a square and resize to 448 x 448
    H, W = img.shape[:2]; s = max(H, W)
    sq = lambda a, v: cv2.copyMakeBorder(a, (s - H) // 2, s - H - (s - H) // 2, (s - W) // 2, s - W - (s - W) // 2, cv2.BORDER_CONSTANT, value=v)
    img = cv2.resize(sq(img, bg), (S, S), interpolation=cv2.INTER_AREA)
    mask = (cv2.resize(sq(mask, 0).astype(np.float32), (S, S), interpolation=cv2.INTER_AREA) > 0.05).astype(np.uint8)   # keep thin lines
    lmap = cv2.resize(sq(lmap, 0), (S, S), interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    img = np.clip(img + rng.normal(0, rng.uniform(1, 8), img.shape), 0, 255).astype(np.uint8)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 95))])[1], 1)
    return img[..., ::-1].copy(), mask, lmap, k                # RGB


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    df = pd.read_csv(ROOT + "ptbxl_database.csv", index_col="ecg_id")
    df = df[df.filename_hr.apply(lambda f: os.path.exists(ROOT + f + ".hea"))]
    I = np.zeros((n, S, S, 3), np.uint8); Mk = np.zeros((n, S, S), np.uint8); L = np.zeros((n, S, S), np.uint8)
    ori = np.zeros(n, np.int64); lay = np.zeros(n, np.int64); rec = np.zeros(n, np.int64)
    for i in range(n):
        rng = np.random.default_rng(7000 + i)
        r = i % len(df); rec[i] = df.index[r]
        sig = np.nan_to_num(wfdb.rdsamp(ROOT + df.iloc[r].filename_hr)[0].T)
        lay[i] = rng.integers(0, 3)
        a, m, l = draw_page(sig, rng, LAYOUTS[lay[i]])
        I[i], Mk[i], L[i], ori[i] = photo(a, m, l, rng)
        if i % 200 == 0:
            print(i, n, flush=True)
    np.savez(out, img=I, mask=Mk, lmap=L, ori=ori, layout=lay, ecg_id=rec)
    print("saved", out)
