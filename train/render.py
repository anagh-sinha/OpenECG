"""Render PTB-XL records as fake phone photos of a 3x4 ECG page + exact pen-trace mask.
Usage: python render.py SHARD N_SHARDS N_TOTAL"""
import sys, os, ast, cv2, numpy as np, pandas as pd, wfdb
H, W, PPM = 832, 1184, 4          # 4 px/mm, divisible by 16 for the U-Net
ROOT = "/projectnb/ece601/anagh/data/ptbxl/"
OUT = os.path.join(os.path.dirname(__file__), "data")
NAMES = ["I", "aVR", "V1", "V4", "II", "aVL", "V2", "V5", "III", "aVF", "V3", "V6"]
ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def render(sig, rng):
    """sig: (12, 5000) mV @500Hz. Returns img (H,W,3) uint8, mask (H,W) uint8."""
    paper = np.array([rng.integers(225, 256), rng.integers(225, 256), rng.integers(215, 256)], np.uint8)
    img = np.empty((H, W, 3), np.uint8); img[:] = paper
    gc = [(255, 190, 200), (200, 210, 255), (200, 255, 200), (215, 215, 215)][rng.integers(0, 4)]
    gc = np.array(gc) * rng.uniform(0.75, 1.0)
    for x in range(0, W, PPM):
        cv2.line(img, (x, 0), (x, H), gc * (0.8 if x % (5 * PPM) == 0 else 1.0), 1)
    for y in range(0, H, PPM):
        cv2.line(img, (0, y), (W, y), gc * (0.8 if y % (5 * PPM) == 0 else 1.0), 1)
    mask = np.zeros((H, W), np.uint8)
    ink = tuple(int(v) for v in rng.integers(0, 70, 3)); th = int(rng.integers(1, 4))
    x0 = int(rng.integers(8, 40) * PPM / 4 * 4); row_h = H // 4; seg = 625 // 5 * 5   # 2.5 s = 62.5 mm
    seg_px = int(62.5 * PPM)
    ppmv = 10 * PPM
    def draw(part, ox, oy):
        xs = (np.arange(len(part)) / 500 * 25 * PPM + ox).astype(int)
        ys = np.clip(oy - part * ppmv, 0, H - 1).astype(int)
        pts = np.stack([xs, ys], 1).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, ink, th, cv2.LINE_AA)
        cv2.polylines(mask, [pts], False, 1, max(th, 2))
    for r in range(3):
        for c in range(4):
            lead = ORDER.index(NAMES[r * 4 + c])
            draw(sig[lead, c * 1250:(c + 1) * 1250], x0 + c * seg_px, r * row_h + row_h // 2)
            cv2.putText(img, NAMES[r * 4 + c], (x0 + c * seg_px + 3, r * row_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1)
    draw(sig[1], x0, 3 * row_h + row_h // 2)
    # camera effects, applied identically to image and mask geometry
    ang = rng.uniform(-6, 6); j = rng.uniform(0, 0.06)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = (src + rng.uniform(-j, j, (4, 2)) * [W, H]).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst) @ np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1), [0, 0, 1]])
    bg = tuple(int(v) for v in rng.integers(30, 200, 3))
    img = cv2.warpPerspective(img, M, (W, H), borderValue=bg)
    mask = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_NEAREST)
    gx = np.linspace(rng.uniform(0.55, 1), rng.uniform(0.85, 1.1), W)[None, :, None]       # shadow / uneven light
    gy = np.linspace(rng.uniform(0.8, 1), rng.uniform(0.9, 1.1), H)[:, None, None]
    img = np.clip(img * gx * gy, 0, 255).astype(np.uint8)
    if rng.random() < 0.7: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.6))
    img = np.clip(img + rng.normal(0, rng.uniform(1, 8), img.shape), 0, 255).astype(np.uint8)
    q = int(rng.integers(35, 95)); img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return img, mask


if __name__ == "__main__":
    shard, nsh, total = map(int, sys.argv[1:4])
    df = pd.read_csv(ROOT + "ptbxl_database.csv", index_col="ecg_id")
    df = df[df.filename_hr.apply(lambda f: os.path.exists(ROOT + f + ".hea"))].iloc[:total]
    mine = list(range(shard, len(df), nsh))
    I = np.lib.format.open_memmap(f"{OUT}/img_{shard}.npy", "w+", np.uint8, (len(mine), H, W, 3))
    M = np.lib.format.open_memmap(f"{OUT}/mask_{shard}.npy", "w+", np.uint8, (len(mine), H, W))
    for k, i in enumerate(mine):
        rng = np.random.default_rng(1000 + i)
        sig, _ = wfdb.rdsamp(ROOT + df.iloc[i].filename_hr)
        im, m = render(np.nan_to_num(sig.T), rng)
        I[k], M[k] = im[..., ::-1], m          # store RGB
        if k % 50 == 0: print(shard, k, len(mine), flush=True)
    I.flush(); M.flush(); print("done", shard)
