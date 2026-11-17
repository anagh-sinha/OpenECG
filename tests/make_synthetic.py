"""Render a synthetic 3x4 ECG page (pink grid) from a simulated 72 bpm signal."""
import sys, cv2, numpy as np, neurokit2 as nk
PPM = 8                                  # pixels per mm
W, H = 297 * PPM, 210 * PPM
img = np.full((H, W, 3), 255, np.uint8)
for x in range(0, W, PPM): cv2.line(img, (x, 0), (x, H), (210, 200, 255) if x % (5*PPM) else (150, 140, 240), 1)
for y in range(0, H, PPM): cv2.line(img, (0, y), (W, y), (210, 200, 255) if y % (5*PPM) else (150, 140, 240), 1)
sig = nk.ecg_simulate(duration=10, sampling_rate=500, heart_rate=72, noise=0.01, random_state=1)
row_h = H // 4; seg = W // 4
for r in range(3):
    for c in range(4):
        part = sig[c * 1250:(c + 1) * 1250 + 1]        # 2.5 s per segment
        xs = (np.arange(len(part)) / 500 * 25 * PPM + c * seg).astype(int)
        ys = (r * row_h + row_h // 2 - part * 10 * PPM).astype(int)
        cv2.polylines(img, [np.stack([xs, ys], 1)], False, (0, 0, 0), 2)
xs = (np.arange(len(sig)) / 500 * 25 * PPM).astype(int)
ys = (3 * row_h + row_h // 2 - sig * 10 * PPM).astype(int)
cv2.polylines(img, [np.stack([xs, ys], 1)], False, (0, 0, 0), 2)
cv2.imwrite(sys.argv[1], img[..., ::-1])
