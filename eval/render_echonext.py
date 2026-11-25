"""Render EchoNext ECGs as messy photos (448 x 448) for training/testing the direct photo model (Path B).
Images stay in the private restricted/derived folder (EchoNext licence). Usage: python eval/render_echonext.py SPLIT START END
"""
import os, sys
import numpy as np
from scipy.signal import resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "train"))
from render_v2 import draw_page, photo, LAYOUTS

SRC = "/projectnb/ece601/anagh/restricted/echonext/"
OUT = "/projectnb/ece601/anagh/restricted/derived/photos/"; os.makedirs(OUT, exist_ok=True)
split, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = np.load(SRC + f"EchoNext_{split}_waveforms.npy", mmap_mode="r"); b = min(b, w.shape[0])
I = np.lib.format.open_memmap(OUT + f"{split}_{a}_{b}_img.npy", "w+", np.uint8, (b - a, 448, 448, 3))
lay = np.zeros(b - a, np.int64); ori = np.zeros(b - a, np.int64)
for k, i in enumerate(range(a, b)):
    rng = np.random.default_rng(hash((split, i)) % 2**32)
    sig = resample_poly(np.asarray(w[i, 0], np.float32).T, 2, 1, axis=-1) * 0.25
    lay[k] = rng.integers(0, 3)
    page, m, l = draw_page(sig, rng, LAYOUTS[lay[k]])
    I[k], _, _, ori[k] = photo(page, m, l, rng)
    if k % 500 == 0:
        print(k, b - a, flush=True)
I.flush(); np.savez(OUT + f"{split}_{a}_{b}_meta.npz", idx=np.arange(a, b), layout=lay, ori=ori); print("done")
