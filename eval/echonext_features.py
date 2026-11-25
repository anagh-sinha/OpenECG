"""Step 1 of the "hidden heart disease" experiment: turn every EchoNext ECG into ECGFounder features.

Plain-English idea
------------------
ECGFounder is a neural network that was already trained (by its authors) on 10.8 million ECGs.
We do NOT retrain it ("frozen"). We only run each ECG through it once and record what each of its
7 internal stages "sees" (an average over time of each stage's output). These numbers are the
"intermediate-layer features". Later, a very small trainable model (the adapter, see
echonext_adapter.py) learns to read heart-muscle problems from them.

We do this three times per ECG, to teach robustness to missing leads:
  * all 12 leads,
  * only the 6 limb leads (I, II, III, aVR, aVL, aVF), as on many monitors,
  * only lead II, as on a single rhythm strip (like most of the real phone photos).
Missing leads are set to zero.

Output (private folder, never committed): one float16 .npy per split and lead set, shape (N, 3232+150):
3232 = pooled outputs of the 7 stages (64+160+160+400+400+1024+1024) and 150 = ECGFounder's own
label probabilities.
Usage: python eval/echonext_features.py [--small]
"""
import os, sys, argparse, time
import numpy as np, torch
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from openecg import founder                       # shared loader with layer hooks

SRC = "/projectnb/ece601/anagh/restricted/echonext/"
OUT = "/projectnb/ece601/anagh/restricted/derived/echonext_feats/"
LEADSETS = {"12": list(range(12)), "limb6": list(range(6)), "II": [1], "page3x4": None, "page6x2": None}
# page3x4 / page6x2 = what a digitised paper page gives: each lead visible only in its own 2.5 s (3x4) or
# 5 s (6x2) window, plus the full 10 s lead II rhythm strip on 3x4 pages (see openecg/founder.page_mask).


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="CPU smoke test: 64 ECGs per split")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model, dev = founder.load()
    only = os.environ.get("LEADSETS")                   # e.g. "page3x4,page6x2" to add new sets only
    if only:
        for k in list(LEADSETS):
            if k not in only.split(","):
                LEADSETS.pop(k)
    for split in ["train", "val", "test"]:
        w = np.load(SRC + f"EchoNext_{split}_waveforms.npy", mmap_mode="r")   # N x 1 x 2500 x 12, 250 Hz
        n = 64 if a.small else w.shape[0]
        outs = {k: np.lib.format.open_memmap(OUT + f"{split}_{k}{'_small' if a.small else ''}.npy", "w+",
                                             np.float16, (n, founder.FEAT_DIM + 150)) for k in LEADSETS}
        t0 = time.time()
        for i in range(0, n, a.batch):
            x = np.asarray(w[i:min(i + a.batch, n), 0], np.float32).transpose(0, 2, 1)   # B x 12 x 2500
            x = resample_poly(x, 2, 1, axis=-1).astype(np.float32)                 # 250 Hz -> 500 Hz, 5000 samples
            x = founder.normalize(x)                                               # per-ECG z-score, as ECGFounder expects
            for k, keep in LEADSETS.items():
                if keep is None:
                    xm = x * founder.page_mask(k)[None]                            # layout window mask
                else:
                    xm = np.zeros_like(x); xm[:, keep] = x[:, keep]                # zero the missing leads
                outs[k][i:i + len(x)] = founder.features(model, xm, dev).astype(np.float16)
            if (i // a.batch) % 20 == 0:
                print(f"{split} {i + len(x)}/{n}  {time.time() - t0:.0f}s", flush=True)
        for m in outs.values():
            m.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
