"""Stage 4: ECGFounder (pretrained 150-label 12-lead ECG model, MIT license).
Input it expects: 12 leads x 5000 samples (500 Hz, 10 s), band-pass filtered, z-scored."""
import os, sys
import numpy as np
from .types import Digitized

ROOT = os.path.join(os.path.dirname(__file__), "..")
FOUNDER = os.path.join(ROOT, "third_party", "ECGFounder")
CKPT = os.environ.get("ECGFOUNDER_CKPT", os.path.join(ROOT, "weights", "ECGFounder", "12_lead_ECGFounder.pth"))
WEIGHTS_REPO = os.environ.get("OPENECG_WEIGHTS_REPO", "anaghsinha/openecg-weights")
_model = _labels = None


def _ckpt_path():
    if os.path.exists(CKPT):
        return CKPT
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(WEIGHTS_REPO, "12_lead_ECGFounder.pth")
    except Exception:
        return None


def _load():
    global _model, _labels
    if _model is not None:
        return
    import torch
    sys.path.insert(0, FOUNDER)
    from net1d import Net1D
    _labels = [l.strip() for l in open(os.path.join(FOUNDER, "tasks.txt")) if l.strip()]
    m = Net1D(in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
              verbose=False, use_bn=False, use_do=False, n_classes=len(_labels))
    sd = torch.load(_ckpt_path(), map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd)                       # strict: keeps the pretrained 150-label head
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _model = m.to(dev).eval()


def build_input(d: Digitized) -> np.ndarray:
    """Put the 3x4 page into a 12x5000 array: each lead in its own 2.5 s window, lead II = full rhythm strip."""
    fs, n = d.fs, 5000
    x = np.zeros((12, n), np.float32)
    col = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7, 8], 3: [9, 10, 11]}   # leads by column (see digitize.LAYOUT)
    layout_col = {"I": 0, "II": 0, "III": 0, "aVR": 1, "aVL": 1, "aVF": 1, "V1": 2, "V2": 2, "V3": 2, "V4": 3, "V5": 3, "V6": 3}
    from .digitize import ORDER
    for i, name in enumerate(ORDER):
        seg = np.interp(np.linspace(0, len(d.signal[i]) - 1, n // 4), np.arange(len(d.signal[i])), d.signal[i])
        c = layout_col[name]
        x[i, c * (n // 4):(c + 1) * (n // 4)] = seg
    rs = getattr(d, "rhythm_strip", None)
    if rs is not None and len(rs) > fs:
        x[1] = np.interp(np.linspace(0, len(rs) - 1, n), np.arange(len(rs)), rs)
    return x


def predict(x, top_k: int = 5):
    """x: raw (12, 5000) array at 500 Hz in mV, standard lead order. Returns [(label, prob)]."""
    import torch
    _load()
    sys.path.insert(0, FOUNDER)
    from util import filter_bandpass
    x = filter_bandpass(np.asarray(x, np.float32), 500)
    x = (x - x.mean()) / (x.std() + 1e-8)
    with torch.no_grad():
        dev = next(_model.parameters()).device
        p = torch.sigmoid(_model(torch.tensor(x[None], dtype=torch.float32).to(dev)))[0].cpu().numpy()
    idx = np.argsort(-p)[:top_k]
    return [(_labels[i], float(p[i])) for i in idx]


def classify(d: Digitized, top_k: int = 5):
    if not os.path.isdir(FOUNDER) or _ckpt_path() is None:
        return []
    return predict(build_input(d), top_k)
