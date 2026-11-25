"""ECGFounder wrapper: load the frozen foundation model and read its intermediate (middle) layers.

Plain English: ECGFounder (MIT licence, PKU Digital Health, trained on 10.8 million ECGs) is a deep
1-D convolutional network with 7 stages. Each stage turns the ECG into more abstract patterns.
`features()` returns the time-average of every stage's output (3232 numbers) plus the model's own
150 label probabilities. We never update its weights ("frozen"); only small adapters are trained.
"""
import os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FOUNDER = os.path.join(ROOT, "third_party", "ECGFounder")
CKPT = os.environ.get("ECGFOUNDER_CKPT", os.path.join(ROOT, "weights", "ECGFounder", "12_lead_ECGFounder.pth"))
STAGE_DIMS = [64, 160, 160, 400, 400, 1024, 1024]
FEAT_DIM = sum(STAGE_DIMS)                     # 3232


def labels():
    return [l.strip() for l in open(os.path.join(FOUNDER, "tasks.txt")) if l.strip()]


def load(device=None):
    """Build Net1D with the published settings, load weights, freeze every parameter."""
    sys.path.insert(0, FOUNDER)
    from net1d import Net1D
    m = Net1D(in_channels=12, base_filters=64, ratio=1, filter_list=STAGE_DIMS,
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
              verbose=False, use_bn=False, use_do=False, n_classes=150)
    path = CKPT
    if not os.path.exists(path):               # on the Space: weights from the Hub
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(os.environ.get("OPENECG_WEIGHTS_REPO", "anaghsinha/openecg-weights"),
                               "12_lead_ECGFounder.pth")
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    for p in m.parameters():
        p.requires_grad_(False)                # frozen: checked by tests/test_frozen.py
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return m.to(dev).eval(), dev


def normalize(x):
    """Per-ECG z-score over all leads and time (ECGFounder's preprocessing). x: B x 12 x 5000."""
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True) + 1e-8
    return (x - mu) / sd


@torch.no_grad()
def features(model, x, dev):
    """x: B x 12 x 5000 (normalised). Returns B x (3232 + 150) numpy: pooled stage outputs + probabilities."""
    t = torch.as_tensor(x, dtype=torch.float32, device=dev)
    with torch.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
        out = model.first_activation(model.first_conv(t))
        pooled = []
        for stage in model.stage_list:         # walk the 7 stages and keep each one's summary
            out = stage(out)
            pooled.append(out.float().mean(-1))
        probs = torch.sigmoid(model.dense(out.float().mean(-1)))
    return torch.cat(pooled + [probs], 1).cpu().numpy()


PAGE_3X4 = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def page_mask(kind, n=5000):
    """12 x n mask of which samples a paper page shows: 3x4 page = 2.5 s per lead (+ full lead II strip),
    6x2 page = 5 s per lead (I-aVF first half, V1-V6 second half)."""
    m = np.zeros((12, n), np.float32)
    if kind == "page3x4":
        for row in PAGE_3X4:
            for c, name in enumerate(row):
                m[ORDER.index(name), c * n // 4:(c + 1) * n // 4] = 1
        m[1] = 1
    elif kind == "page6x2":
        m[:6, :n // 2] = 1; m[6:, n // 2:] = 1
    else:
        m[:] = 1
    return m
