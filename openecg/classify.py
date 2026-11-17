"""Stage 4: pretrained ECG foundation-model classifier (ECGFounder).
Lazy-loaded; if weights/code are absent the stage returns [] and the pipeline continues.
Setup: clone https://github.com/PKUDigitalHealth/ECGFounder to ./third_party/ECGFounder and put weights in ./weights/.
The exact input spec must be taken from that repo's dataset.py (not verified yet)."""
import os
from .types import Digitized

_model = None


def classify(d: Digitized, top_k: int = 5):
    global _model
    path = os.environ.get("ECGFOUNDER_CKPT", "weights/ecgfounder.pth")
    if not os.path.exists(path):
        return []
    # TODO(next step): load net1d model from third_party/ECGFounder, resample to its fs, z-score, run, map tasks.txt labels.
    return []
