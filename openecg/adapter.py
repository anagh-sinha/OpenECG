"""The small trainable part that sits on top of the frozen ECGFounder ("adapter").

Plain English, step by step:
 1. ECGFounder has 7 stages; early stages see sharp local shapes (QRS edges), late stages see whole-beat
    patterns. Each stage summary is squeezed to 256 numbers.
 2. A learned weighted average of the 7 stages ("scalar mix") lets training decide which depths matter.
 3. A residual bottleneck adds a small correction: h = h + MLP(h). "Residual" means the input is kept
    and only a small learned change is added, so training is stable and cheap.
 4. A lead-presence code (12 leads / 6 limb leads / lead II only) is added, so one model handles all.
 5. One linear layer gives a score per condition; sigmoid(score / temperature) is the calibrated probability.
About 1.1 M trainable numbers, versus ~31 M frozen in ECGFounder.
"""
import torch, torch.nn as nn
from .founder import STAGE_DIMS

LEADSET_CODES = {"12": 0, "limb6": 1, "II": 2, "page3x4": 3, "page6x2": 4}


class StageMixAdapter(nn.Module):
    def __init__(self, n_out, d=256, bottleneck=64):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d)) for c in STAGE_DIMS])
        self.mix = nn.Parameter(torch.zeros(len(STAGE_DIMS)))        # scalar-mix weights (softmax)
        self.leadset = nn.Embedding(len(LEADSET_CODES), d)           # lead-presence code
        self.adapter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, bottleneck), nn.GELU(),
                                     nn.Dropout(0.2), nn.Linear(bottleneck, d))
        self.head = nn.Linear(d, n_out)
        self.register_buffer("temperature", torch.ones(()))

    def forward(self, feats, leadset_code):
        parts, i = [], 0
        for c, p in zip(STAGE_DIMS, self.proj):
            parts.append(p(feats[:, i:i + c])); i += c
        w = torch.softmax(self.mix, 0)
        h = sum(wi * pi for wi, pi in zip(w, parts))
        h = h + self.leadset.weight[leadset_code]
        h = h + self.adapter(h)                                       # residual connection
        return self.head(h)
