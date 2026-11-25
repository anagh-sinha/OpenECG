"""Cardiomyopathy and structural heart disease risk from an ECG signal.

Plain English: the frozen ECGFounder turns the ECG into features; the small adapter trained on 72,475
EchoNext ECGs (each matched to a heart ultrasound) turns them into calibrated probabilities for 12
ultrasound findings. The two most important for the patient:
  * weak heart pumping (left-ventricular ejection fraction <= 45%), the hallmark of dilated / failing
    heart muscle (cardiomyopathy),
  * thick heart wall (>= 13 mm), seen in hypertrophic cardiomyopathy and long-standing high blood pressure.
"""
import os
import numpy as np, torch
from . import founder
from .adapter import StageMixAdapter, LEADSET_CODES

WEIGHTS = os.environ.get("OPENECG_CARDIO", "/projectnb/ece601/anagh/restricted/derived/echonext_adapter.pt")
NAMES = {"lvef_lte_45_flag": "weak heart pumping (LVEF <= 45%), sign of cardiomyopathy",
         "lvwt_gte_13_flag": "thick heart wall (>= 13 mm), sign of hypertrophic cardiomyopathy",
         "shd_moderate_or_greater_flag": "any moderate-or-worse structural heart disease",
         "aortic_stenosis_moderate_or_greater_flag": "narrowed aortic valve",
         "aortic_regurgitation_moderate_or_greater_flag": "leaky aortic valve",
         "mitral_regurgitation_moderate_or_greater_flag": "leaky mitral valve",
         "tricuspid_regurgitation_moderate_or_greater_flag": "leaky tricuspid valve",
         "pulmonary_regurgitation_moderate_or_greater_flag": "leaky pulmonary valve",
         "rv_systolic_dysfunction_moderate_or_greater_flag": "weak right ventricle",
         "pericardial_effusion_moderate_large_flag": "fluid around the heart",
         "pasp_gte_45_flag": "high lung blood pressure",
         "tr_max_gte_32_flag": "high tricuspid jet speed (lung pressure sign)"}
_m = {}


def _load():
    if not _m:
        base, dev = founder.load()
        ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
        net = StageMixAdapter(len(ck["labels"])); net.load_state_dict(ck["state_dict"])
        _m.update(base=base, dev=dev, net=net.to(dev).eval(), mu=ck["mu"], sd=ck["sd"], labels=ck["labels"])
    return _m


@torch.no_grad()
def risk(signal_12x5000, leadset="12"):
    """Returns {label: probability} for the 12 echo findings."""
    m = _load()
    x = founder.normalize(np.asarray(signal_12x5000, np.float32)[None])
    f = founder.features(m["base"], x, m["dev"])[:, :founder.FEAT_DIM]
    z = torch.tensor((f - m["mu"]) / m["sd"], dtype=torch.float32, device=m["dev"])
    p = torch.sigmoid(m["net"](z, LEADSET_CODES[leadset]) / m["net"].temperature)[0].cpu().numpy()
    return dict(zip(m["labels"], map(float, p)))
