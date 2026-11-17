"""Facts layer: measurements + classifier probabilities -> language-neutral, validated JSON. No prose."""
from typing import Literal
import yaml, os
from pydantic import BaseModel

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_config() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


class Finding(BaseModel):
    label: str
    probability: float
    urgent: bool = False
    cardiomyopathy_clue: bool = False


class Facts(BaseModel):
    verdict: Literal["urgent", "abnormal", "likely_normal", "uncertain", "unavailable"]
    confidence: int | None = None
    measurements: dict[str, float] = {}
    measurement_flags: list[str] = []
    findings: list[Finding] = []
    photo_reading_is_experimental: bool = True


def build(meas: dict, probs: dict | None, cfg: dict) -> Facts:
    t = cfg["thresholds"]
    m = {k: round(v) for k, v in (("heart_rate_bpm", meas.get("hr_bpm")), ("qrs_ms", meas.get("qrs_ms")),
                                  ("qtc_ms", meas.get("qtc_ms"))) if isinstance(v, (int, float))}
    flags = []
    if 30 <= m.get("heart_rate_bpm", 0) <= 250:
        flags += ["fast_heart_rate"] * (m["heart_rate_bpm"] > t["hr_high"]) + ["slow_heart_rate"] * (m["heart_rate_bpm"] < t["hr_low"])
    flags += ["wide_qrs"] * (m.get("qrs_ms", 0) > t["qrs_wide_ms"]) + ["long_qtc"] * (m.get("qtc_ms", 0) > t["qtc_long_ms"])
    flags += ["irregular_rhythm"] * ((meas.get("rr_cv") or 0) > t["irregular_rr_cv"])
    if not probs:
        return Facts(verdict="unavailable", measurements=m, measurement_flags=flags)
    generic = set(cfg["generic_labels"])
    findings = [Finding(label=l, probability=round(p, 2),
                        urgent=any(k in l.upper() for k in cfg["urgent_keywords"]),
                        cardiomyopathy_clue=any(k in l.upper() for k in cfg["cardiomyopathy_keywords"]))
                for l, p in sorted(probs.items(), key=lambda kv: -kv[1]) if l not in generic and p >= t["finding_min"]]
    p_abn, p_norm = probs.get("ABNORMAL ECG", 0.0), probs.get("NORMAL ECG", 0.0)
    if any(f.urgent and f.probability >= t["verdict_min"] for f in findings):
        verdict, conf = "urgent", max(f.probability for f in findings if f.urgent)
    elif p_abn >= t["verdict_min"] or findings:
        verdict, conf = "abnormal", max(p_abn, 0.5)
    elif p_norm >= t["verdict_min"] and p_abn < t["normal_max_abnormal"]:
        verdict, conf = "likely_normal", (p_norm + 1 - p_abn) / 2
    else:
        verdict, conf = "uncertain", max(p_norm, p_abn)
    return Facts(verdict=verdict, confidence=min(99, round(100 * conf)), measurements=m,
                 measurement_flags=flags, findings=findings)
