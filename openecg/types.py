from dataclasses import dataclass, field
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@dataclass
class Digitized:
    signal: np.ndarray            # (12, N) in millivolts
    fs: int                       # samples per second
    quality: float                # 0..1 confidence from the digitizer
    notes: list = field(default_factory=list)


@dataclass
class Measurements:
    hr_bpm: float | None = None
    pr_ms: float | None = None
    qrs_ms: float | None = None
    qt_ms: float | None = None
    qtc_ms: float | None = None
    rr_cv: float | None = None    # RR variability; high => irregular rhythm
    notes: list = field(default_factory=list)

    def as_text(self) -> str:
        def f(v, u): return "not measurable" if v is None else f"{v:.0f} {u}"
        irregular = None if self.rr_cv is None else ("irregular" if self.rr_cv > 0.15 else "regular")
        return (f"Heart rate: {f(self.hr_bpm,'bpm')}; rhythm: {irregular or 'unknown'}; "
                f"PR: {f(self.pr_ms,'ms')}; QRS: {f(self.qrs_ms,'ms')}; "
                f"QT: {f(self.qt_ms,'ms')}; QTc (Bazett): {f(self.qtc_ms,'ms')}")
