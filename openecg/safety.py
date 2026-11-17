"""Safety layer: checks an LLM report against the facts before a patient sees it."""
import unicodedata
from . import lang


def _ascii_digits(s: str) -> str:
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)


def check(report, facts, code: str) -> list[str]:
    problems = []
    if facts.confidence is not None and str(facts.confidence) not in _ascii_digits(report.verdict_and_confidence):
        problems.append(f"the verdict line must state the confidence {facts.confidence}%")
    for name in ("what_was_found", "next_steps"):
        if not getattr(report, name):
            problems.append(f"{name} is empty")
    for name in ("cardiomyopathy_explained", "emergency_signs", "disclaimer"):
        if len(getattr(report, name).strip()) < 20:
            problems.append(f"{name} is missing")
    if facts.findings and len(report.what_was_found) < min(len(facts.findings), 3):
        problems.append("every important finding must be explained")
    body = " ".join([report.verdict_and_confidence, report.cardiomyopathy_explained, *report.next_steps])
    if lang.script_ratio(body, code) < 0.5:
        problems.append(f"write in {lang.english_name(code)} using its own script")
    return problems
