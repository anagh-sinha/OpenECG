from functools import lru_cache
from . import preprocess, digitize, measure, classify, facts as facts_mod, grounding, explainer, safety, lang


@lru_cache(maxsize=1)
def _cfg():
    return facts_mod.load_config()


def fallback_card(facts, code: str, cfg, reference: str) -> str:
    """No-LLM result. Only explanatory sentences are machine-translated; finding names stay in the
    model's English medical terms, because isolated terms are mistranslated by the open-source translator."""
    ft, tr = cfg["fallback_texts"], lambda t: lang.translate(t, code, cfg)
    names = {"heart_rate_bpm": "Heart rate (bpm)", "qrs_ms": "QRS (ms)", "qtc_ms": "QTc (ms)"}
    head = ft["verdict"][facts.verdict] + (f" ({facts.confidence}%)" if facts.confidence is not None else "")
    parts = [tr(head)]
    if facts.findings:
        parts += [tr(ft["findings_header"])] + [f"- {f.label} ({int(f.probability * 100)}%)" for f in facts.findings]
    if facts.measurements:
        parts += [tr(ft["measurements_header"])] + [f"- {names[k]}: {v}" for k, v in facts.measurements.items()]
    if reference:
        parts.append(tr(reference))
    parts += [tr(ft["emergency"]), tr(ft["disclaimer"])]
    return "\n\n".join(parts)


def analyze(image_bytes: bytes, language: str = "en") -> dict:
    cfg = _cfg()
    img = preprocess.flatten(preprocess.load_image(image_bytes))
    d = digitize.digitize(img)
    m = measure.measure(d)
    probs = dict(classify.classify(d, top_k=150))               # all 150 ECGFounder labels; {} if unavailable
    facts = facts_mod.build(m.__dict__, probs or None, cfg)
    reference = grounding.cardiomyopathy_summary(cfg["grounding"]["icd10"])
    name, note, text, source = lang.english_name(language), "", None, "fallback"
    for _ in range(2):                                          # one retry with the safety check's complaints
        rep, model = explainer.explain(facts, name, reference, cfg, note)
        if rep is None:
            break
        problems = safety.check(rep, facts, language)
        if not problems:
            text, source = explainer.render(rep), f"llm:{model}"
            break
        note = "; ".join(problems)
    if text is None:
        text = fallback_card(facts, language, cfg, reference)
    return {"facts": facts.model_dump(), "report": text, "source": source, "language": language,
            "measurements": m.__dict__, "digitizer_notes": d.notes}
