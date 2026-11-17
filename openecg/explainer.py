"""Explainer layer: an LLM (through LiteLLM, so the provider is just config) writes the report from the facts."""
import json, os
from pydantic import BaseModel
import litellm

litellm.suppress_debug_info = True
PROMPT = os.path.join(os.path.dirname(__file__), "..", "prompts", "explain.md")


class Report(BaseModel):
    verdict_and_confidence: str
    what_was_found: list[str]
    cardiomyopathy_explained: str
    cardiomyopathy_relevance: str
    next_steps: list[str]
    emergency_signs: str
    disclaimer: str


def explain(facts, language: str, reference: str, cfg: dict, note: str = ""):
    """Try each configured model in order. Returns (Report | None, model_name)."""
    system = open(PROMPT).read() + "\nSchema:\n" + json.dumps(Report.model_json_schema())
    user = json.dumps({"language": language, "facts": facts.model_dump(), "reference_text": reference,
                       "fix_these_problems": note}, ensure_ascii=False)
    for model in cfg["llm"]["models"]:
        if not os.environ.get(cfg["llm"]["keys"].get(model.split("/")[0], "")):
            continue                                   # no key for this provider: skip it
        try:
            r = litellm.completion(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   temperature=cfg["llm"]["temperature"], timeout=cfg["llm"]["timeout"])
            txt = r.choices[0].message.content
            return Report.model_validate_json(txt[txt.index("{"): txt.rindex("}") + 1]), model
        except Exception:
            continue
    return None, ""


def render(r: Report) -> str:
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs)
    return "\n\n".join([r.verdict_and_confidence, bullets(r.what_was_found), r.cardiomyopathy_explained, r.cardiomyopathy_relevance,
                        bullets(r.next_steps), r.emergency_signs, r.disclaimer])
