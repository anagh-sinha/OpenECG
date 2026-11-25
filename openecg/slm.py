"""Patient explanation with a free, local, open-weight language model (Qwen2.5-7B-Instruct, Apache-2.0).

Plain English: code first turns the model's probabilities into plain risk levels ("high, 92%"), so the language
model never has to interpret raw numbers. The language model only explains those facts, in the patient's
language. Then automatic checks run: the weak-pumping percentage must appear, the text must be in the right
script (e.g. Devanagari for Hindi), and no condition outside the facts may be named. If a check fails, the model
retries (up to 2 times) with the list of problems. For emergencies, the "go to emergency care now" line is
written first by code (translated by the model), so it can never be missing or late.
("Kimi" models were checked: ~1 trillion parameters, not small or free to run, so Qwen2.5 was chosen.)
"""
import os, json, re
os.environ.setdefault("HF_HOME", "/projectnb/ece601/anagh/.cache/hf")
MODEL = os.environ.get("OPENECG_SLM", "Qwen/Qwen2.5-7B-Instruct")
_m = {}
SCRIPT = {"Hindi": r"[ऀ-ॿ]", "English": r"[A-Za-z]", "Spanish": r"[A-Za-zñáéíóú]"}
INVENTED = ["sinus rhythm", "atrial fibrillation", "heart attack", "myocardial infarction", "stroke", "arrhythmia"]
SYSTEM = ("You explain heart screening results to a patient in very simple words (reading age 12). Use ONLY the facts "
          "given. State each risk level exactly as given, with its percentage. Do not name any heart rhythm or condition "
          "that is not in the facts. Never suggest changing medicines. Say it is a screening estimate, not a diagnosis. "
          "Write ENTIRELY in {lang}. Use 4 short sections with headings: What the ECG shows / What it might mean / "
          "What to do next / Important.")


def level(p):
    return "high" if p >= 0.6 else ("moderate" if p >= 0.3 else "low")


def plain_facts(risk: dict, hr=None, urgency="routine"):
    """Turn probabilities into plain statements (deterministic; this is what the language model sees)."""
    from .cardio import NAMES
    lines = []
    for k in ["lvef_lte_45_flag", "lvwt_gte_13_flag"]:
        lines.append(f"Chance of {NAMES[k]}: {level(risk[k])} ({round(100 * risk[k])}%)")
    others = sorted([k for k in risk if k not in ("lvef_lte_45_flag", "lvwt_gte_13_flag", "shd_moderate_or_greater_flag")],
                    key=lambda k: -risk[k])[:2]
    for k in others:
        if risk[k] >= 0.3:
            lines.append(f"Chance of {NAMES[k]}: {level(risk[k])} ({round(100 * risk[k])}%)")
    if hr:
        lines.append(f"Heart rate: {round(hr)} beats per minute")
    return {"facts": lines, "urgency": urgency, "weak_pumping_percent": round(100 * risk["lvef_lte_45_flag"])}


def _load():
    if not _m:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        _m["tok"] = AutoTokenizer.from_pretrained(MODEL)
        _m["lm"] = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    return _m


def _gen(system, user, n=420):
    m = _load(); tok, lm = m["tok"], m["lm"]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(lm.device)
    out = lm.generate(**enc, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def check(text, pf, lang):
    """List of problems (empty = passes)."""
    probs = []; t = text.lower()
    norm = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))   # Hindi digits count too
    if str(pf["weak_pumping_percent"]) not in norm:
        probs.append(f"the weak-pumping percentage {pf['weak_pumping_percent']}% is missing")
    letters = re.findall(r"[^\W\d_]", text)
    if letters and len(re.findall(SCRIPT.get(lang, r"\w"), text)) / len(letters) < 0.6:
        probs.append(f"not written in {lang}")
    for w in INVENTED:
        if w in t and not any(w in f.lower() for f in pf["facts"]):
            probs.append(f"names '{w}', which is not in the facts")
    return probs


def explain(pf: dict, lang="English"):
    """Returns (text, problems_after_last_try, attempts)."""
    user = f"Facts:\n- " + "\n- ".join(pf["facts"])
    note = ""; text = ""; probs = []
    for attempt in range(1, 4):
        text = _gen(SYSTEM.format(lang=lang), user + (f"\n\nFix these problems: {note}" if note else ""))
        probs = check(text, pf, lang)
        if not probs:
            break
        note = "; ".join(probs)
    if pf["urgency"] == "seek_emergency_care":       # guaranteed first line, written by code, translated by the model
        first = "Go to emergency care now." if lang == "English" else _gen(
            f"Translate into {lang}. Reply with the translation only.", "Go to emergency care now.", 40)
        text = "⚠ " + first.strip() + "\n\n" + text
    return text, probs, attempt
