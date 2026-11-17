"""Language layer: language list/names from babel; open-source NLLB-200 translation for the fallback path."""
import re, unicodedata
from functools import lru_cache
import pycountry
from babel import Locale
from babel.core import get_global

SCRIPT_BLOCK = {"Deva": "DEVANAGARI", "Beng": "BENGALI", "Taml": "TAMIL", "Telu": "TELUGU", "Gujr": "GUJARATI",
                "Knda": "KANNADA", "Mlym": "MALAYALAM", "Guru": "GURMUKHI", "Arab": "ARABIC", "Hans": "CJK", "Latn": "LATIN"}
NLLB = "facebook/nllb-200-distilled-600M"


def supported(cfg) -> list[tuple[str, str]]:
    """[(label, code)] for the dropdown, e.g. ('हिन्दी (Hindi)', 'hi')."""
    out = []
    for c in cfg["languages"]:
        loc = Locale.parse(c)
        out.append((f"{loc.get_display_name(c)} ({loc.get_display_name('en')})", c))
    return out


def english_name(code: str) -> str:
    return Locale.parse(code).get_display_name("en")


def script_of(code: str) -> str:
    parts = get_global("likely_subtags").get(code, code).split("_")      # e.g. hi_Deva_IN
    return next((x for x in parts[1:] if len(x) == 4), "Latn")


def script_ratio(text: str, code: str) -> float:
    """Share of letters written in the language's own script (for the safety check)."""
    block = SCRIPT_BLOCK.get(script_of(code), "LATIN")
    letters = [ch for ch in text if ch.isalpha()]
    return sum(block in unicodedata.name(ch, "") for ch in letters) / max(len(letters), 1)


def nllb_code(code: str, cfg) -> str:
    if code in cfg.get("nllb_overrides", {}):
        return cfg["nllb_overrides"][code]
    return f"{pycountry.languages.get(alpha_2=code).alpha_3}_{script_of(code)}"


@lru_cache(maxsize=1)
def _model():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(NLLB), AutoModelForSeq2SeqLM.from_pretrained(NLLB)


_cache: dict = {}


def translate(text: str, code: str, cfg) -> str:
    """English -> target language with NLLB-200 (open source, CPU). Cached, because the fixed sentences repeat."""
    key = (text, code)
    if key not in _cache:
        _cache[key] = _translate(text, code, cfg)
    return _cache[key]


def _translate(text: str, code: str, cfg) -> str:
    if code == "en" or not text.strip():
        return text
    tok, model = _model()
    tok.src_lang = "eng_Latn"
    out = []
    for line in text.split("\n"):
        if not line.strip():
            out.append(line); continue
        parts = []
        for part in re.split(r"(?<=[.!?])\s+", line):
            ids = tok(part, return_tensors="pt", truncation=True, max_length=256)
            gen = model.generate(**ids, forced_bos_token_id=tok.convert_tokens_to_ids(nllb_code(code, cfg)), max_new_tokens=300, max_length=None)
            parts.append(tok.batch_decode(gen, skip_special_tokens=True)[0])
        out.append(" ".join(parts))
    return "\n".join(out)
