"""Authoritative cardiomyopathy text from NIH MedlinePlus Connect (free, no key)."""
import html, json, re, urllib.parse, urllib.request
from functools import lru_cache


@lru_cache(maxsize=4)
def cardiomyopathy_summary(icd10: str = "I42.9", max_chars: int = 2500) -> str:
    q = urllib.parse.urlencode({"mainSearchCriteria.v.cs": "2.16.840.1.113883.6.90", "mainSearchCriteria.v.c": icd10,
                                "informationRecipient.languageCode.c": "en", "knowledgeResponseType": "application/json"})
    try:
        with urllib.request.urlopen("https://connect.medlineplus.gov/service?" + q, timeout=10) as r:
            entry = json.load(r)["feed"]["entry"][0]
        text = html.unescape(re.sub(r"<[^>]+>", " ", entry["summary"]["_value"]))
        return re.sub(r"\s+", " ", text).strip()[:max_chars]
    except Exception:
        return ""
