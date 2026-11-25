"""Explanation test: language model on OpenECG's real predictions for EchoNext test patients.
Cases: highest-risk, lowest-risk and an emergency case; 3 languages; automatic checks; up to 2 retries.
Usage: python eval/slm_eval.py
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from openecg import slm
from echonext_adapter import LABELS

p = np.load(os.path.join(ROOT, "reports/echonext/test_pred_ensemble_12.npy"))
mid = int(np.argsort(p[:, 0])[int(0.9 * len(p))])
risk = lambda r: dict(zip(LABELS, map(float, r)))
cases = {"high_risk": slm.plain_facts(risk(p[mid]), 88, "see_doctor_soon"),
         "low_risk": slm.plain_facts(risk(p[np.argmin(p[:, 0])]), 68, "routine"),
         "emergency": slm.plain_facts(risk(p[mid]), 178, "seek_emergency_care")}
out = {}; first_ok = final_ok = n = 0
for c, f in cases.items():
    for lang in ["English", "Hindi", "Spanish"]:
        t, pr, att = slm.explain(f, lang); n += 1; final_ok += not pr; first_ok += (att == 1 and not pr)
        out[f"{c}/{lang}"] = {"facts": f, "text": t, "problems": pr, "attempts": att}
        print("=====", c, lang, pr, att, "\n", t[:500], flush=True)
out["pass_first_try"] = first_ok / n; out["pass_after_retries"] = final_ok / n
os.makedirs(os.path.join(ROOT, "reports/slm"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "reports/slm/slm_outputs.json"), "w"), ensure_ascii=False, indent=1)
print("pass first try", first_ok, "/", n, " after retries", final_ok, "/", n)
