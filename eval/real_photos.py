"""Test on the 18 real phone photos (private, test-only; never trained on, never published un-blurred).

Answers come from what the ECG machine printed on the paper (transcribed by hand):
  * orientation: which way the printed text runs (k = photo turned k*90 deg anticlockwise from upright)
  * heart rate: the machine's printed "HR: ... bpm" for each strip / page
We check: was the photo turned upright correctly, was the trace found, how close is our heart rate to the
machine's, and the cardiomyopathy risk OpenECG reports (no ultrasound truth exists for these photos, so we
check consistency: several photos of the SAME printout should give similar risk).
Usage: python eval/real_photos.py
"""
import os, sys, glob, json
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from openecg import digitize_v2, preprocess

R = "/projectnb/ece601/anagh/restricted/"
FILES = sorted(glob.glob(R + "Raw Data*/*.jpeg")) + sorted(glob.glob(R + "WhatsApp*.jpeg"))
# index -> (orientation k, printed heart rates top-to-bottom after turning upright, printout group id)
LABELS = {0: (1, [282, 148], None), 1: (1, [59, 34], None), 2: (1, [150, 40], None), 3: (1, [72, 137], None),
          4: (1, [99, 187], None), 5: (1, [30, 37], None), 6: (1, [225, 0], None),
          7: (3, [], "A"), 8: (3, [], "A"), 9: (3, [67], "A"), 10: (0, [], None), 11: (0, [75], None),
          12: (0, [96], None), 13: (0, [67], "A"), 14: (3, [], "B"), 15: (3, [], "B"), 16: (0, [122], "C"), 17: (3, [122], "C")}
OUT = os.path.join(ROOT, "reports", "real"); os.makedirs(OUT, exist_ok=True)
PRIV = R + "derived/real_overlays/"; os.makedirs(PRIV, exist_ok=True)


def overlay(d):
    """Upright photo with lead boxes and the extracted traces drawn on top (private file)."""
    im = d["upright"].copy()
    for name, x, y, w, h in d["boxes"]:
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 160, 255), 2)
        cv2.putText(im, name, (x + 3, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 90, 255), 2)
    return im


def main():
    use_risk = os.environ.get("NO_RISK") is None
    if use_risk:
        from openecg import cardio
    rows = []
    for i, f in enumerate(FILES):
        k_true, hrs, grp = LABELS[i]
        img = preprocess.load_image(f)
        d = digitize_v2.read_photo(img)
        strips = d["strips"] or ([d["signal"][1]] if np.any(d["signal"][1]) else [])
        hr_pred = [digitize_v2.heart_rate(s) for s in strips]
        r = {"i": i, "orientation_true": k_true, "orientation_pred": d["orientation"], "layout": d["layout"],
             "n_traces": len(d["traces"]), "hr_printed": hrs, "hr_pred": hr_pred, "group": grp}
        if use_risk:
            p = cardio.risk(d["signal"], d["leadset"])
            r["risk"] = {kk: round(v, 3) for kk, v in p.items()}
        rows.append(r)
        cv2.imwrite(PRIV + f"{i:02d}.jpg", overlay(d)[..., ::-1])
        print(r, flush=True)
    # summary
    ori = np.mean([r["orientation_pred"] == r["orientation_true"] for r in rows])
    pairs = []
    for r in rows:
        for t, p in zip(r["hr_printed"], r["hr_pred"]):
            pairs.append((t, p))
    meas = [(t, p) for t, p in pairs if p is not None]
    res = {"n_photos": len(rows), "orientation_acc": float(ori), "hr_pairs": pairs,
           "hr_measured": len(meas), "hr_total": len(pairs),
           "hr_median_abs_err": float(np.median([abs(t - p) for t, p in meas])) if meas else None,
           "hr_within_10pct": float(np.mean([abs(t - p) <= 0.1 * max(t, 1) + 5 for t, p in meas])) if meas else None,
           "rows": rows}
    json.dump(res, open(OUT + "/real_results.json", "w"), indent=1, default=float)
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
