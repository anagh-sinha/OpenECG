"""End-to-end test: messy PHOTO of an ECG -> cardiomyopathy risk, scored against heart-ultrasound truth.

Plain English: we take ECGs from EchoNext's held-out TEST patients (never used in training), draw each one as
a messy phone photo (random page type, colours, rotation, blur, shadows, pen/finger blobs), and run the full
OpenECG photo pipeline on the picture. Because every test patient had a heart ultrasound, we can measure how
well the risk computed FROM THE PHOTO ranks patients with weak pumping above those without (AUROC), and
compare it with (a) the same model on the clean digital signal (best possible) and (b) the old pipeline
(no DINOv2 parser: assumes an upright 3x4 page).
Images are kept in memory only (EchoNext licence); only numbers are saved.
Usage: python eval/photo_e2e.py N
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "train"))
from render_v2 import draw_page, photo, LAYOUTS
from openecg import digitize_v2, cardio, founder, preprocess, digitize, classify

SRC = "/projectnb/ece601/anagh/restricted/echonext/"
OUT = os.path.join(ROOT, "reports", "e2e"); os.makedirs(OUT, exist_ok=True)
KEY = ["lvef_lte_45_flag", "lvwt_gte_13_flag", "shd_moderate_or_greater_flag"]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    meta = pd.read_csv(SRC + "echonext_metadata_100k.csv"); meta = meta[meta.split == "test"].reset_index(drop=True)
    w = np.load(SRC + "EchoNext_test_waveforms.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(len(meta), n, replace=False))
    rows = []; t0 = time.time()
    for k, i in enumerate(idx):
        rng = np.random.default_rng(90000 + int(i))
        sig = resample_poly(np.asarray(w[i, 0], np.float32).T, 2, 1, axis=-1) * 0.25   # 12 x 5000, ~mV scale
        lay = int(rng.integers(0, 3))
        page, mask, lmap = draw_page(sig, rng, LAYOUTS[lay])
        img, _, _, ori = photo(page, mask, lmap, rng, S=1344)
        r = {"i": int(i), "layout": LAYOUTS[lay], "true_ori": int(ori)}
        # (a) clean signal, same page type (best possible)
        ls = digitize_v2.LEADSET[LAYOUTS[lay]]
        clean = sig * (founder.page_mask(ls) if ls.startswith("page") else 1)
        if ls == "II":
            clean = np.zeros_like(sig); clean[1] = sig[1]
        pc = cardio.risk(clean, ls)
        # (b) new pipeline from the photo
        try:
            d = digitize_v2.read_photo(img)
            pn = cardio.risk(d["signal"], d["leadset"])
            r.update(pred_ori=d["orientation"], pred_layout=d["layout"], n_traces=len(d["traces"]),
                     hr_photo=digitize_v2.heart_rate(d["signal"][1]))
        except Exception as e:
            pn = {kk: np.nan for kk in pc}; r["error"] = str(e)[:80]
        # (c) old pipeline (no parser; assumes upright 3x4 page)
        try:
            old = digitize.digitize(preprocess.flatten(img))
            po = cardio.risk(classify.build_input(old), "page3x4")
        except Exception:
            po = {kk: np.nan for kk in pc}
        r["hr_clean"] = digitize_v2.heart_rate(sig[1])
        for kk in KEY:
            r[f"y_{kk}"] = int(meta.loc[i, kk]); r[f"clean_{kk}"] = pc[kk]; r[f"new_{kk}"] = pn[kk]; r[f"old_{kk}"] = po[kk]
        rows.append(r)
        if k % 25 == 0:
            print(k, n, f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT + "/e2e_rows.csv", index=False)
    res = {"n": n, "orientation_acc": float((df.pred_ori == df.true_ori).mean()),
           "layout_acc": float((df.pred_layout == df.layout).mean()), "auroc": {}, "auroc_by_layout": {}}
    for kk in KEY:
        y = df[f"y_{kk}"].values
        res["auroc"][kk] = {m: float(roc_auc_score(y, df[f"{m}_{kk}"].fillna(df[f"{m}_{kk}"].median()))) for m in ["clean", "new", "old"]}
        res["auroc"][kk]["corr_new_vs_clean"] = float(np.corrcoef(df[f"new_{kk}"].fillna(0), df[f"clean_{kk}"])[0, 1])
    for lay, g in df.groupby("layout"):
        res["auroc_by_layout"][lay] = {m: float(roc_auc_score(g[f"y_{KEY[0]}"], g[f"{m}_{KEY[0]}"].fillna(0.5))) for m in ["clean", "new", "old"]} | {"n": len(g)}
    ok = df.hr_photo.notna() & df.hr_clean.notna()
    res["hr_mae_bpm"] = float((df.hr_photo[ok] - df.hr_clean[ok]).abs().median()); res["hr_measured_frac"] = float(ok.mean())
    json.dump(res, open(OUT + "/e2e_results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
