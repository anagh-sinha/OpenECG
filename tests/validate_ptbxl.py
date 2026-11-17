"""Sanity check: ECGFounder on real PTB-XL records with known diagnoses (bypasses the photo stages)."""
import ast, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, wfdb
from openecg import classify
root = "/projectnb/ece601/anagh/data/ptbxl/"
df = pd.read_csv(root + "ptbxl_database.csv", index_col="ecg_id")
df["codes"] = df.scp_codes.apply(ast.literal_eval)
df = df[df.filename_hr.apply(lambda f: os.path.exists(root + f + ".hea"))]   # only a subset is on disk
print(len(df), "records available")
for code in ["NORM", "AFIB", "CLBBB", "IMI"]:
    rows = df[df.codes.apply(lambda c: c.get(code, 0) >= 80)].head(3)
    for eid, r in rows.iterrows():
        sig, _ = wfdb.rdsamp(root + r.filename_hr)          # (5000, 12) at 500 Hz, PTB-XL lead order
        top = classify.predict(sig.T, 3)
        print(f"{code:6s} ecg {eid:6d} ->", "; ".join(f"{n} {p:.2f}" for n, p in top))
