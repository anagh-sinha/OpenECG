"""Step 2 of the "hidden heart disease" experiment: train small adapters on frozen ECGFounder features.

Plain English
-------------
Each ECG has been turned into 3232 numbers (summaries of ECGFounder's 7 stages, see echonext_features.py).
Echocardiograms (ultrasound of the heart, the reference test) tell us which patients really had weak
pumping (LVEF <= 45%, the usual sign of a dilated/failing heart muscle = cardiomyopathy), thick walls
(>= 13 mm, a sign of hypertrophic cardiomyopathy), valve disease, etc. We teach a SMALL model to predict
those 12 echo labels from the ECG features. ECGFounder itself is never changed.

Models compared (all evaluated once on EchoNext's official test split):
  A  "machine numbers": logistic regression on the 7 numbers an ECG machine prints (age, sex, rate, PR, QRS, QTc)
  B  "linear probe": logistic regression on ECGFounder's LAST stage only (12 leads)
  C  "adapter, 12 leads": our adapter on ALL 7 stages, trained on 12-lead ECGs only
  D  "adapter + lead dropout": same adapter, trained on a mix of 12-lead, 6-limb-lead and lead-II-only
     versions, told which version it sees (lead-presence code) -> works on single rhythm strips too.
Adapter = learned weighted mix of the 7 stages (scalar mix) -> residual bottleneck (x + small MLP(x)) -> 12 outputs.
Confidence is calibrated with temperature scaling on the validation split.
Usage: python eval/echonext_adapter.py [--small]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from openecg.founder import STAGE_DIMS, FEAT_DIM
from openecg.adapter import StageMixAdapter, LEADSET_CODES

SRC = "/projectnb/ece601/anagh/restricted/echonext/"
FEA = "/projectnb/ece601/anagh/restricted/derived/echonext_feats/"
OUT = os.path.join(ROOT, "reports", "echonext"); os.makedirs(OUT, exist_ok=True)
WOUT = "/projectnb/ece601/anagh/restricted/derived/echonext_adapter.pt"     # trained on restricted data: kept private
LABELS = ["lvef_lte_45_flag", "lvwt_gte_13_flag", "shd_moderate_or_greater_flag",
          "aortic_stenosis_moderate_or_greater_flag", "aortic_regurgitation_moderate_or_greater_flag",
          "mitral_regurgitation_moderate_or_greater_flag", "tricuspid_regurgitation_moderate_or_greater_flag",
          "pulmonary_regurgitation_moderate_or_greater_flag", "rv_systolic_dysfunction_moderate_or_greater_flag",
          "pericardial_effusion_moderate_large_flag", "pasp_gte_45_flag", "tr_max_gte_32_flag"]
SETS = list(LEADSET_CODES)                        # "12", "limb6", "II"
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


def load(split, small):
    m = pd.read_csv(SRC + "echonext_metadata_100k.csv")
    m = m[m.split == split].reset_index(drop=True)
    sfx = "_small" if small else ""
    X = {k: np.load(FEA + f"{split}_{k}{sfx}.npy", mmap_mode="r") for k in SETS}
    n = X["12"].shape[0]
    tab = np.load(SRC + f"EchoNext_{split}_tabular_features.npy")[:n]
    return m.iloc[:n], X, m[LABELS].values[:n].astype(np.float32), tab


def lr(X, y, Xt, C=1.0):
    """Logistic regression; if a tiny smoke-test split has one class only, predict its rate."""
    if y.min() == y.max():
        return np.full(len(Xt), float(y.mean()))
    return LogisticRegression(max_iter=3000, C=C).fit(X, y).predict_proba(Xt)[:, 1]


def aurocs(y, p):
    return [roc_auc_score(y[:, j], p[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan for j in range(y.shape[1])]


def boot_ci(y, p, n=1000):
    """95% bootstrap interval of the AUROC (resample test patients with replacement)."""
    r = np.random.default_rng(0); s = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            s.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def ece(y, p, bins=10):
    """Expected calibration error: average gap between stated confidence and observed frequency."""
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        k = (p >= a) & (p < b)
        if k.any():
            e += k.mean() * abs(p[k].mean() - y[k].mean())
    return float(e)


def train_adapter(Xtr, ytr, Xva, yva, mu, sd, sets, epochs):
    net = StageMixAdapter(len(LABELS)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    pos = ytr.mean(0); pw = torch.tensor((1 - pos) / np.maximum(pos, 1e-3), device=dev).clamp(max=20)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)       # class-weighted: rare diseases count more
    Yt = torch.tensor(ytr, device=dev)
    T = {k: torch.tensor((np.asarray(Xtr[k][:, :FEAT_DIM], np.float32) - mu) / sd, device=dev) for k in sets}
    best, best_sd = -1, None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Yt), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            k = sets[np.random.randint(len(sets))]      # lead dropout: random lead set per batch
            loss = lossf(net(T[k][b], LEADSET_CODES[k]), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        score = np.nanmean([np.nanmean(aurocs(yva, predict(net, Xva, k, mu, sd))) for k in sets])
        if score > best:
            best, best_sd = score, {n_: v.clone() for n_, v in net.state_dict().items()}
        print(f"  epoch {ep} val macro AUROC {score:.4f}", flush=True)
    net.load_state_dict(best_sd)
    return net


@torch.no_grad()
def predict(net, X, k, mu, sd, logits=False):
    net.eval()
    x = torch.tensor((np.asarray(X[k][:, :FEAT_DIM], np.float32) - mu) / sd, device=dev)
    z = net(x, LEADSET_CODES[k])
    return (z if logits else torch.sigmoid(z / net.temperature)).cpu().numpy()


def fit_temperature(net, X, y, mu, sd):
    """Temperature scaling (one number): makes '70% confident' mean right about 70% of the time."""
    z = torch.tensor(predict(net, X, "12", mu, sd, logits=True)); yy = torch.tensor(y)
    t = torch.ones(1, requires_grad=True); opt = torch.optim.LBFGS([t], max_iter=100)
    def cl():
        opt.zero_grad(); l = nn.functional.binary_cross_entropy_with_logits(z / t, yy); l.backward(); return l
    opt.step(cl); net.temperature.fill_(float(t.detach().clamp(0.5, 5)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--small", action="store_true"); a = ap.parse_args()
    mtr, Xtr, ytr, ttr = load("train", a.small); mva, Xva, yva, tva = load("val", a.small)
    mte, Xte, yte, tte = load("test", a.small)
    mu = np.asarray(Xtr["12"][:, :FEAT_DIM], np.float32).mean(0); sd = np.asarray(Xtr["12"][:, :FEAT_DIM], np.float32).std(0) + 1e-4
    ep = 2 if a.small else 30
    res = {"labels": LABELS, "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
           "prevalence_test": yte.mean(0).tolist(), "models": {}}

    # A: machine-printed numbers only
    A = [lr(ttr, ytr[:, j], tte) for j in range(len(LABELS))]
    res["models"]["A_machine_numbers"] = {"12": aurocs(yte, np.stack(A, 1))}
    # B: linear probe on the last stage, 12 leads
    last = slice(FEAT_DIM - STAGE_DIMS[-1], FEAT_DIM)
    f = lambda X, k: (np.asarray(X[k][:, last], np.float32) - mu[last]) / sd[last]
    res["models"]["B_linear_probe_last_layer"] = {k: aurocs(yte, np.stack(
        [lr(f(Xtr, "12"), ytr[:, j], f(Xte, k), C=0.05) for j in range(len(LABELS))], 1)) for k in SETS}
    # C and D: adapters
    for name, sets in [("C_adapter_12lead_only", ["12"]), ("D_adapter_lead_dropout", SETS)]:
        print(name, flush=True)
        net = train_adapter(Xtr, ytr, Xva, yva, mu, sd, sets, ep)
        fit_temperature(net, Xva, yva, mu, sd)
        P = {k: predict(net, Xte, k, mu, sd) for k in SETS}
        res["models"][name] = {k: aurocs(yte, P[k]) for k in SETS}
        res["models"][name]["stage_weights"] = torch.softmax(net.mix, 0).tolist()
        if name.startswith("D"):
            p = P["12"]
            res["D_details"] = {
                "auprc_12": [float(average_precision_score(yte[:, j], p[:, j])) for j in range(len(LABELS))],
                "ci95_12": {LABELS[j]: boot_ci(yte[:, j], p[:, j], 200 if a.small else 1000) for j in range(3)},
                "ece_12": [ece(yte[:, j], p[:, j]) for j in range(len(LABELS))],
                "temperature": float(net.temperature),
                "fairness_auroc": {}}
            sex = mte.sex.values; age = mte.age_at_ecg.values
            groups = {"female": sex == "female", "male": sex == "male", "age<50": age < 50,
                      "age50-69": (age >= 50) & (age < 70), "age>=70": age >= 70}
            for g, k in groups.items():
                res["D_details"]["fairness_auroc"][g] = aurocs(yte[k][:, :3], p[k][:, :3]) + [int(k.sum())]
            np.save(OUT + "/test_pred_D_12.npy", p) if not a.small else None
            torch.save({"state_dict": net.state_dict(), "mu": mu, "sd": sd, "labels": LABELS}, WOUT)
    json.dump(res, open(OUT + f"/results{'_small' if a.small else ''}.json", "w"), indent=1)
    for mname, r in res["models"].items():
        print(mname, {k: round(float(np.nanmean(v)), 3) for k, v in r.items() if k in SETS},
              "LVEF<=45:", round(r["12"][0], 3), "wall>=13mm:", round(r["12"][1], 3), "any SHD:", round(r["12"][2], 3))


if __name__ == "__main__":
    main()
