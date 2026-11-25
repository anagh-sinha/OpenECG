"""Step 3 of the "hidden heart disease" experiment: partial fine-tuning (parameter-efficient).

Plain English
-------------
The adapter (step 2) only reads ECGFounder's frozen summaries. Here we let the model adapt a little more:
the first 5 stages of ECGFounder stay frozen (they detect general ECG shapes learned from 10.8M ECGs),
and only the LAST stage plus a new 12-condition output layer are trained on raw EchoNext waveforms.
That is a fraction of the weights (printed at start) and trains in minutes on one GPU.
Lead dropout: each training ECG is randomly shown as 12-lead, 6-limb-lead or lead-II-only, so the model
also works on single rhythm strips. The best epoch is chosen on the validation split; test is used once.
Usage: python eval/echonext_partial_ft.py [--small] [--epochs 4]
"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from openecg import founder
from echonext_adapter import LABELS, aurocs, boot_ci, ece

SRC = "/projectnb/ece601/anagh/restricted/echonext/"
OUT = os.path.join(ROOT, "reports", "echonext")
WOUT = "/projectnb/ece601/anagh/restricted/derived/echonext_partial_ft.pt"
KEEP = {"12": list(range(12)), "limb6": list(range(6)), "II": [1]}
dev = "cuda"
torch.manual_seed(0); np.random.seed(0)


class Model(nn.Module):
    def __init__(self, base, n_out, n_train_stages=1):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        for st in base.stage_list[-n_train_stages:]:       # unfreeze only the last stages
            for p in st.parameters():
                p.requires_grad_(True)
        self.head = nn.Linear(1024, n_out)
        self.register_buffer("temperature", torch.ones(()))

    def forward(self, x):
        b = self.base
        h = b.first_activation(b.first_conv(x))
        for st in b.stage_list:
            h = st(h)
        return self.head(h.mean(-1))


def prep(x_np, keep=None, rand_drop=False):
    """numpy B x 2500 x 12 (250 Hz) -> GPU B x 12 x 5000 (500 Hz), per-ECG z-scored, missing leads zeroed."""
    x = torch.as_tensor(np.asarray(x_np, np.float32), device=dev).transpose(1, 2)
    x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
    x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-8)
    if rand_drop:                                           # per-ECG random lead set
        r = torch.rand(len(x), device=dev)
        m = torch.ones_like(x[:, :, :1])
        m[r < 1 / 3, 6:] = 0                                # limb leads only
        ii = r > 2 / 3
        m[ii] = 0; m[ii, 1] = 1                             # lead II only
        x = x * m
    elif keep is not None and len(keep) < 12:
        m = torch.zeros_like(x[:, :, :1]); m[:, keep] = 1; x = x * m
    return x


@torch.no_grad()
def predict(model, w, n, keep, bs=512, logits=False):
    model.eval(); out = []
    for i in range(0, n, bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(prep(w[i:min(i + bs, n), 0], keep)).float()
        out.append(z if logits else torch.sigmoid(z / model.temperature))
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--small", action="store_true")
    ap.add_argument("--epochs", type=int, default=4); a = ap.parse_args()
    meta = pd.read_csv(SRC + "echonext_metadata_100k.csv")
    W = {s: np.load(SRC + f"EchoNext_{s}_waveforms.npy", mmap_mode="r") for s in ["train", "val", "test"]}
    Y = {s: meta[meta.split == s][LABELS].values.astype(np.float32) for s in W}
    N = {s: (512 if a.small else len(Y[s])) for s in W}
    base, _ = founder.load("cuda")
    model = Model(base, len(LABELS)).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad); n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_tr/1e6:.1f}M of {n_all/1e6:.1f}M weights ({100*n_tr/n_all:.0f}%)", flush=True)
    opt = torch.optim.AdamW([{"params": model.head.parameters(), "lr": 1e-3},
                             {"params": [p for p in base.parameters() if p.requires_grad], "lr": 1e-4}], weight_decay=1e-2)
    pos = Y["train"].mean(0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / np.maximum(pos, 1e-3), device=dev).clamp(max=20))
    bs = 256; chunks = np.arange(0, N["train"], bs); steps = a.epochs * len(chunks)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-3, 1e-4], total_steps=steps, pct_start=0.1)
    best, best_sd, log = -1, None, []
    for ep in range(a.epochs):
        model.train(); np.random.shuffle(chunks); t0 = time.time()
        for k, i in enumerate(chunks):                      # contiguous chunks: fast reads from the big file
            j = min(i + bs, N["train"])
            x = prep(W["train"][i:j, 0], rand_drop=True); y = torch.as_tensor(Y["train"][i:j], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x).float(), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if k % 50 == 0:
                print(f"ep {ep} step {k}/{len(chunks)} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        val = {s: float(np.nanmean(aurocs(Y["val"][:N["val"]], predict(model, W["val"], N["val"], KEEP[s])))) for s in KEEP}
        score = float(np.mean(list(val.values()))); log.append({"epoch": ep, **val})
        print(f"epoch {ep} val macro AUROC {val}", flush=True)
        if score > best:
            best, best_sd = score, {n_: v.detach().clone() for n_, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    # temperature scaling on validation (12 leads)
    z = torch.tensor(predict(model, W["val"], N["val"], KEEP["12"], logits=True)); yy = torch.tensor(Y["val"][:N["val"]])
    t = torch.ones(1, requires_grad=True); o = torch.optim.LBFGS([t], max_iter=100)
    def cl():
        o.zero_grad(); l = F.binary_cross_entropy_with_logits(z / t, yy); l.backward(); return l
    o.step(cl); model.temperature.fill_(float(t.detach().clamp(0.5, 5)))
    yte = Y["test"][:N["test"]]
    P = {s: predict(model, W["test"], N["test"], KEEP[s]) for s in KEEP}
    res = {"trainable_weights": n_tr, "all_weights": n_all, "epochs_log": log, "temperature": float(model.temperature),
           "test": {s: aurocs(yte, P[s]) for s in KEEP},
           "ci95_12": {LABELS[j]: boot_ci(yte[:, j], P["12"][:, j], 200 if a.small else 1000) for j in range(3)},
           "ece_12": [ece(yte[:, j], P["12"][:, j]) for j in range(len(LABELS))]}
    sfx = "_small" if a.small else ""
    json.dump(res, open(OUT + f"/results_partial_ft{sfx}.json", "w"), indent=1)
    if not a.small:
        np.save(OUT + "/test_pred_partial_ft_12.npy", P["12"])
        torch.save({"state_dict": {k: v for k, v in model.state_dict().items()}, "labels": LABELS}, WOUT)
    print({s: round(float(np.nanmean(v)), 3) for s, v in res["test"].items()},
          "LVEF<=45:", round(res["test"]["12"][0], 3), "wall>=13mm:", round(res["test"]["12"][1], 3), "SHD:", round(res["test"]["12"][2], 3))


if __name__ == "__main__":
    main()
