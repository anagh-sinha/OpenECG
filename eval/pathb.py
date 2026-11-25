"""Path B: read cardiomyopathy risk DIRECTLY from the photo (no tracing), taught by the ECG foundation model.

Plain English
-------------
Tracing the line from a photo loses the subtle wave shapes that reveal weak heart muscle. So instead:
  * Student: DINOv2 looks at the photo. Its first 10 blocks stay frozen; only the last 2 blocks and a small
    attention-pooling head are trained (parameter-efficient).
  * Teacher: the frozen ECGFounder reads the CLEAN digital ECG behind the same photo. The student learns to
    reproduce the teacher's internal features (knowledge distillation) AND to predict the 12 heart-ultrasound
    findings directly.
Loss = class-weighted cross-entropy on the 12 echo labels + 0.5 x mean-squared error to the teacher features.
Best epoch chosen on validation photos; test photos (held-out patients) used once.
Usage: python eval/pathb.py [--epochs 8]
"""
import os, sys, glob, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from openecg import founder
from openecg.parser import MEAN, STD
from echonext_adapter import LABELS, aurocs, boot_ci, ece

SRC = "/projectnb/ece601/anagh/restricted/echonext/"; PH = "/projectnb/ece601/anagh/restricted/derived/photos/"
OUT = os.path.join(ROOT, "reports", "pathb"); os.makedirs(OUT, exist_ok=True)
LS = ["page3x4", "page6x2", "II"]
dev = "cuda"; torch.manual_seed(0); np.random.seed(0)


def load_split(split):
    imgs, idx, lay = [], [], []
    for f in sorted(glob.glob(PH + f"{split}_*_img.npy"), key=lambda s: int(s.split("_")[-3])):
        imgs.append(np.load(f, mmap_mode="r")); m = np.load(f.replace("_img.npy", "_meta.npz"))
        idx.append(m["idx"]); lay.append(m["layout"])
    meta = pd.read_csv(SRC + "echonext_metadata_100k.csv"); meta = meta[meta.split == split].reset_index(drop=True)
    idx = np.concatenate(idx)
    return imgs, idx, np.concatenate(lay), meta[LABELS].values[idx].astype(np.float32), meta.iloc[idx]


def get_imgs(imgs, rows):
    out, off = [], 0
    starts = np.cumsum([0] + [len(a) for a in imgs])
    return np.stack([imgs[np.searchsorted(starts, r, "right") - 1][r - starts[np.searchsorted(starts, r, "right") - 1]] for r in rows])


class Student(nn.Module):
    def __init__(self, n_out, n_feat, n_train_blocks=2):
        super().__init__()
        from transformers import AutoModel
        os.environ.setdefault("HF_HOME", "/projectnb/ece601/anagh/.cache/hf")
        self.vit = AutoModel.from_pretrained("facebook/dinov2-small")
        for p in self.vit.parameters():
            p.requires_grad_(False)
        for blk in self.vit.encoder.layer[-n_train_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        d = 768
        self.q = nn.Parameter(torch.randn(4, d) * 0.02)
        self.att = nn.MultiheadAttention(d, 8, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 512), nn.GELU(), nn.Dropout(0.2))
        self.cls = nn.Linear(512, n_out); self.feat = nn.Linear(512, n_feat)
        self.register_buffer("temperature", torch.ones(()))

    def forward(self, img):
        x = (img.permute(0, 3, 1, 2).float() / 255 - MEAN.to(img.device)) / STD.to(img.device)
        hs = self.vit(pixel_values=x, output_hidden_states=True).hidden_states
        t = torch.cat([hs[8], hs[-1]], -1)                       # tokens from a middle and the last block
        o, _ = self.att(self.q[None].expand(len(t), -1, -1), t, t)  # attention pooling (learned queries)
        h = self.mlp(o.flatten(1))
        return self.cls(h), self.feat(h)


@torch.no_grad()
def teacher(base, w, idx, lay, mu, sd):
    """ECGFounder features of the clean ECG, masked to what the page shows (same as the photo)."""
    from scipy.signal import resample_poly
    x = resample_poly(np.asarray(w[np.sort(idx)][np.argsort(np.argsort(idx)), 0], np.float32).transpose(0, 2, 1), 2, 1, axis=-1)
    x = founder.normalize(x.astype(np.float32))
    for j, l in enumerate(lay):
        k = LS[l] if l < 2 else "II"
        if k == "II":
            v = x[j, 1].copy(); x[j] = 0; x[j, 1] = v
        else:
            x[j] = x[j] * founder.page_mask(k)
    f = founder.features(base, x, dev)[:, :founder.FEAT_DIM]
    return torch.tensor((f - mu) / sd, dtype=torch.float32, device=dev)


@torch.no_grad()
def predict(model, imgs, n, bs=128, logits=False):
    model.eval(); out = []
    for i in range(0, n, bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = model(torch.as_tensor(get_imgs(imgs, range(i, min(i + bs, n))), device=dev))
        out.append(z.float() if logits else torch.sigmoid(z.float() / model.temperature))
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=8); a = ap.parse_args()
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    print("photos", len(tr[1]), len(va[1]), len(te[1]), flush=True)
    wtr = np.load(SRC + "EchoNext_train_waveforms.npy", mmap_mode="r")
    ck = torch.load("/projectnb/ece601/anagh/restricted/derived/echonext_adapter.pt", map_location="cpu", weights_only=False)
    mu, sd = ck["mu"], ck["sd"]
    base, _ = founder.load(dev)
    model = Student(len(LABELS), founder.FEAT_DIM).to(dev)
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad); nall = sum(p.numel() for p in model.parameters())
    print(f"trainable {ntr/1e6:.1f}M of {nall/1e6:.1f}M", flush=True)
    vit_p = [p for p in model.vit.parameters() if p.requires_grad]; head_p = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith("vit.")]
    opt = torch.optim.AdamW([{"params": head_p, "lr": 5e-4}, {"params": vit_p, "lr": 3e-5}], weight_decay=1e-2)
    pos = tr[3].mean(0); pw = torch.tensor((1 - pos) / np.maximum(pos, 1e-3), device=dev).clamp(max=20)
    n = len(tr[1]); bs = 64; steps = a.epochs * (n // bs)
    # teacher features once, in file order (fast sequential reads)
    TF = torch.cat([teacher(base, wtr, tr[1][i:i + 512], tr[2][i:i + 512], mu, sd).cpu() for i in range(0, n, 512)])
    print("teacher features", TF.shape, flush=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-4, 3e-5], total_steps=steps, pct_start=0.1)
    best, best_sd, log = -1, None, []
    for ep in range(a.epochs):
        model.train(); chunks = np.random.permutation(n // bs); t0 = time.time()
        for k, c in enumerate(chunks):                  # contiguous blocks: fast reads from network storage
            r = np.arange(c * bs, (c + 1) * bs)
            img = torch.as_tensor(get_imgs(tr[0], r), device=dev)
            y = torch.as_tensor(tr[3][r], device=dev)
            tf = TF[r].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, f = model(img)
            loss = F.binary_cross_entropy_with_logits(z.float(), y, pos_weight=pw) + 0.5 * F.mse_loss(f.float(), tf)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if k % 100 == 0:
                print(f"ep {ep} step {k}/{n//bs} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        pv = predict(model, va[0], len(va[1])); au = aurocs(va[3], pv)
        log.append({"epoch": ep, "val_macro": float(np.nanmean(au)), "val_lvef": au[0]})
        print("epoch", ep, log[-1], flush=True)
        if np.nanmean(au) > best:
            best, best_sd = np.nanmean(au), {k_: v.detach().clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    z = torch.tensor(predict(model, va[0], len(va[1]), logits=True)); yy = torch.tensor(va[3])
    t = torch.ones(1, requires_grad=True); o = torch.optim.LBFGS([t], max_iter=100)
    def cl():
        o.zero_grad(); l = F.binary_cross_entropy_with_logits(z / t, yy); l.backward(); return l
    o.step(cl); model.temperature.fill_(float(t.detach().clamp(0.5, 5)))
    p = predict(model, te[0], len(te[1])); y = te[3]
    res = {"n_train": n, "n_val": len(va[1]), "n_test": len(te[1]), "trainable": ntr, "total": nall, "log": log,
           "test_auroc": aurocs(y, p), "ci95": {LABELS[j]: boot_ci(y[:, j], p[:, j]) for j in range(3)},
           "ece": [ece(y[:, j], p[:, j]) for j in range(3)],
           "by_layout": {["3x4+rhythm", "6x2", "strip"][l]: aurocs(y[te[2] == l][:, :3], p[te[2] == l][:, :3]) for l in range(3)}}
    json.dump(res, open(OUT + "/pathb_results.json", "w"), indent=1); np.save(OUT + "/test_pred.npy", p)
    np.save(OUT + "/test_idx.npy", te[1])
    torch.save({k_: v for k_, v in model.state_dict().items() if not k_.startswith("vit.") or "layer.1" in k_},
               "/projectnb/ece601/anagh/restricted/derived/pathb_student.pt")
    print("TEST", {k_: (round(float(np.nanmean(v)), 3) if isinstance(v, list) else v) for k_, v in res.items() if k_ in ("test_auroc",)},
          "LVEF", round(res["test_auroc"][0], 3), "wall", round(res["test_auroc"][1], 3), "SHD", round(res["test_auroc"][2], 3), res["by_layout"])


if __name__ == "__main__":
    main()
