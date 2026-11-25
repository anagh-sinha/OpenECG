"""Train the photo parser: frozen DINOv2 + small trainable heads.

Plain English
-------------
DINOv2 (Meta, Apache-2.0) is a vision model trained on 142 million images without labels; it already
"understands" shapes, lines and layouts. We freeze it and train only small heads that answer:
  1. Which way up is the photo?  (0/90/180/270 deg)               -> orientation head
  2. What kind of page is it?     (12-lead 3x4 page, 6x2 page, rhythm strip) -> layout head
  3. Where is the ECG trace?      (a map over the image)          -> trace head
  4. Which lead is where?         (I, II, ... V6, long rhythm strip) -> lead-map head
Training data: synthetic messy photos from train/render_v2.py (exact answers known for every pixel).
Ablation for the poster: the same heads on a plain CNN (ImageNet ResNet-18) instead of DINOv2.
Usage: python train/dino_parser.py TRAIN.npz VAL.npz [--backbone dinov2|resnet18] [--epochs 8]
"""
import os, sys, json, argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from openecg.parser import Parser, N_LEADCLS

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)


def targets(d, idx):
    """Downsample answer maps to the 112x112 head output: lead class by nearest pixel, trace by 'any ink'."""
    lm = torch.as_tensor(d["lmap"][idx], device=dev).long()
    tr = torch.as_tensor(d["mask"][idx], device=dev).float()[:, None]
    lm = lm[:, 2::4, 2::4]
    tr = F.max_pool2d(tr, 4)[:, 0]
    return lm, tr, torch.as_tensor(d["ori"][idx], device=dev), torch.as_tensor(d["layout"][idx], device=dev)


def evaluate(model, d, bs=32):
    model.eval(); n = len(d["ori"]); acc_o = acc_l = 0; inter = union = 0; lead_ok = lead_n = 0
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = np.arange(i, min(i + bs, n))
            out = model(torch.as_tensor(d["img"][idx], device=dev))
            lm, tr, ori, lay = targets(d, idx)
            acc_o += (out["ori"].argmax(1) == ori).sum().item(); acc_l += (out["layout"].argmax(1) == lay).sum().item()
            pt = out["trace"].sigmoid() > 0.5; t = tr > 0.5
            inter += (pt & t).sum().item(); union += (pt | t).sum().item()
            pl = out["lead"].argmax(1); k = lm > 0
            lead_ok += ((pl == lm) & k).sum().item(); lead_n += k.sum().item()
    return {"orientation_acc": acc_o / n, "layout_acc": acc_l / n, "trace_iou": inter / max(union, 1),
            "lead_pixel_acc": lead_ok / max(lead_n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("val")
    ap.add_argument("--backbone", default="dinov2"); ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    tr = dict(np.load(a.train)); va = dict(np.load(a.val))
    model = Parser(a.backbone).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"{a.backbone}: trainable {n_tr/1e6:.2f}M of {n_all/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], 1e-3, weight_decay=1e-2)
    n = len(tr["ori"]); bs = min(32, n); steps = a.epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    wlead = torch.ones(N_LEADCLS, device=dev); wlead[0] = 0.2                 # background is common
    log = []
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(n); t0 = time.time()
        for k in range(n // bs):
            idx = np.sort(perm[k * bs:(k + 1) * bs])
            out = model(torch.as_tensor(tr["img"][idx], device=dev))
            lm, tmap, ori, lay = targets(tr, idx)
            loss = (F.cross_entropy(out["ori"], ori) + F.cross_entropy(out["layout"], lay)
                    + F.cross_entropy(out["lead"], lm, weight=wlead)
                    + F.binary_cross_entropy_with_logits(out["trace"], tmap, pos_weight=torch.tensor(5.0, device=dev)))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m = evaluate(model, va); m["epoch"] = ep; log.append(m)
        print(f"epoch {ep} loss {loss.item():.3f} {time.time()-t0:.0f}s val {m}", flush=True)
    os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
    heads = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    torch.save({"backbone": a.backbone, "heads": heads}, os.path.join(ROOT, "weights", f"parser_{a.backbone}.pt"))
    os.makedirs(os.path.join(ROOT, "reports", "parser"), exist_ok=True)
    json.dump({"backbone": a.backbone, "trainable": n_tr, "total": n_all, "log": log},
              open(os.path.join(ROOT, "reports", "parser", f"parser_{a.backbone}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
