"""Train the trace U-Net on rendered fake phone photos. Run on a GPU node."""
import sys, os, time, glob, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from openecg.unet import UNet
D = os.path.join(os.path.dirname(__file__), "data")
imgs = [np.load(f"{D}/img_{k}.npy", mmap_mode="r") for k in range(3)]
masks = [np.load(f"{D}/mask_{k}.npy", mmap_mode="r") for k in range(3)]
idx = [(k, i) for k in range(3) for i in range(len(imgs[k]))]
val = [(2, i) for i in range(len(imgs[2]) - 150, len(imgs[2]))]
train = [t for t in idx if t not in set(val)]
dev = "cuda"; net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
STEPS, BS, CROP = int(os.environ.get("STEPS", 2500)), 8, 512
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
scaler = torch.amp.GradScaler()
rng = np.random.default_rng(0)


def batch():
    xs, ys = [], []
    for _ in range(BS):
        k, i = train[rng.integers(len(train))]
        y0 = rng.integers(0, 832 - CROP + 1); x0 = rng.integers(0, 1184 - CROP + 1)
        xs.append(imgs[k][i, y0:y0 + CROP, x0:x0 + CROP]); ys.append(masks[k][i, y0:y0 + CROP, x0:x0 + CROP])
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div(255)
    return x.to(dev), torch.from_numpy(np.stack(ys)).float().unsqueeze(1).to(dev)


def loss_fn(lg, y):
    p = torch.sigmoid(lg)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(lg, y, pos_weight=torch.tensor(5., device=dev)) + dice


@torch.no_grad()
def evaluate():
    net.eval(); inter = union = 0
    for k, i in val[:60]:
        x = torch.from_numpy(np.array(imgs[k][i])).permute(2, 0, 1)[None].float().div(255).to(dev)
        pr = torch.sigmoid(net(x))[0, 0] > 0.5; gt = torch.from_numpy(np.array(masks[k][i])).to(dev) > 0
        inter += (pr & gt).sum().item(); union += (pr | gt).sum().item()
    net.train(); return inter / max(union, 1)


WDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")
t0 = time.time()
for s in range(1, STEPS + 1):
    x, y = batch()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(net(x).float(), y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if s % 250 == 0:
        print(f"step {s}/{STEPS} loss {loss.item():.3f} val IoU {evaluate():.3f} ({time.time()-t0:.0f}s)", flush=True)
        os.makedirs(WDIR, exist_ok=True); torch.save(net.state_dict(), os.path.join(WDIR, "trace_unet.pt"))   # checkpoint

print("saved; final val IoU", evaluate())
