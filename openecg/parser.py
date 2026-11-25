"""Photo parser model: frozen image backbone (DINOv2 by default) + small trainable heads.

Input: RGB uint8 images B x 448 x 448 x 3. Output dict:
  ori    B x 4      orientation logits (photo rotated k*90 deg anticlockwise)
  layout B x 3      3x4+rhythm | 6x2 | strip
  trace  B x 112 x 112   trace logit map
  lead   B x 14 x 112 x 112  lead-class logits (0 = none, 1..12 = I..V6, 13 = rhythm strip)
DINOv2 patch tokens (32 x 32 grid, from two depths: layer 8 and the last layer) feed a small
convolutional decoder; the class token + mean patch token feed the orientation and layout heads.
"""
import os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_LEADCLS = 14
LAYOUTS = ["3x4+rhythm", "6x2", "strip"]
LEAD_NAMES = ["none", "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "rhythm II"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
os.environ.setdefault("HF_HOME", "/projectnb/ece601/anagh/.cache/hf")
os.environ.setdefault("TORCH_HOME", "/projectnb/ece601/anagh/.cache/torch")


class Parser(nn.Module):
    def __init__(self, backbone="dinov2"):
        super().__init__()
        self.kind = backbone
        if backbone == "dinov2":
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained("facebook/dinov2-small"); c = 384 * 2
        else:
            import torchvision
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3); c = 256
        for p in self.backbone.parameters():
            p.requires_grad_(False)                          # frozen backbone
        self.dec = nn.Sequential(nn.Conv2d(c, 192, 3, padding=1), nn.GELU(), nn.Conv2d(192, 128, 3, padding=1), nn.GELU())
        self.up = nn.Sequential(nn.ConvTranspose2d(128, 96, 2, 2), nn.GELU(), nn.ConvTranspose2d(96, 64, 2, 2), nn.GELU())
        self.trace = nn.Conv2d(64, 1, 1); self.lead = nn.Conv2d(64, N_LEADCLS, 1)
        g = c * 2 if backbone == "dinov2" else c
        self.glob = nn.Sequential(nn.LayerNorm(g), nn.Linear(g, 256), nn.GELU(), nn.Dropout(0.1))
        self.ori = nn.Linear(256, 4); self.layout = nn.Linear(256, 3)

    def tokens(self, x):
        if self.kind == "dinov2":
            with torch.no_grad():
                hs = self.backbone(pixel_values=x, output_hidden_states=True).hidden_states
            t = torch.cat([hs[8], hs[-1]], -1)              # B x (1 + 1024) x 768
            cls, pt = t[:, 0], t[:, 1:]
            s = int(pt.shape[1] ** 0.5)
            grid = pt.transpose(1, 2).reshape(len(x), -1, s, s)
            return grid, torch.cat([cls, pt.mean(1)], -1)
        with torch.no_grad():
            grid = self.backbone(x)                          # B x 256 x 28 x 28
        grid = F.interpolate(grid, size=32, mode="bilinear", align_corners=False)
        return grid, grid.mean((2, 3))

    def forward(self, img_uint8):
        x = img_uint8.permute(0, 3, 1, 2).float() / 255
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        grid, g = self.tokens(x)
        h = self.up(self.dec(grid.float()))                 # 32 -> 128
        h = F.interpolate(h, size=112, mode="bilinear", align_corners=False)
        z = self.glob(g.float())
        return {"ori": self.ori(z), "layout": self.layout(z), "trace": self.trace(h)[:, 0], "lead": self.lead(h)}


_cache = {}


def load(backbone="dinov2", device=None):
    """Load frozen backbone + trained heads (weights/parser_<backbone>.pt)."""
    if backbone in _cache:
        return _cache[backbone]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = Parser(backbone)
    ck = torch.load(os.path.join(os.path.dirname(__file__), "..", "weights", f"parser_{backbone}.pt"), map_location="cpu")
    m.load_state_dict(ck["heads"], strict=False)
    _cache[backbone] = (m.to(dev).eval(), dev)
    return _cache[backbone]


def letterbox(img, S=448):
    """Pad an RGB image to a square and resize to S x S. Returns square image and the scale/offsets used."""
    import cv2
    H, W = img.shape[:2]; s = max(H, W); top, left = (s - H) // 2, (s - W) // 2
    med = tuple(int(v) for v in np.median(img.reshape(-1, 3), 0))
    sq = cv2.copyMakeBorder(img, top, s - H - top, left, s - W - left, cv2.BORDER_CONSTANT, value=med)
    return cv2.resize(sq, (S, S), interpolation=cv2.INTER_AREA), (s / S, top, left)


@torch.no_grad()
def parse(img_rgb, backbone="dinov2"):
    """Run the parser on one full-resolution RGB photo. Maps are returned at full photo resolution."""
    import cv2
    m, dev = load(backbone)
    sq, (scale, top, left) = letterbox(img_rgb)
    out = m(torch.as_tensor(sq[None], device=dev))
    H, W = img_rgb.shape[:2]; s = int(round(448 * scale))
    def full(a, interp):
        a = cv2.resize(a, (s, s), interpolation=interp)
        return a[top:top + H, left:left + W]
    trace = full(out["trace"][0].sigmoid().cpu().numpy().astype(np.float32), cv2.INTER_LINEAR)
    leadp = out["lead"][0].softmax(0).cpu().numpy()
    lead = full(leadp.argmax(0).astype(np.uint8), cv2.INTER_NEAREST)
    return {"orientation": int(out["ori"][0].argmax()), "orientation_p": out["ori"][0].softmax(0).cpu().numpy(),
            "layout": LAYOUTS[int(out["layout"][0].argmax())], "layout_p": out["layout"][0].softmax(0).cpu().numpy(),
            "trace": trace, "lead": lead}
