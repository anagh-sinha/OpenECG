"""Stage 1: clean a phone photo (fix EXIF rotation, find the paper, flatten it)."""
import cv2, numpy as np
from PIL import Image, ImageOps


def load_image(path_or_bytes) -> np.ndarray:
    import io
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes)
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((2400, 2400))
    return np.array(im)


def flatten(img: np.ndarray) -> np.ndarray:
    """Perspective-correct the largest quadrilateral (the paper); fall back to input."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 50, 150), None, iterations=2)
    cs, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return img
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.3 * img.shape[0] * img.shape[1]:
        return img
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) != 4:
        return img
    p = approx.reshape(4, 2).astype("float32")
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    tl, br, tr, bl = p[s.argmin()], p[s.argmax()], p[d.argmin()], p[d.argmax()]
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], "float32"),
                                    np.array([[0, 0], [w, 0], [w, h], [0, h]], "float32"))
    return cv2.warpPerspective(img, M, (w, h))
