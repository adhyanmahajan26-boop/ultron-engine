"""Costume and location continuity signatures (no extra models: colour + coarse layout statistics).

These are deliberately simple. They catch the gross jumps that ruined the first cut (a white kurta turning into a
sherwani, a kitchen turning into a bedroom, a take that drifts into another room) and they FLAG anything borderline
for the visual review. Fine detail (is the necklace still there?) is the reviewer's job; the sheet shows the masters.
"""
import numpy as np, cv2


def _hist(lab, mask=None):
    """Chroma histogram that ignores brightness: 12x12 bins over a,b + 4 lightness bins, L1-normalised."""
    if mask is not None:
        px = lab[mask > 0]
    else:
        px = lab.reshape(-1, 3)
    if len(px) < 50:
        return None
    a = np.clip((px[:, 1].astype(np.int32) - 88) // 7, 0, 11)
    b = np.clip((px[:, 2].astype(np.int32) - 88) // 7, 0, 11)
    h = np.bincount(a * 12 + b, minlength=144).astype(np.float32)
    l = np.bincount(np.clip(px[:, 0].astype(np.int32) // 64, 0, 3), minlength=4).astype(np.float32)
    h /= h.sum() + 1e-9; l /= l.sum() + 1e-9
    return np.concatenate([h, 0.25 * l])


def dist(a, b):
    """0 = same, 1 = nothing in common (1 - histogram intersection)."""
    if a is None or b is None:
        return None
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(1.0 - np.minimum(a, b).sum() / max(a.sum(), b.sum(), 1e-9))


def torso_sig(img, box):
    """Clothing signature: the area under a face box (shoulders to waist)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    X0, X1 = int(max(0, x0 - 0.7 * w)), int(min(W, x1 + 0.7 * w))
    Y0, Y1 = int(min(H, y1 + 0.35 * h)), int(min(H, y1 + 2.4 * h))
    if Y1 - Y0 < 16 or X1 - X0 < 16:
        return None
    lab = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2LAB)
    s = _hist(lab)
    return None if s is None else s.tolist()


def background_sig(img, face_boxes=()):
    """Location signature: chroma histogram + an 8x4 layout of mean colour, with people masked out."""
    H, W = img.shape[:2]
    mask = np.ones((H, W), np.uint8)
    for x0, y0, x1, y1 in face_boxes:
        w, h = x1 - x0, y1 - y0
        cv2.rectangle(mask, (int(x0 - 1.0 * w), int(y0 - 0.5 * h)), (int(x1 + 1.0 * w), H), 0, -1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hist = _hist(lab, mask)
    if hist is None:
        return None
    small = cv2.resize(lab, (8, 4), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1, 3)
    layout = (small[:, 1:] - 128.0).flatten() / 64.0
    return {"hist": hist.tolist(), "layout": layout.tolist(), "bg_share": float(mask.mean())}


def background_dist(a, b):
    if a is None or b is None:
        return None
    d = dist(a["hist"], b["hist"])
    la, lb = np.asarray(a["layout"]), np.asarray(b["layout"])
    return float(0.75 * d + 0.25 * min(1.0, float(np.abs(la - lb).mean()) * 2.0))


def frame_diffs(frames):
    """Mean absolute grey difference between consecutive frames (motion energy / glitch detector)."""
    prev, d = None, []
    for f in frames:
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (256, 144)).astype(np.float32)
        if prev is not None:
            d.append(float(np.abs(g - prev).mean()))
        prev = g
    return np.array(d, dtype=np.float32)
