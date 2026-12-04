"""Hand landmarks for a list of images (runs inside the small mediapipe venv, not the main one).
usage: hands_worker.py out.json img1 [img2 ...]
Each image is scanned whole and as three overlapping square crops (the palm detector misses large hands in a wide
frame), then duplicates are merged. Output per image: [{box:[x0,y0,x1,y1] px, score, side, pts:[[x,y]*21] px}].
"""
import sys, json, os
import numpy as np, cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = os.environ.get("HAND_MODEL") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "models/hand_landmarker.task")
HL = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=MODEL), num_hands=8,
    min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25, min_tracking_confidence=0.25))


def run(im, ox=0, oy=0):
    h, w = im.shape[:2]
    r = HL.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    out = []
    for lm, hd in zip(r.hand_landmarks, r.handedness):
        pts = [[p.x * w + ox, p.y * h + oy] for p in lm]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        out.append({"box": [min(xs), min(ys), max(xs), max(ys)], "score": float(hd[0].score), "side": hd[0].category_name, "pts": pts})
    return out


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def inside(a, b):  # share of a's area that lies in b
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); aa = (a[2] - a[0]) * (a[3] - a[1])
    return i / aa if aa > 0 else 0


def hands(path):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    found = run(im)
    if w > h:
        for x0 in sorted({0, (w - h) // 2, w - h}):
            found += run(im[:, x0:x0 + h], ox=x0)
    found.sort(key=lambda q: -q["score"]); keep = []
    for f in found:
        if all(iou(f["box"], k["box"]) < 0.3 and inside(f["box"], k["box"]) < 0.6 and inside(k["box"], f["box"]) < 0.6 for k in keep):
            keep.append(f)
    return keep


if __name__ == "__main__":
    json.dump({p: hands(p) for p in sys.argv[2:]}, open(sys.argv[1], "w"))
