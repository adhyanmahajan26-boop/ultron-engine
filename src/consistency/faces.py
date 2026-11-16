"""ArcFace identity against a locked master gallery (InsightFace buffalo_l, CPU).

The old pipeline compared each clip with its own start still, so a wrong still passed as long as the clip did not
drift from it. Here every face is compared with the character's MASTER gallery: several verified views of the same
person, so the template survives a change of angle, light and expression.
"""
import os, json, pathlib
import numpy as np, cv2
from . import cfg

os.environ.setdefault("OMP_NUM_THREADS", "4")
_FA = None


def engine():
    global _FA
    if _FA is None:
        from insightface.app import FaceAnalysis
        _FA = FaceAnalysis(name="buffalo_l", root=cfg.INSIGHT_ROOT, allowed_modules=["detection", "recognition"],
                           providers=["CPUExecutionProvider"])
        _FA.prepare(ctx_id=-1, det_size=(640, 640))
    return _FA


def read(p):
    im = cv2.imread(str(p))
    if im is None:
        raise FileNotFoundError(p)
    return im


def detect(img, min_px=24):
    """-> list of dicts {box, w, emb, det} sorted by size (largest first). img is BGR."""
    out = []
    for f in engine().get(img):
        x0, y0, x1, y1 = [float(v) for v in f.bbox]
        w = x1 - x0
        if w < min_px:
            continue
        yaw = 0.0
        if getattr(f, "kps", None) is not None:      # eyes, nose, mouth corners: how far the nose sits from the eye midline
            le, re_, nose = f.kps[0], f.kps[1], f.kps[2]; ed = float(np.linalg.norm(re_ - le)) + 1e-6
            yaw = float((nose[0] - (le[0] + re_[0]) / 2) / ed)
        out.append({"box": [x0, y0, x1, y1], "w": w * 1024.0 / img.shape[1], "emb": f.normed_embedding, "det": float(f.det_score), "yaw": yaw})
    return sorted(out, key=lambda q: -q["w"])


class Gallery:
    """Master templates for every character in a bible. gallery[char] = (n_views, 512) unit vectors."""

    def __init__(self, views):
        self.views = {k: np.asarray(v, dtype=np.float32) for k, v in views.items() if len(v)}
        self.mean = {k: (v.mean(0) / (np.linalg.norm(v.mean(0)) + 1e-9)) for k, v in self.views.items()}

    @classmethod
    def from_images(cls, char_images):
        """char_images: {char_id: [image paths]} -> gallery (largest face of every image)."""
        views = {}
        for cid, paths in char_images.items():
            embs = []
            for p in paths:
                f = detect(read(p))
                if f:
                    embs.append(f[0]["emb"])
            views[cid] = embs
        return cls(views)

    def save(self, path):
        np.savez_compressed(path, **{k: v for k, v in self.views.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls({k: z[k] for k in z.files})

    def sim(self, emb, cid):
        """Identity score = blend of the mean template and the best single view (robust to pose)."""
        if cid not in self.views:
            return None
        v = self.views[cid] @ emb
        return float(0.5 * float(self.mean[cid] @ emb) + 0.5 * float(np.sort(v)[-min(2, len(v)):].mean()))

    def scores(self, emb):
        return {cid: self.sim(emb, cid) for cid in self.views}

    def best(self, emb):
        s = self.scores(emb)
        cid = max(s, key=s.get)
        return cid, s[cid], s

    def cross(self):
        """Impostor table: how similar the cast are to each other (used to set per-character margins)."""
        ids = sorted(self.views)
        return {a: {b: float(np.max(self.views[a] @ self.views[b].T)) for b in ids if b != a} for a in ids}


def assign(faces, gallery, expected):
    """Match detected faces to the expected characters (greedy by score). -> {char: face or None}, extras"""
    pairs = sorted(((gallery.sim(f["emb"], c) or -1, i, c) for i, f in enumerate(faces) for c in expected), reverse=True)
    got, used = {}, set()
    for s, i, c in pairs:
        if c in got or i in used:
            continue
        got[c] = dict(faces[i], sim=s, others=gallery.scores(faces[i]["emb"]))
        used.add(i)
    for c in expected:
        got.setdefault(c, None)
    extras = [f for i, f in enumerate(faces) if i not in used]
    return got, extras
