"""Post-render face fix: put each character's locked identity back on a finished clip, keep the clip's own skin detail.

Used after the Refine Details pass, which gives real skin, folds and expressions but redraws faces (older, other jaw).
For every frame: detect faces (InsightFace buffalo_l, the same detector the checks use), match them to the shot's
characters, align each to the swapper's template, swap in the identity from the character's MASTER gallery, then
optionally lay the clip's own fine detail (high frequencies) back over the swapped face so the refined texture stays.

CPU / CoreML only; no GPU and no diffusion. Models live in cfg.FACEFIX (FaceFusion's public ONNX exports).

usage: python -m consistency.facefix <in.mp4> <out.mp4> <FILM_DIR> CHAR[,CHAR] [--model auto|hyperswap|inswapper] [--detail 0..1] [--detail-scale 40]
"""
import json, pathlib, subprocess, sys, time
import numpy as np, cv2, onnxruntime as ort
from . import cfg, faces

ARC128 = np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                   [0.38710391, 0.72160547], [0.61507734, 0.72034453]], np.float32)
ARC112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
MODELS = {"hyperswap": ("hyperswap_1a_256.onnx", 256, 0.5, 0.5), "inswapper": ("inswapper_128.onnx", 128, 0.0, 1.0)}
_S = {}


def _sess(name):
    if name not in _S:
        _S[name] = ort.InferenceSession(str(cfg.FACEFIX / name), providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    return _S[name]


def _emap():
    """inswapper wants the ArcFace embedding projected through its own matrix (last initializer of the graph)."""
    if "emap" not in _S:
        import onnx
        _S["emap"] = onnx.numpy_helper.to_array(onnx.load(str(cfg.FACEFIX / MODELS["inswapper"][0])).graph.initializer[-1])
    return _S["emap"]


def _src(v, model):
    """A unit ArcFace embedding as the swap model takes it: inswapper's projected through its own matrix."""
    v = np.asarray(v, np.float32).reshape(-1)
    if model == "inswapper":
        v = v @ _emap(); v = v / np.linalg.norm(v)
    return v.reshape(1, -1).astype(np.float32)


def source_vec(gallery, cid, model):
    return _src(gallery.mean[cid], model)


# ---------- which swap to put on: several are tried and the independent scorer keeps the best (18 Nov 2026)
# Measured on staged crops of V1_ARRIVAL (gallery score / glintr100): the child ISHAAN (99 px) got 0.45 / 0.54 from
# hyperswap with the gallery mean, 0.73 / 0.72 with his front master view, 0.87 / 0.84 from inswapper with the mean;
# NAINA and KABIR (91, 84 px) were best with inswapper too. No one recipe wins, so every candidate is tried.
INSWAP_MAX_PX = 110      # inswapper is a 128 px model: soft on a large face, so only for a face under this width in the FINAL picture or frame
# (unless no hyperswap candidate reaches the identity bar on the independent scorer: then it is tried at any size, identity first)
INSWAP_TONE = 0.7        # an inswapper face is moved this share of the way to the colour of the face it replaces (Lab means of the inner face)
INSWAP_SHARPEN = (0.5, 1.0)      # unsharp mask (amount, sigma at the swap's 128 px) on an inswapper face: inner face 80 -> 109 on the TURN_B frames (hyperswap 125), scores unchanged
_F = {}


def front_vec(bible, cid):
    """The unit embedding of the largest face in the character's front master view (seed.png when that has none),
    cached per (film, character, file sha). -> (512,) float32, or None when neither picture exists or shows a face."""
    import hashlib
    for p in (bible.view(cid, "front"), bible.seed(cid)):
        if not p.exists(): continue
        key = ("front", str(bible.P), cid, hashlib.sha256(p.read_bytes()).hexdigest())
        if key not in _F:
            d = detect_kps(cv2.imread(str(p))); _F[key] = max(d, key=lambda q: q["box"][2] - q["box"][0])["emb"].astype(np.float32) if d else None
        if _F[key] is not None: return _F[key]
    return None


def candidates(gallery, bible, cid, face_px, inswap=None):
    """The swaps worth trying for one face, the old one first (it wins a tie). face_px: the face's width in the FINAL
    picture or video frame; inswapper only under INSWAP_MAX_PX, or always with inswap=True. -> [{"name", "model", "src": 1x512 float32}]"""
    fv = front_vec(bible, cid) if bible is not None else None; small = inswap if inswap is not None else (face_px is not None and float(face_px) < INSWAP_MAX_PX)
    out = [{"name": "hyperswap/mean", "model": "hyperswap", "src": source_vec(gallery, cid, "hyperswap")}]
    if fv is not None: out.append({"name": "hyperswap/front", "model": "hyperswap", "src": _src(fv, "hyperswap")})
    if small:
        out.append({"name": "inswapper/mean", "model": "inswapper", "src": source_vec(gallery, cid, "inswapper")})
        if fv is not None: out.append({"name": "inswapper/front", "model": "inswapper", "src": _src(fv, "inswapper")})
    return out


def second(img, kps, cid, bible):
    """The independent identity score (glintr100 against the character's gallery pictures, its mean cached per
    character) of the face at kps, or None when glintr100 is not installed."""
    if bible is None or not (cfg.FACEFIX / "glintr100.onnx").exists(): return None
    ims = bible.gallery_images(cid); key = ("glint", str(bible.P), cid, tuple((str(p), p.stat().st_mtime_ns) for p in ims))
    if key not in _F: _F[key] = glint_gallery(ims)
    return float(_glint(img, kps) @ _F[key])


def _nearest(dets, face):
    """The detected face nearest the one that was swapped (eye midpoints), within one face width of it, or None."""
    e0 = (face["kps"][0] + face["kps"][1]) / 2; w = face["box"][2] - face["box"][0]
    d = [(float(np.linalg.norm((q["kps"][0] + q["kps"][1]) / 2 - e0)), i) for i, q in enumerate(dets)]
    d = [t for t in d if t[0] <= w]
    return dets[min(d)[1]] if d else None


def _bar(bible):
    """The identity bar a kept swap should reach (id_medium, 0.50): below it on every hyperswap candidate, inswapper is tried at any size."""
    return float((bible.T if bible is not None else cfg.T)["id_medium"])


ABOVE = "inswapper above 110 px: no sharper candidate reached 0.50"


def _try_all(img, face, cid, gallery, bible, cands, detail, detail_scale):
    """Every candidate swap of one face on a copy of img, the face found again and scored.
    -> [(candidate, picture, face found, gallery score, independent score or None)]; a result with no face is left out"""
    res = []
    for c in cands:
        pic = fix_frame(img.copy(), {cid: face}, {cid: c["src"]}, c["model"], detail, detail_scale); f2 = _nearest(detect_kps(pic), face)
        if f2 is None: continue
        res.append((c, pic, f2, float(gallery.sim(f2["emb"], cid)), second(pic, f2["kps"], cid, bible)))
    return res


def lock_face(img, face, cid, gallery, bible, face_px, detail=0.0, detail_scale=40.0):
    """The master face put on one face of a picture by every candidate swap; the one the independent scorer (glintr100)
    rates highest is kept (the gallery score when glintr100 is not installed: info["scorer"] says so).
    -> (picture, {"model", "source", "identity" (gallery score of the kept one), "second", "tried": {name: [gallery, second]}, ...});
    when no candidate leaves a face to find, the picture comes back unchanged with "model": None"""
    cands = candidates(gallery, bible, cid, face_px); res = _try_all(img, face, cid, gallery, bible, cands, detail, detail_scale); key = lambda r: r[4] if r[4] is not None else r[3]
    above = not any(c["model"] == "inswapper" for c in cands) and max([key(r) for r in res], default=-1.0) < _bar(bible)
    if above:      # a large face no sharp candidate can hold (A01 ISHAAN at 200 px: 0.47 at best): inswapper is tried too, identity first
        res += _try_all(img, face, cid, gallery, bible, [c for c in candidates(gallery, bible, cid, face_px, inswap=True) if c["model"] == "inswapper"], detail, detail_scale)
    scorer = "glintr100" if bible is not None and (cfg.FACEFIX / "glintr100.onnx").exists() else "gallery (no glintr100 installed: the swap's own kind of network)"
    info = {"model": None, "source": None, "identity": None, "second": None, "scorer": scorer, "face_px": round(float(face_px), 1) if face_px is not None else None,
            "tried": {c["name"]: [round(s1, 3), None if s2 is None else round(s2, 3)] for c, _, _, s1, s2 in res}}
    if not res: return img, info
    best = None
    for r in res:      # strictly better only: the earlier (older) recipe keeps a tie
        if best is None or key(r) > best[0]: best = (key(r), r)
    c, pic, _, s1, s2 = best[1]
    info.update(model=c["model"], source=c["name"].split("/")[1], identity=round(s1, 3), second=None if s2 is None else round(s2, 3))
    if c["model"] == "inswapper":
        info["refined"] = f"unsharp {INSWAP_SHARPEN[0]}, tone {INSWAP_TONE}"
        if above: info["note"] = ABOVE
    return pic, info


def _swap(frame, kps, src, model):
    fname, size, mean, std = MODELS[model]
    M = cv2.estimateAffinePartial2D(kps, ARC128 * size, method=cv2.LMEDS)[0]
    crop = cv2.warpAffine(frame, M, (size, size), borderMode=cv2.BORDER_REPLICATE)
    x = ((crop[:, :, ::-1].astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
    outs = _sess(fname).run(None, {"source": src, "target": x})
    y = np.clip(outs[0][0].transpose(1, 2, 0) * std + mean, 0, 1)[:, :, ::-1] * 255.0
    box = np.zeros((size, size), np.float32); p = int(size * 0.1); box[p:-p, p:-p] = 1
    box = cv2.GaussianBlur(box, (0, 0), size * 0.05)
    if len(outs) > 1:                                         # hyperswap predicts its own face mask
        m = np.clip(outs[1][0, 0], 0, 1); box = np.minimum(box, cv2.GaussianBlur(m, (0, 0), size * 0.02))
    if model == "inswapper": y = _refine(np.ascontiguousarray(y, np.float32), crop.astype(np.float32), box, size)
    return y, crop.astype(np.float32), box, M


def _refine(y, crop, mask, size):
    """An inswapper face made to sit in the picture (18 Nov 2026). Sharpened: the 128 px model is soft (inner face 80
    against 125 for hyperswap on the TURN_B frames; unsharp 0.5 brings it to 109 with the scores unchanged; a second
    swap by hyperswap on top made it softer still, 72). Then its colour moved INSWAP_TONE of the way to the face it
    replaces, per Lab channel, means over the inner face (the mask eroded, so hair and background do not count): the
    master's skin otherwise sat as a browner, greener patch in the drawn cheeks and neck. -> BGR float 0..255"""
    a, sig = INSWAP_SHARPEN
    if a: y = y + a * (y - cv2.GaussianBlur(y, (0, 0), sig * size / 128.0))
    inn = cv2.erode((mask > 0.5).astype(np.uint8), np.ones((int(size * 0.12) | 1,) * 2, np.uint8)) > 0
    if INSWAP_TONE and inn.sum() > 50:
        ly = cv2.cvtColor(np.clip(y, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB); lc = cv2.cvtColor(crop / 255.0, cv2.COLOR_BGR2LAB)
        ly = ly + INSWAP_TONE * (lc[inn].mean(0) - ly[inn].mean(0)); y = cv2.cvtColor(ly.astype(np.float32), cv2.COLOR_LAB2BGR) * 255.0
    return np.clip(y, 0, 255)


def _detail(swapped, orig, mask, amount, sigma):
    """Swapped face's low frequencies (identity) + the original clip's high frequencies (skin, folds, grain)."""
    hi = orig - cv2.GaussianBlur(orig, (0, 0), sigma)
    lo = cv2.GaussianBlur(swapped, (0, 0), sigma)
    return swapped + amount * (lo + hi - swapped) * mask[..., None]


def fix_frame(frame, got, srcs, model, detail, detail_scale=40.0):
    """Swap every matched face, then lay the clip's OWN fine detail back over it.

    The detail is carried in frame space, after the paste: inside the face mask the result keeps the swap's coarse
    structure (who it is) and takes everything finer than face_width / detail_scale from the original frame (skin, pores,
    fine folds, grain), times `detail`. Doing this in the swapper's 256 px crop, as before, resampled the detail twice and
    lost it: the setting had no measurable effect. A smaller detail_scale (25) brings back coarser folds too, and with
    them some of the unswapped face.
    model: one swap model for everyone, or {char: model} (each character's own, as model="auto" chose them)."""
    orig = frame.astype(np.float32); out = orig.copy(); H, W = frame.shape[:2]
    for cid, f in got.items():
        if f is None or cid not in srcs:
            continue
        y, crop, mask, M = _swap(frame, f["kps"], srcs[cid], model.get(cid, "hyperswap") if isinstance(model, dict) else model)
        Mi = cv2.invertAffineTransform(M)
        yb = cv2.warpAffine(y, Mi, (W, H), borderMode=cv2.BORDER_REPLICATE)
        mb = cv2.warpAffine(mask, Mi, (W, H))[..., None]
        out = out * (1 - mb) + yb * mb
        if detail > 0:
            x0, y0, x1, y1 = f["box"]; fw = max(8.0, x1 - x0); pad = 0.35 * fw
            a, b, c, d = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad))
            sig = max(1.0, fw / float(detail_scale)); o, pz = orig[b:d, a:c], out[b:d, a:c]
            hp_o = o - cv2.GaussianBlur(o, (0, 0), sig); hp_p = pz - cv2.GaussianBlur(pz, (0, 0), sig)
            out[b:d, a:c] = pz + float(detail) * mb[b:d, a:c] * (hp_o - hp_p)
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_kps(img):
    res = []
    for f in faces.engine().get(img):
        if f.det_score < 0.5 or f.bbox[2] - f.bbox[0] < 24:
            continue
        res.append({"box": [float(v) for v in f.bbox], "emb": f.normed_embedding, "kps": f.kps.astype(np.float32), "det": float(f.det_score)})
    return res


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def track_assign(dets, gallery, chars, prev):
    """Gallery match, but keep a face on the same character as last frame when the boxes overlap (refined faces can
    drift far enough from the master that the gallery alone flips them)."""
    got = {c: None for c in chars}; used = set()
    for c in chars:
        if prev.get(c) is None:
            continue
        best = max(((i, _iou(prev[c]["box"], d["box"])) for i, d in enumerate(dets) if i not in used), key=lambda t: t[1], default=(None, 0))
        if best[0] is not None and best[1] > 0.3:
            got[c] = dets[best[0]]; used.add(best[0])
    rest = [d for i, d in enumerate(dets) if i not in used]
    g2, _ = faces.assign(rest, gallery, [c for c in chars if got[c] is None])
    got.update({c: v for c, v in g2.items() if v is not None})
    return got


def fix_image(img, gallery, cid, model="hyperswap", detail=0.8, detail_scale=40.0):
    """The master face put back onto the one person in a single picture (a full-length master whose face the edit
    redrew). The largest face is taken to be that person. -> (picture, True when a face was found and swapped)"""
    dets = detect_kps(img)
    if not dets or cid not in gallery.mean:
        return img, False
    f = max(dets, key=lambda q: q["box"][2] - q["box"][0])
    return fix_frame(img.copy(), {cid: f}, {cid: source_vec(gallery, cid, model)}, model, detail, detail_scale), True


def glint_image(img, gmean):
    """The second, independent identity score (glintr100) of the largest face in a picture, or None."""
    if not (cfg.FACEFIX / "glintr100.onnx").exists():
        return None
    dets = detect_kps(img)
    return float(_glint(img, max(dets, key=lambda q: q["box"][2] - q["box"][0])["kps"]) @ gmean) if dets else None


def face_size(d):
    """How large a face is, in pixels, as an eye distance that does not shrink when the head turns: the distance
    between the eyes, or the eye line to the mouth line (about the same on a face seen from the front), whichever is
    larger. On a head turned 60 degrees the eyes are half as far apart in the picture and the plain eye distance
    called a real face "too small for this person" (turn shots, 18 Nov 2026: 2 to 57 of 121 frames got their face)."""
    k = d["kps"]; return max(float(np.linalg.norm(k[1] - k[0])), 0.95 * float(np.linalg.norm((k[3] + k[4]) / 2 - (k[0] + k[1]) / 2)))


def by_place(dets, expect, W, H, reach=0.15):
    """Faces told apart by WHERE each person should be (the layout's eye points, normalised), not by what they look
    like: a face the model invented looks like nobody, so a likeness match can hand it to the wrong character.
    expect: {char: (x, y) or (x, y, eye distance in px)}. -> {char: face or None}; each face goes to at most one
    character, best fit first."""
    pairs = []
    for i, d in enumerate(dets):
        ex_, ey_ = (d["kps"][0][0] + d["kps"][1][0]) / 2 / W, (d["kps"][0][1] + d["kps"][1][1]) / 2 / H; ipd = face_size(d)
        for c, e in expect.items():
            dist = float(np.hypot(ex_ - e[0], (ey_ - e[1]) * H / W)); size = 0.0
            if len(e) > 2 and e[2]:      # the layout also says how large the face should be: a doll's face or a face far too big is not this person
                ratio = ipd / float(e[2])
                if not 0.5 <= ratio <= 2.0: continue
                size = 0.1 * abs(float(np.log2(ratio)))
            if dist <= reach: pairs.append((dist + size, c, i))
    got = {c: None for c in expect}; used = set()
    for _, c, i in sorted(pairs):
        if got[c] is not None or i in used: continue
        got[c] = dets[i]; used.add(i)
    return got


def fix_clip(src, dst, gallery, chars, model="hyperswap", detail=0.0, log=print, detail_scale=40.0, place=None, bible=None):
    """place(frame index) -> {char: (x, y)} or None: where each character's eyes should be on that frame (from the
    layout). When given, faces are matched to characters by place first and by likeness only where the layout says
    nothing. model "auto": each character gets the candidate swap the independent scorer rates highest on a few
    frames of this clip where their face is frontal and large (see _choose); it needs the bible (front view, scorer)."""
    from .heavy import heavy
    with heavy("cpu", log):      # every core for half a minute: it queues behind renders, never beside them
        return _fix_clip(src, dst, gallery, chars, model, detail, log, detail_scale, place, bible)


def _yaw(f):
    """How far the head is turned: (nose x minus eye midpoint x) / eye distance; 0 is frontal."""
    k = f["kps"]; return float((k[2][0] - (k[0][0] + k[1][0]) / 2) / (float(np.linalg.norm(k[1] - k[0])) + 1e-6))


def _probes(v, n=3):
    """Probe frames spread over the take: the frames where a character was matched [(|yaw|, width, index)] split into n
    equal parts of time (first to last such frame), and from each part the best: frontal (|yaw| <= 0.25) and the largest
    of those, else the least turned. -> [frame indices]"""
    if not v: return []
    t0, t1 = min(q[2] for q in v), max(q[2] for q in v); span = (t1 - t0 + 1) / float(n); out = []
    for k in range(n):
        part = [q for q in v if t0 + k * span <= q[2] < t0 + (k + 1) * span]
        if part: out.append(min(part, key=lambda q: (q[0] > 0.25, -q[1] if q[0] <= 0.25 else q[0]))[2])
    return out


def _choose(src, gots, gallery, chars, bible, detail, detail_scale, probes=3):
    """model "auto": per character, the candidate swaps run on up to `probes` frames where the scan matched their face,
    one from each third of the time they are seen (_probes); each candidate's independent score averaged over them; the
    best kept. hyperswap/mean (the old swap) when it ties, when nobody can score, or when the character's face was never
    matched. The median face width over the probe frames decides whether inswapper may be tried; above 110 px it is
    tried as well when no hyperswap candidate reaches the bar (0.50). -> ({char: lock record}, {char: model}, {char: source vector})"""
    seen = {c: [] for c in chars}
    for i, got in enumerate(gots):
        for c, f in got.items():
            if f is not None and c in seen and c in gallery.mean: seen[c].append((abs(_yaw(f)), float(f["box"][2] - f["box"][0]), i))
    picks = {c: _probes(v, probes) for c, v in seen.items()}
    want = {i for v in picks.values() for i in v}; frames = {}; cap = cv2.VideoCapture(str(src)); i = 0
    while want - set(frames):
        ok, fr = cap.read()
        if not ok: break
        if i in want: frames[i] = fr
        i += 1
    cap.release(); lock, models, srcs = {}, {}, {}

    def run(c, cands, sc):
        for i in picks[c]:
            if i not in frames: continue
            for q, _, _, _, s2 in _try_all(frames[i], gots[i][c], c, gallery, bible, cands, detail, detail_scale):
                if s2 is not None: sc.setdefault(q["name"], []).append(s2)

    for c in chars:
        if c not in gallery.mean: continue
        if not picks.get(c):
            lock[c] = {"model": "hyperswap", "source": "mean", "probe": {}, "probe_frames": [], "why": "the face was never matched in the clip"}
            models[c], srcs[c] = "hyperswap", source_vec(gallery, c, "hyperswap"); continue
        fpx = float(np.median([gots[i][c]["box"][2] - gots[i][c]["box"][0] for i in picks[c]])); cands = candidates(gallery, bible, c, fpx); sc = {}
        run(c, cands, sc)
        above = sc and not any(q["model"] == "inswapper" for q in cands) and max(float(np.mean(v)) for v in sc.values()) < _bar(bible)
        if above:      # a large face no sharp candidate can hold: inswapper is tried too, identity first
            extra = [q for q in candidates(gallery, bible, c, fpx, inswap=True) if q["model"] == "inswapper"]; cands = cands + extra; run(c, extra, sc)
        probe = {k: round(float(np.mean(v)), 3) for k, v in sc.items() if v}; best = None
        for q in cands:      # candidate order, strictly better only: hyperswap/mean keeps a tie
            if q["name"] in probe and (best is None or probe[q["name"]] > probe[best["name"]]): best = q
        best = best or cands[0]
        lock[c] = {"model": best["model"], "source": best["name"].split("/")[1], "probe": probe, "probe_frames": picks[c], "face_px": round(fpx, 1)}
        if best["model"] == "inswapper":
            lock[c]["refined"] = f"unsharp {INSWAP_SHARPEN[0]}, tone {INSWAP_TONE}"
            if above: lock[c]["note"] = ABOVE
        if not probe: lock[c]["why"] = "no independent scorer (glintr100 or the bible missing): the old swap"
        models[c], srcs[c] = best["model"], best["src"]
    return lock, models, srcs


def _fix_clip(src, dst, gallery, chars, model="hyperswap", detail=0.0, log=print, detail_scale=40.0, place=None, bible=None):
    t = time.time(); cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    st = {"prev": {}, "hit": 0, "seen": 0}; per = {c: 0 for c in chars}; last = {}; how = {"place": 0, "followed": 0, "likeness": 0}; missed = {c: 0 for c in chars}

    def match(fr, n):
        """The faces of frame n matched to characters, and the counts kept. -> {char: face or None}"""
        prev = st["prev"]; dets = detect_kps(fr); ex = place(n) if place else None; st["seen"] += bool(dets)
        if ex:      # by place where the layout knows, by likeness (and by the last frame's box) for the rest
            exp = {c: e for c, e in ex.items() if c in chars}; got = by_place(dets, exp, W, H); how["place"] += sum(v is not None for v in got.values())
            taken = {id(v) for v in got.values() if v is not None}
            # Someone the layout knows, whose face is not where it says (they turned or walked further than the dummy):
            # follow the face on from the frame it was last fixed on, as long as it is still a face of that person's size.
            for c, e in exp.items():
                if got.get(c) is not None or c not in last or n - last[c][0] > 12: continue
                cand = [d for d in dets if id(d) not in taken and _iou(d["box"], last[c][1]["box"]) >= 0.3 and (len(e) < 3 or not e[2] or 0.5 <= face_size(d) / float(e[2]) <= 2.0)]
                if cand: got[c] = max(cand, key=lambda d: _iou(d["box"], last[c][1]["box"])); taken.add(id(got[c])); how["followed"] += 1
            rest = [c for c in chars if got.get(c) is None and c not in ex]
            if rest:
                g2 = track_assign([d for d in dets if id(d) not in taken], gallery, rest, prev); got.update(g2); how["likeness"] += sum(v is not None for v in g2.values())
            for c in chars: got.setdefault(c, None)
        else:
            got = track_assign(dets, gallery, chars, prev); how["likeness"] += sum(v is not None for v in got.values())
        st["prev"] = {c: v for c, v in got.items() if v is not None} or prev
        used_ = {id(v) for v in got.values() if v is not None}; free_ = [d for d in dets if id(d) not in used_]
        for c, v in got.items():
            if v is not None: last[c] = (n, v); per[c] = per.get(c, 0) + 1
            elif free_:      # a face nobody claimed, of a size that fits this person, while this person got none: a frame left unfixed
                e = (ex or {}).get(c); missed[c] = missed.get(c, 0) + bool([d for d in free_ if e is None or len(e) < 3 or not e[2] or 0.5 <= face_size(d) / float(e[2]) <= 2.0])
        st["hit"] += sum(v is not None for v in got.values()); return got

    gots = lock = None
    if model == "auto":      # one scan matches every frame (exactly as the pass below would), the swap is chosen per character, and the pass reuses the matches
        gots = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            gots.append(match(fr, len(gots)))
        cap.release(); lock, models, srcs = _choose(src, gots, gallery, chars, bible, detail, detail_scale); cap = cv2.VideoCapture(str(src))
    else:
        models = model; srcs = {c: source_vec(gallery, c, model) for c in chars if c in gallery.mean}
    tmp = pathlib.Path(dst).with_suffix(".v.mp4")
    ff = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok or (gots is not None and n >= len(gots)):
            break
        got = gots[n] if gots is not None else match(fr, n); n += 1
        ff.stdin.write(fix_frame(fr, got, srcs, models, detail, detail_scale).tobytes())
    cap.release(); ff.stdin.close(); ff.wait()
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(tmp), "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", str(dst)], check=True)      # no -shortest: the take's sound is a few frames shorter than its picture and would trim it
    tmp.unlink()
    rep = {"frames": n, "faces_fixed": st["hit"], "by_char": per, "left_unfixed": missed, "frames_with_a_face": st["seen"], "matched_by": how, "seconds": round(time.time() - t, 1), "model": model, "detail": detail, "detail_scale": detail_scale}
    if lock is not None: rep["lock"] = lock
    log(f"facefix {pathlib.Path(dst).name}: {rep}"); return rep


# ---------- independent identity check (glintr100: a different network from the buffalo_l one the swapper is built on)
def _glint(img, kps):
    M = cv2.estimateAffinePartial2D(kps, ARC112, method=cv2.LMEDS)[0]
    c = cv2.warpAffine(img, M, (112, 112))
    x = ((c[:, :, ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    e = _sess("glintr100.onnx").run(None, {_sess("glintr100.onnx").get_inputs()[0].name: x})[0][0]
    return e / np.linalg.norm(e)


def glint_gallery(images):
    es = []
    for p in images:
        im = cv2.imread(str(p)); d = detect_kps(im)
        if d:
            es.append(_glint(im, max(d, key=lambda q: q["box"][2] - q["box"][0])["kps"]))
    m = np.mean(es, 0); return m / np.linalg.norm(m)


def glint_score(clip, gallery, chars, gmeans, step=4):
    cap = cv2.VideoCapture(str(clip)); sims = {c: [] for c in chars}; prev = {}; i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            got = track_assign(detect_kps(fr), gallery, chars, prev); prev = {c: v for c, v in got.items() if v is not None} or prev
            for c, f in got.items():
                if f is not None:
                    sims[c].append(float(_glint(fr, f["kps"]) @ gmeans[c]))
        i += 1
    cap.release()
    return {c: {"p20": round(float(np.percentile(v, 20)), 3), "mean": round(float(np.mean(v)), 3)} if v else None for c, v in sims.items()}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 4:
        print(__doc__); sys.exit(2)
    from .bible import Bible
    b = Bible(pathlib.Path(a[2]))
    model = a[a.index("--model") + 1] if "--model" in a else "hyperswap"
    detail = float(a[a.index("--detail") + 1]) if "--detail" in a else 0.0
    scale = float(a[a.index("--detail-scale") + 1]) if "--detail-scale" in a else 40.0
    print(json.dumps(fix_clip(a[0], a[1], b.gallery(), a[3].split(","), model, detail, detail_scale=scale, bible=b)))
