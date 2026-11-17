"""Hold: a take that starts on a staged still keeps that still's camera and that still's room.

The video model is told the camera is locked and pushes in anyway (first staged take, Flat 1104, 18 Nov 2026: 6 percent
in five seconds), and as the picture creeps it re-imagines what is at its edges: a framed picture grew on a wall, a
glass appeared on the floor. Sizes stayed right, the room did not stay the room. Two things are done to the rendered
take, before it is judged:

1. The camera is taken back out. Every frame is matched to the start still (features on the background; people are
   outliers and drop out) and warped back onto it, so the room stands still. The thin border this uncovers is filled
   from the still.
2. The room is put back where the take changed it. Away from the people, wherever the frame differs clearly from the
   still (an object that was not there, a door frame that became a wall), the still's own pixels are used. People,
   and the strip round them where their shadows fall, are never touched.

It is small on purpose: where the take agrees with the still, the take's own pixels stay, so it still looks like
video. A take that needs more than a sixth of its picture put back has wandered too far and fails instead.

    python -m consistency.hold <take.mp4> <still.png> <out.mp4>

In the engine it runs by itself on shots whose start still is staged and whose people are held ("staging": "held",
the default); `"camera": "free"` on the shot switches it off. The raw render is kept in clips/_raw/.
"""
import json, pathlib, subprocess, sys, time
import numpy as np, cv2
from . import cfg, compose

MAX_REPAIR = 0.16      # share of the picture (people left out) that may be put back from the still, as the median over the take
MAX_SCALE = (0.80, 1.30)      # a camera that went further than this cannot be taken back without showing it


def _feat(gray, sift):
    k, d = sift.detectAndCompute(gray, None); return (np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32)), d


def camera_path(frames, ref, step=3):
    """Where the start still sits inside each frame: a 2x3 (scale, turn, shift) per frame, measured every `step` frames
    and smoothed. -> (list of 2x3 still->frame, {"scale_end", "scale_far", "shift_far", "measured", "lost"})"""
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.015); prep = lambda im: cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    pa, da = _feat(prep(ref), sift); n = len(frames); H, W = ref.shape[:2]; got = {}; bf = cv2.BFMatcher(cv2.NORM_L2)
    for i in sorted(set(list(range(0, n, step)) + [n - 1])):
        pb, db = _feat(prep(frames[i]), sift)
        if da is None or db is None or len(pa) < 12 or len(pb) < 12: continue
        g = [x for x, y in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(g) < 14: continue
        M, inl = cv2.estimateAffinePartial2D(np.float32([pa[x.queryIdx] for x in g]), np.float32([pb[x.trainIdx] for x in g]), method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000)
        if M is None or inl is None or int(inl.sum()) < 12: continue
        got[i] = M
    if len(got) < 3: return None, {"measured": len(got), "lost": n}
    ks = sorted(got); par = np.array([[np.hypot(got[k][0, 0], got[k][1, 0]), np.arctan2(got[k][1, 0], got[k][0, 0]), got[k][0, 2], got[k][1, 2]] for k in ks]); x = np.array(ks, float) / max(1, n - 1)
    # One match is good to a pixel or two and now and then five off (measured: neighbouring frames 4.8 px apart on a
    # camera that creeps a quarter of a pixel a frame). Warping each frame by its own match would make the room
    # tremble. A camera that drifts does so smoothly: each of its four numbers is fitted as a smooth curve over the
    # whole take, with the odd matches left out.
    deg = 3 if len(ks) >= 10 else (2 if len(ks) >= 6 else 1); fit = np.zeros((n, 4)); xs_all = np.arange(n, dtype=float) / max(1, n - 1)
    for c_ in range(4):
        y = par[:, c_]; keep = np.ones(len(y), bool)
        for _ in range(3):
            co = np.polyfit(x[keep], y[keep], deg); r = np.abs(y - np.polyval(co, x)); mad = np.median(r[keep]) + 1e-9; k2 = r <= max(3.5 * 1.4826 * mad, 1e-6)
            if k2.sum() < deg + 2 or (k2 == keep).all(): break
            keep = k2
        fit[:, c_] = np.polyval(co, xs_all)
    out = [np.float32([[s_ * np.cos(a_), -s_ * np.sin(a_), tx], [s_ * np.sin(a_), s_ * np.cos(a_), ty]]) for s_, a_, tx, ty in fit]
    c = np.array([W / 2, H / 2, 1.0]); sh = [float(np.hypot(*(m @ c - c[:2])) / W) for m in out]; sc = [float(np.hypot(m[0, 0], m[1, 0])) for m in out]
    return out, {"scale_end": round(sc[-1], 4), "scale_far": round(max(sc, key=lambda v: abs(np.log(v))), 4), "shift_far": round(max(sh), 4), "measured": len(ks), "lost": 0}


def moved(frames, ref=None):
    """How far the camera went in a clip, against its own first frame (or `ref`). -> the summary of camera_path, or
    {"measured": 0} when nothing could be matched."""
    _, info = camera_path(frames, frames[0] if ref is None else ref, step=max(4, len(frames) // 16)); return info


def _people(frame, fast=True):
    """Where people are in a frame (soft, 0..1), a little wider than their outline so that hair, hands and the shadow at
    their feet stay the take's own."""
    m = compose.matte(frame, fast=fast)
    if m is None: return None
    solid = (m > 0.4).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(solid)
    keep = np.zeros_like(solid)
    for k in range(1, n):
        if st[k][4] >= 0.002 * solid.size: keep[lab == k] = 1
    return keep


def hold_frames(frames, ref, log=print):
    """-> (held frames, report). ref: the start still at the frames' size."""
    H, W = frames[0].shape[:2]; Ms, info = camera_path(frames, ref)
    if Ms is None:
        return None, {"ok": False, "problem": "the take could not be matched to its start still (too dark or too different): the camera cannot be held", **info}
    if not MAX_SCALE[0] <= info["scale_far"] <= MAX_SCALE[1]:
        return None, {"ok": False, "problem": f"the camera went too far to take back (x{info['scale_far']} against the start still)", **info}
    n = len(frames); ones = np.full((H, W), 255, np.uint8); refb = cv2.GaussianBlur(ref, (0, 0), 3).astype(np.float32); refl = cv2.cvtColor(refb.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    inv = [cv2.invertAffineTransform(m) for m in Ms]; st = [cv2.warpAffine(frames[i], inv[i], (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for i in range(n)]
    keys = sorted(set(list(range(0, n, 2)) + [n - 1])); pk = {}      # people are looked for on every second frame; a frame between two takes both
    for k in keys:
        q = _people(st[k]); pk[k] = q if q is not None else np.zeros((H, W), np.uint8)
    # ---- first pass: where each frame differs from the still, away from the people
    P, CH, G, V, shares = [], np.zeros((n, H, W), np.uint8), [], [], []
    for i in range(n):
        valid = cv2.erode(cv2.warpAffine(ones, inv[i], (W, H), flags=cv2.INTER_NEAREST, borderValue=0), np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
        p = pk[i] if i in pk else cv2.bitwise_or(pk[max(k for k in keys if k < i)], pk[min(k for k in keys if k > i)])
        guard = cv2.dilate(p, np.ones((41, 41), np.uint8))      # people and the strip their shadows fall in: the take's own, always
        bg = (guard == 0) & (valid > 0.5); g = np.ones(3, np.float32)
        if bg.sum() > 2000: g = np.array([float(np.clip(np.median((st[i][..., c][bg].astype(np.float32) + 6.0) / (ref[..., c][bg].astype(np.float32) + 6.0)), 0.5, 2.0)) for c in range(3)], np.float32)      # the still in this frame's exposure
        blur = cv2.GaussianBlur(st[i], (0, 0), 3); d = np.abs(blur.astype(np.float32) - np.clip(refb * g, 0, 255)).max(2)
        ch = ((d > 26) & (guard == 0)).astype(np.uint8); ch = cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); ch = cv2.dilate(ch, np.ones((15, 15), np.uint8)); ch[guard > 0] = 0
        shares.append(float(ch.sum()) / max(1.0, float((guard == 0).sum())))
        # inside the strip round the people a shadow is DARKER than the still and stays; what is clearly BRIGHTER there
        # is not a shadow (a wall the take lit up where the still has a dark door frame) and goes back to the still
        lum = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float32); lit = ((lum - refl * float(g.mean()) > 30) & (guard > 0) & (cv2.dilate(p, np.ones((13, 13), np.uint8)) == 0)).astype(np.uint8)
        CH[i] = cv2.bitwise_or(ch, cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))); P.append(p); G.append(g); V.append(valid)
    # ---- what is put back must not flicker: a place that differs on one frame and not on the next (the difference sits
    # at the threshold) would blink between the take and the still. Each place is put back for as long as it differs
    # anywhere within a third of a second, and comes and goes over a few frames.
    w = 4; mx = np.stack([CH[max(0, i - w):i + w + 1].max(0) for i in range(n)]).astype(np.float32)
    ker = np.array([1, 2, 3, 4, 3, 2, 1], np.float32); ker /= ker.sum(); pad = np.concatenate([mx[:1]] * 3 + [mx] + [mx[-1:]] * 3); sm = sum(ker[j] * pad[j:j + n] for j in range(7))
    out = []
    for i in range(n):
        a = np.clip(np.maximum(cv2.GaussianBlur(sm[i], (0, 0), 4), 1.0 - cv2.GaussianBlur(V[i], (0, 0), 3)), 0, 1); a[cv2.dilate(P[i], np.ones((9, 9), np.uint8)) > 0] = 0; a = cv2.GaussianBlur(a, (0, 0), 1.5)[..., None]
        out.append(np.clip(st[i].astype(np.float32) * (1 - a) + np.clip(ref.astype(np.float32) * G[i], 0, 255) * a, 0, 255).astype(np.uint8))
    med = float(np.median(shares)); worst = float(np.max(shares))
    rep = {"ok": med <= MAX_REPAIR, **info, "put_back_median": round(med, 4), "put_back_most": round(worst, 4), "frames": len(out)}
    if not rep["ok"]: rep["problem"] = f"the room changed in {med * 100:.0f}% of the picture away from the people (more than {MAX_REPAIR * 100:.0f}% is not put back): the take wandered from its start still"
    return out, rep


def hold_clip(src, still, dst, log=print):
    """The take `src`, held on its start still, written to `dst` (sound copied). -> report"""
    from .heavy import heavy
    t = time.time(); cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS; frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    if len(frames) < 9: return {"ok": False, "problem": "the take has no frames"}
    H, W = frames[0].shape[:2]; ref = cv2.resize(cv2.imread(str(still)), (W, H), interpolation=cv2.INTER_AREA)
    with heavy("cpu", log):
        out, rep = hold_frames(frames, ref, log)
    if out is None or not rep.get("ok"):
        log(f"[hold] {pathlib.Path(src).name}: NOT held: {rep.get('problem')}"); return rep
    tmp = pathlib.Path(dst).with_suffix(".v.mp4")
    ff = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    for fr in out: ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait()
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(tmp), "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", str(dst)], check=True); tmp.unlink()
    rep["seconds"] = round(time.time() - t, 1)
    log(f"[hold] {pathlib.Path(dst).name}: camera taken back (it had gone x{rep['scale_far']}, {rep['shift_far'] * 100:.1f}% of the width), {rep['put_back_median'] * 100:.1f}% of the room put back from the still (most {rep['put_back_most'] * 100:.1f}%), {rep['seconds']}s")
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3:
        print(__doc__); sys.exit(2)
    r = hold_clip(a[0], a[1], a[2]); print("JSON:" + json.dumps(r)); sys.exit(0 if r.get("ok") else 1)
