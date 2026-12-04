"""Face lock for every shot whose people face the camera, not only turn shots (19 Nov 2026).

The video model keeps a face for a second or two and then redraws it: on V1_ARRIVAL A02 the mother scored 0.53 against
her master on the first frame of the take and 0.05 to 0.37 from frame 8 on (the staged still had her at 0.77); the boy
grew larger and became another child late in A02_s1141. A face 60 to 80 px wide is too small for the main identity
check (it reads from 90 px), so the take failed as "face visible in only 0/20 sampled frames" and nothing was measured.

So the master face is put on every frame where it shows, as the turn shots do (takes.face_first), and then:
  mouth    the speaker's mouth opening is measured on every frame (106-point landmarks: the gap between the inner lips
           over the face size) on the raw take and on the locked one. When the locked mouth moves less than
           MOUTH_KEEP of the raw (the swap closed the lips), the raw mouth is laid back into the locked face
           (keep_mouth: Poisson blend of the lips and a margin round them, so the colour follows the new face).
  repair   every frame with a face is scored by the independent scorer (glintr100). A frame under the repair bar while
           the face is turned to the camera is swapped again on the raw frame by every candidate (inswapper at any
           size too) and by each candidate twice over; the best is kept, eased in and out over the frames round it.
           What still stays under the bar gets the face of the nearest good frame, moved onto this frame's landmarks
           (with the raw mouth when the person speaks).
Both are recorded per frame in the facefix record beside the raw take.

usage: python -m consistency.facelock <FILM_DIR> <SCENE> <TAKE.mp4> [--suffix .locked] [--from-raw] [--strip]
       runs the lock and the checks on a COPY of the take (clips/<take><suffix>.mp4), never on the take itself.
"""
import json, os, pathlib, shutil, sys
import numpy as np, cv2
from . import cfg

MOUTH_KEEP = 0.70        # the locked mouth must move at least this share of the raw mouth (std of the opening over the take)
REPAIR_BAR = 0.45        # a face frame (turned to the camera) under this on the independent scorer is repaired
REPAIR_EASE = 2          # frames on each side of a repaired run that blend from the lock's swap into the repair's
RECHOOSE = True          # step 2 of repair (another swap for the whole take); off only to test the frame-by-frame path alone
CARRY_REACH = 8          # the nearest good frame a face is carried from is at most this many frames away
INNER = [(66, 54), (62, 60), (70, 57)]      # 2d106det: inner upper lip / inner lower lip, left to right
LIPS = list(range(52, 72))                   # 2d106det: the mouth (outer and inner lip contours, corners 52 and 61)
_M = {}


def _lm():
    if "lm" not in _M:
        from insightface.model_zoo import get_model
        m = get_model(os.path.join(cfg.INSIGHT_ROOT, "models/buffalo_l/2d106det.onnx"), providers=["CPUExecutionProvider"]); m.prepare(ctx_id=-1); _M["lm"] = m
    return _M["lm"]


def landmarks(img, det):
    """The 106 landmarks of a face found by facefix.detect_kps (its box). -> (106, 2) float32"""
    class _F(dict):
        __getattr__ = dict.get
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _lm().get(img, _F(bbox=np.asarray(det["box"], np.float32))).astype(np.float32)


def opening(pts, det):
    """How open the mouth is: the mean gap between the inner lips (three places) over the face size (facefix.face_size)."""
    from . import facefix as ff
    return float(np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in INNER]) / max(1.0, ff.face_size(det)))


def keep_mouth(raw, out, pts, det):
    """The raw take's mouth laid back into the locked face: the lips and a margin of 0.12 face size round them,
    Poisson-blended (the raw gradients, the locked face's colour at the edge). -> picture"""
    from . import facefix as ff
    fs = ff.face_size(det); hull = cv2.convexHull(pts[LIPS].astype(np.int32)); H, W = out.shape[:2]
    m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, hull, 255)
    k = max(3, int(0.24 * fs) | 1); m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.nonzero(m)
    if len(xs) < 20 or xs.min() < 2 or ys.min() < 2 or xs.max() > W - 3 or ys.max() > H - 3: return out
    c = (int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2))
    try:
        return cv2.seamlessClone(raw, out, m, c, cv2.NORMAL_CLONE)
    except cv2.error:
        return out


# ---------------------------------------------------------------- the repair after the lock (called by facefix._fix_clip)
def _yaw_ok(f, W):
    """A face the scorers can read: turned 0.38 or less (cfg yaw_max) and 40 px wide or more (at 1024 wide)."""
    from . import facefix as ff
    return abs(ff._yaw(f)) <= cfg.T["yaw_max"] and (f["box"][2] - f["box"][0]) * 1024.0 / W >= SMALL_PX


SMALL_PX = 40            # under this width (at 1024 wide) a face is not scored at all: it stays "checked by eye"


def _scores(outs, gots, c, bible, frames=None):
    """The independent score (glintr100) of c's face on every locked frame where c was matched. -> {n: (score, face on
    the locked frame or None)}; a face the lock left undetectable scores 0"""
    from . import facefix as ff
    out = {}
    for n in (frames if frames is not None else range(len(outs))):
        f = gots[n].get(c)
        if f is None: continue
        f2 = ff._nearest(ff.detect_kps(outs[n]), f)
        out[n] = (float(ff.second(outs[n], f2["kps"], c, bible)) if f2 is not None else 0.0, f2)
    return out


def _stats(sc, meas):
    v = [sc[n][0] for n in meas if n in sc]
    if not v: return None
    return {"n": len(v), "min": round(float(np.min(v)), 3), "p20": round(float(np.percentile(v, 20)), 3), "mean": round(float(np.mean(v)), 3)}


def _mouth(raws, outs, gots, c, sc, meas):
    """The mouth opening on the raw and the locked frames (where the face is readable on both). -> (raw series, locked
    series, frame indices)"""
    r, l, at = [], [], []
    for n in meas:
        f, f2 = gots[n].get(c), sc.get(n, (None, None))[1]
        if f is None or f2 is None: continue
        r.append(opening(landmarks(raws[n], f), f)); l.append(opening(landmarks(outs[n], f2), f2)); at.append(n)
    return np.array(r), np.array(l), at


def mouth_ratio(r, l):
    """How far the locked mouth opens and closes against the raw one: the span of the opening (90th less 10th
    percentile over the take) locked / raw is "ratio". The standard deviation reads the same take kinder (B04_s1162
    with inswapper on the whole take: std 0.76, span 0.52, frame-to-frame change 0.67; by eye the lips opened about half
    as wide), because landmark jitter on a closed mouth counts as movement; so the span decides. "follow": correlation.
    -> dict"""
    if len(r) < 6: return {"n": int(len(r)), "ratio": None, "why": "too few readable frames"}
    span = lambda x: float(np.percentile(x, 90) - np.percentile(x, 10)); sr, sl = span(r), span(l)
    if sr < 0.01: return {"n": int(len(r)), "ratio": None, "raw_span": round(sr, 4), "why": "the mouth does not move in the raw take"}
    cc = float(np.corrcoef(r, l)[0, 1]) if np.std(l) > 1e-6 else 0.0
    return {"n": int(len(r)), "ratio": round(sl / sr, 3), "raw_span": round(sr, 4), "locked_span": round(sl, 4), "std_ratio": round(float(np.std(l) / max(1e-6, np.std(r))), 3), "follow": round(cc, 3)}


def _carry(outs, src_n, dst_f, src_f):
    """The locked face of frame src_n moved onto another frame's landmarks (similarity from five points). -> (picture, mask)"""
    H, W = outs[src_n].shape[:2]
    M = cv2.estimateAffinePartial2D(src_f["kps"], dst_f["kps"], method=cv2.LMEDS)[0]
    if M is None: return None, None
    pic = cv2.warpAffine(outs[src_n], M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    x0, y0, x1, y1 = dst_f["box"]; m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (int((x0 + x1) / 2), int((y0 + y1) / 2 + 0.05 * (y1 - y0))), (int(0.42 * (x1 - x0)), int(0.5 * (y1 - y0))), 0, 0, 360, 1.0, -1)
    return pic, cv2.GaussianBlur(m, (0, 0), max(1.0, 0.06 * (x1 - x0)))


def repair(raws, outs, gots, chars, gallery, bible, srcs, models, detail, detail_scale, talkers, bar=REPAIR_BAR, log=print):
    """After the lock (outs: the locked frames, changed in place). Per character:
    1. every frame where the face shows is scored by the independent scorer; frames turned to the camera and 40 px wide or
       more ("readable") under `bar` are the bad ones;
    2. with 4 or more bad frames (or 5% of the readable ones) the other candidate swaps are tried on three of them; one
       that holds the bar there and beats the lock's swap by 0.10 is put on the whole take as a trial, and kept when it
       leaves fewer bad frames without a lower 20th percentile (one look over the take, not two faces taking turns);
    3. a speaker whose locked mouth moves less than MOUTH_KEEP of the raw one gets the raw mouth back on every frame;
    4. each frame still bad is swapped again on its raw frame by every candidate (inswapper at any size) and by the
       lock's swap twice over, the best kept when it reaches the bar or gains 0.05 (a candidate eased in over
       REPAIR_EASE frames each side); still under: the face of the nearest good frame (within CARRY_REACH) moved onto it.
    -> record {char: {...}}, or {"skipped": why}"""
    from . import facefix as ff
    if bible is None or not (cfg.FACEFIX / "glintr100.onnx").exists(): return {"skipped": "no independent scorer (glintr100 or the bible missing)"}
    W = raws[0].shape[1]; models = dict(models) if isinstance(models, dict) else {c: models for c in chars}; srcs = dict(srcs); rec = {}
    for c in chars:
        if c not in srcs: continue
        face = [n for n in range(len(outs)) if gots[n].get(c) is not None]
        if not face: rec[c] = {"frames": 0}; continue
        meas = [n for n in face if _yaw_ok(gots[n][c], W)]; fpx = float(np.median([gots[n][c]["box"][2] - gots[n][c]["box"][0] for n in face]))
        cands = ff.candidates(gallery, bible, c, fpx, inswap=True)
        cur = next((q["name"] for q in cands if q["model"] == models.get(c) and np.allclose(q["src"], srcs[c])), f"{models.get(c)}/?")
        sc = _scores(outs, gots, c, bible); r = {"bar": bar, "face_frames": len(face), "readable": len(meas), "swap": cur, "before": _stats(sc, meas)}
        bad = [n for n in meas if sc[n][0] < bar]; r["bad_before"] = len(bad)
        # 2. another swap for the whole take
        if RECHOOSE and len(bad) >= max(4, int(0.05 * len(meas))):
            probe = [bad[0], bad[len(bad) // 2], bad[-1]]; tri = {}
            for n in dict.fromkeys(probe):
                for q in cands:
                    pic, m = ff.swap_one(raws[n], gots[n][c], q["src"], q["model"], detail, detail_scale); pic = ff.lay(outs[n], pic, m)
                    f2 = ff._nearest(ff.detect_kps(pic), gots[n][c]); tri.setdefault(q["name"], []).append(float(ff.second(pic, f2["kps"], c, bible)) if f2 is not None else 0.0)
            tri = {k: round(float(np.mean(v)), 3) for k, v in tri.items()}; r["bad_probe"] = tri
            alt = max(cands, key=lambda q: tri.get(q["name"], -1)); now = float(np.mean([sc[n][0] for n in dict.fromkeys(probe)]))
            if alt["name"] != cur and tri[alt["name"]] >= bar and tri[alt["name"]] > now + 0.10:
                trial = list(outs)
                for n in face:
                    pic, m = ff.swap_one(raws[n], gots[n][c], alt["src"], alt["model"], detail, detail_scale); trial[n] = ff.lay(outs[n], pic, m)
                st = _scores(trial, gots, c, bible); bad2 = [n for n in meas if st[n][0] < bar]; a, b = _stats(sc, meas), _stats(st, meas)
                keep = len(bad2) < len(bad) and b["p20"] >= a["p20"] - 0.005
                r["rechosen"] = {"tried": alt["name"], "bad_after": len(bad2), "after": b, "kept": keep}
                if keep:
                    outs[:] = trial; sc = st; bad = bad2; srcs[c], models[c] = alt["src"], alt["model"]; cur = alt["name"]; r["swap"] = cur
                    log(f"[lock] {c}: {alt['name']} put on the whole take ({len(bad2)} frames under {bar} instead of {r['bad_before']})")
        # 3. the speaker's mouth
        mr, ml, at = _mouth(raws, outs, gots, c, sc, meas); mo = mouth_ratio(mr, ml); kept = False
        if c in talkers and mo.get("ratio") is not None and mo["ratio"] < MOUTH_KEEP:
            for n in face: outs[n] = keep_mouth(raws[n], outs[n], landmarks(raws[n], gots[n][c]), gots[n][c])
            sc2 = _scores(outs, gots, c, bible); mr2, ml2, _ = _mouth(raws, outs, gots, c, sc2, meas)
            mo = {"swap_only": mo, "raw_mouth_kept": mouth_ratio(mr2, ml2), "identity_swap_only": _stats(sc, meas), "identity_raw_mouth": _stats(sc2, meas)}
            sc = sc2; bad = [n for n in meas if sc[n][0] < bar]; kept = True
            log(f"[lock] {c}: the swap closed the mouth (moves {mo['swap_only']['ratio']} of the raw); raw mouth laid back: {mo['raw_mouth_kept'].get('ratio')}")
        r["mouth"] = dict(mo, speaker=c in talkers, kept_raw_mouth=kept)
        # 4. frame by frame
        done = []; changed = set()
        def recipe(n, q, base):      # one candidate on raw frame n, laid over base, with the raw mouth where it is kept
            pic, m = ff.swap_one(raws[n], gots[n][c], q["src"], q["model"], detail, detail_scale); pic = ff.lay(base, pic, m)
            return keep_mouth(raws[n], pic, landmarks(raws[n], gots[n][c]), gots[n][c]) if (kept or c in talkers) else pic      # a speaker always keeps the raw mouth on a repaired frame: inswapper closes it (B04_s1162 frame 53: opening 0.013 against 0.073 raw)
        for n in bad:
            s0 = sc[n][0]; best = (s0, None, None)
            for q in cands:
                pic = recipe(n, q, outs[n]); f2 = ff._nearest(ff.detect_kps(pic), gots[n][c]); s = float(ff.second(pic, f2["kps"], c, bible)) if f2 is not None else 0.0
                if s > best[0]: best = (s, pic, q["name"])
            if sc[n][1] is not None:      # the lock's swap once more, on top of itself
                q = next((q for q in cands if q["name"] == cur), None)
                if q is not None:
                    pic, m = ff.swap_one(outs[n], sc[n][1], q["src"], q["model"], detail, detail_scale)
                    if kept or c in talkers: pic = keep_mouth(raws[n], pic, landmarks(raws[n], gots[n][c]), gots[n][c])
                    f2 = ff._nearest(ff.detect_kps(pic), gots[n][c]); s = float(ff.second(pic, f2["kps"], c, bible)) if f2 is not None else 0.0
                    if s > best[0]: best = (s, pic, cur + " twice")
            if not (best[1] is not None and (best[0] >= bar or best[0] >= s0 + 0.05)):      # nothing new held it: the nearest good frame's face
                good = [m_ for m_ in face if m_ not in bad and abs(m_ - n) <= CARRY_REACH and sc.get(m_, (0, None))[0] >= bar + 0.05 and sc[m_][1] is not None]
                if good:
                    g_ = min(good, key=lambda m_: abs(m_ - n)); pic, m = _carry(outs, g_, gots[n][c], sc[g_][1])
                    if pic is not None:
                        pic = ff.lay(outs[n], pic, m)
                        if c in talkers: pic = keep_mouth(raws[n], pic, landmarks(raws[n], gots[n][c]), gots[n][c])
                        f2 = ff._nearest(ff.detect_kps(pic), gots[n][c]); s = float(ff.second(pic, f2["kps"], c, bible)) if f2 is not None else 0.0
                        if s > best[0]: best = (s, pic, f"face of frame {g_}")
            if best[1] is not None and (best[0] >= bar or best[0] >= s0 + 0.05):
                outs[n] = best[1]; changed.add(n); done.append([n, round(s0, 3), round(best[0], 3), best[2]])
        for n, _, _, how in done:      # a candidate swap eased in and out over the frames round a repaired one
            q = next((q for q in cands if q["name"] == how), None)
            if q is None: continue
            for k in range(1, REPAIR_EASE + 1):
                for m_ in (n - k, n + k):
                    if m_ in changed or m_ not in face or not 0 <= m_ < len(outs): continue
                    w = (REPAIR_EASE + 1 - k) / float(REPAIR_EASE + 1); pic = recipe(m_, q, outs[m_])
                    outs[m_] = np.clip(outs[m_].astype(np.float32) * (1 - w) + pic.astype(np.float32) * w, 0, 255).astype(np.uint8); changed.add(m_)
        if done:
            sc = _scores(outs, gots, c, bible)
        r["repaired"] = done; r["eased"] = len(changed) - len(done); r["after"] = _stats(sc, meas); r["bad_after"] = len([n for n in meas if sc[n][0] < bar])
        r["per_frame"] = {str(n): round(sc[n][0], 3) for n in face}
        if done: log(f"[lock] {c}: {len(done)} frames repaired ({r['bad_after']} still under {bar})")
        rec[c] = r
    return rec


# ---------------------------------------------------------------- run the lock and the checks on a copy of an existing take
def strip(raw, locked, dst, n=6):
    """Six frames spread over the take, the raw take above and the locked one below (each 512 x 288). -> path"""
    from . import shotqc
    a, b = shotqc.read_frames(raw), shotqc.read_frames(locked); k = min(len(a), len(b)); idx = [int(x) for x in np.linspace(4, k - 5, n)]
    def row(fr, tag):
        out = []
        for i in idx:
            t = cv2.resize(fr[i], (512, 288), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{tag} {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2); out.append(t)
        return np.hstack(out)
    cv2.imwrite(str(dst), np.vstack([row(a, "raw"), row(b, "locked")]), [cv2.IMWRITE_JPEG_QUALITY, 90]); return dst


def run_copy(film, scene_id, take, suffix=".locked", log=print):
    """The face lock and the take checks on a COPY of a take (clips/<take><suffix>.mp4), never on the take itself. The
    copy starts from the take before any face swap: clips/_raw/<take>.mp4 when an earlier lock left one there, else the
    take as it stands in clips/ (held, when the shot is held). Earlier copies with the same suffix are replaced.
    -> report {"take", "copy", "lock" (the facefix record), "qc" (checks with the lock's own), "strip"}"""
    from .scene import Scene
    from .bible import sha
    from . import takes as tk
    from .shotqc import qc_take
    scene = Scene(film, scene_id); take = pathlib.Path(take).name; stem = pathlib.Path(take).stem; shot = scene.shot(stem.split("_")[0])
    ts = tk.lock_spec(scene, shot)
    if ts is None: raise ValueError(f"{shot['id']}: no face lock on this shot (\"facelock\": false, or nobody faces the camera in its still)")
    clips = scene.D / "clips"; rawd = clips / "_raw"; src = rawd / take if (rawd / take).exists() and (rawd / f"{stem}.facefix.json").exists() else clips / take
    cp = clips / f"{stem}{suffix}.mp4"
    for old in (cp, rawd / cp.name, rawd / f"{cp.stem}.facefix.json", rawd / f"{cp.stem}.hold.json"): old.unlink(missing_ok=True)
    shutil.copyfile(src, cp)
    hp = rawd / f"{stem}.hold.json"
    if hp.exists():      # the hold's record goes with the copy (its view: a held take framed tighter is matched in that view)
        h = json.loads(hp.read_text()); h["held_sha"] = sha(cp); (rawd / f"{cp.stem}.hold.json").write_text(json.dumps(h, indent=1))
    qshot = tk.turn_shot(scene, shot, ts)
    done = tk.face_first(scene, qshot, cp, ts, log)
    r = qc_take(scene, qshot, cp)
    if done: r = tk.judge_face_first(scene, qshot, cp, r, done)
    st = strip(rawd / cp.name, cp, clips / f"{cp.stem}.strip.jpg")
    rep = {"take": take, "from": str(src.relative_to(scene.D)), "copy": cp.name, "spec": ts, "lock": done, "qc": {k: r.get(k) for k in ("ok", "fails", "flags", "ids", "face_first", "scale", "score")}, "strip": st.name}
    (clips / f"{cp.stem}.report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str)); return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3: print(__doc__); sys.exit(2)
    sfx = a[a.index("--suffix") + 1] if "--suffix" in a else ".locked"
    from .heavy import heavy
    with heavy("cpu", print): rep = run_copy(a[0], a[1], a[2], sfx)      # the swap, the repair, the checks and the second scorer: one heavy CPU job
    print("JSON:" + json.dumps({k: rep[k] for k in ("take", "from", "copy", "strip")} | {"ok": rep["qc"]["ok"], "fails": rep["qc"]["fails"], "flags": rep["qc"]["flags"], "ids": rep["qc"]["ids"]}, ensure_ascii=False, default=str))
