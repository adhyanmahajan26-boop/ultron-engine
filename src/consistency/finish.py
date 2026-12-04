"""Finish: the realism pass on a take that has ALREADY been approved, and the checks that keep it honest.

Order of work (decided with Addy, 17 Nov 2026):
  1. render the shot the normal way and approve it on the usual checks (identity against the master, hands, motion ...).
     Nothing below runs on a take that failed.
  2. finish the approved take with one or both steps:
       refine    Lightricks "Refine Details" second pass: real skin, folds, sharper detail.
                   mode "redraw" (the runner's two-stage path): strong, re-acts the faces, so it MUST be followed by
                                  facefix. Not allowed on a chained shot (it would break the join).
                   mode "single" (one full-size pass, first frame pinned): keeps the faces, adds little.
                 The prompt is about the rendering only ("look"), as the add-on's card requires: a subject named in the
                 prompt gets painted in again. "story" is kept only to reproduce the 17 Nov test.
       facefix   each character's MASTER identity swapped back onto the faces (CPU, about 35 s), with part of the
                 clip's own fine detail laid back over the face (`detail` 0..1).
  3. score the finished clip SEPARATELY from the approval:
       identity   the same master check as the take, and it may not fall more than `finish_id_drop` below the take
       second     an independent face network (glintr100), so the swapper is not graded by the network it was built on
       drift      finished against unfinished, frame by frame: same place, same size, same face shape, no face lost,
                  and the same mouth movement for whoever SPEAKS in the shot (for silent characters a changed mouth is
                  a note for the eye, not a failure). Skin texture hardly moves these numbers; a re-drawn face or broken lip-sync does.
       detail     fine detail inside the face before and after (reported; softer than the take is flagged)
     A finished clip that fails is kept on disk but never used: the approved take stays the shot.
The finished clip, when it passes, IS the shot from then on: the review, the edit and any shot chained to it read it
(scene.accepted). Finish a shot before rendering shots that are chained to it.

In a scene file (shot, or scene-wide):  "finish": ["refine", "facefix"],
  optional "finish_opts": {"mode": "redraw", "prompt": "look", "pin": false, "strength": 1.0, "model": "hyperswap", "detail": 0.5}

usage: python -m consistency.finish <film> <SCENE> [SHOT ...] [--steps refine,facefix] [--mode redraw|single] [--prompt look|story]
                                    [--pin] [--strength 1.0] [--model hyperswap|inswapper] [--detail 0.5] [--detail-scale 40] [--redo]
                                    [--keep "the phone torch glows bright white"]   added to the refine prompt: what must not be lost
                                    [--variant NAME]      A/B test: writes <take>_fin_<NAME>.mp4 and prints the report,
                                                          the shot's record is NOT changed
       python -m consistency.finish check <unfinished.mp4> <finished.mp4> <film> CHAR[,CHAR]
The refine step is a GPU render (it takes the heavy lock). Models: refine LoRA in ~/jstest/work/ltx/extra25, face
models in ~/jstest/work/facefix/models (FaceFusion's ONNX exports; inswapper and the InsightFace nets are published for
research / non-commercial use: check the licences before selling anything made with them).
"""
import json, pathlib, subprocess, sys, time
import numpy as np, cv2
from . import cfg
from .bible import sha
from .heavy import heavy

REFINE_LORA = cfg.LTX / "extra25" / "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"
LOOK = "sharp photographic detail, crisp natural texture, fine surface detail, clean edges, natural film grain, high resolution footage"
DEFAULTS = {"mode": "redraw", "prompt": "look", "pin": False, "strength": 1.0, "model": "hyperswap", "detail": 0.5, "detail_scale": 40.0, "keep": ""}


def steps_for(scene, shot):
    s = shot.get("finish", scene.spec.get("finish", []))
    return [s] if isinstance(s, str) else list(s or [])


def opts_for(scene, shot, over=None):
    return dict(DEFAULTS, **scene.spec.get("finish_opts", {}), **shot.get("finish_opts", {}), **(over or {}))


def _frames(p):
    cap = cv2.VideoCapture(str(p)); out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    cap.release(); return out


def speakers(shot, chars):
    """Characters whose lips must stay in sync: the shot's speaker when it has a spoken line (a speaker id may carry a
    suffix, e.g. MEERA_POSSESSED); every character when a line has no speaker named; nobody when nothing is said."""
    if not shot.get("line"):
        return set()
    sp = shot.get("speaker") or ""; sp = [sp] if isinstance(sp, str) else list(sp)
    hit = {c for c in chars for x in sp if x and (x == c or x.startswith(c + "_") or c.startswith(x))}
    return hit or set(chars)


def _chained(scene, shot):
    """True when this shot starts on another shot's frame, or another shot starts on this one's."""
    def src(sh):
        st = scene.spec.get("stills", {}).get(sh.get("still", ""), {}); r = (st.get("refs") or [""])[0]
        return r.split(":")[1] if st.get("use_ref_as_is") and r.startswith("frame:") else None
    return bool(src(shot)) or any(src(s) == shot["id"] for s in scene.shots)


# ---------------------------------------------------------------- the two steps
def refine(scene, shot, take, out, o, log=print):
    if not REFINE_LORA.exists():
        raise ValueError(f"Refine Details is not installed ({REFINE_LORA})")
    prompt = LOOK if o["prompt"] == "look" else LOOK + ". " + shot["prompt"]
    if o.get("keep"): prompt += ". " + str(o["keep"]).strip().rstrip(".") + "."      # what the look prompt must not lose, in a few words: "the phone torch glows bright white"
    seed = int(pathlib.Path(take).stem.split("_")[1][1:]) if pathlib.Path(take).stem.split("_")[1][1:].isdigit() else 7
    cmd = ["uv", "run", "ltx-2-mlx", "ic-lora", "--model", str(cfg.LTX_PACK), "--prompt", prompt, "--height", str(cfg.H), "--width", str(cfg.W),
           "--frames", str(shot["frames"]), "--frame-rate", str(cfg.FPS), "--seed", str(seed), "-o", str(out),
           "--lora", str(REFINE_LORA), str(o["strength"]), "--video-conditioning", str(take), "1.0"]
    if o["mode"] == "single": cmd += ["--single-stage"]
    if o["pin"] or o["mode"] == "single":      # the take's own first frame pinned: the pass starts from the approved face
        f0 = pathlib.Path(out).with_suffix(".f0.png"); cv2.imwrite(str(f0), cv2.resize(_frames(take)[0], (cfg.W, cfg.H), interpolation=cv2.INTER_LANCZOS4))
        cmd += ["--image", str(f0), "0", "1.0"]
    t = time.time()
    with heavy("ltx", log):
        subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(scene.D / "logs" / f"ltx_{pathlib.Path(out).stem}.log", "w"), stderr=subprocess.STDOUT)
    if not pathlib.Path(out).exists():
        raise ValueError(f"refine pass wrote no video, see logs/ltx_{pathlib.Path(out).stem}.log")
    tmp = pathlib.Path(out).with_suffix(".a.mp4")      # the pass makes no sound: the take's own sound goes back on
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(out), "-i", str(take), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", str(tmp)], check=True); tmp.replace(out)      # no -shortest: it would trim the last frames
    log(f"[finish] {shot['id']}: refine ({o['mode']}, {o['prompt']} prompt) in {time.time() - t:.0f}s")
    return out


def facefix(scene, shot, clip, out, o, log=print):
    from . import facefix as ff
    for m in (ff.MODELS if o["model"] == "auto" else [o["model"]]):      # "auto" tries every swap model (facefix._choose)
        if not (cfg.FACEFIX / ff.MODELS[m][0]).exists():
            raise ValueError(f"face model {ff.MODELS[m][0]} is not in {cfg.FACEFIX}")
    chars = [c for c, v in scene.shot_chars(shot).items() if v.get("face", True)]
    ff.fix_clip(clip, out, scene.bible.gallery(), chars, o["model"], float(o["detail"]), log, detail_scale=float(o.get("detail_scale", 40.0)), bible=scene.bible)
    return out


# ---------------------------------------------------------------- the scoring
def drift(raw, fin, gallery, chars, step=3):
    """Finished clip against the unfinished one, frame by frame. -> per character: position, size, shape, mouth, lost."""
    from . import facefix as ff
    n = min(len(raw), len(fin)); H, W = raw[0].shape[:2]; prev = {}
    rows = {c: {"pos": [], "size": [], "shape": [], "eyes": [], "length": [], "mr": [], "mf": [], "seen": 0, "lost": 0} for c in chars}; last = {}
    for i in range(0, n, step):
        a = raw[i]; b = fin[i] if fin[i].shape[:2] == (H, W) else cv2.resize(fin[i], (W, H))
        got = ff.track_assign(ff.detect_kps(a), gallery, chars, prev); prev = {c: v for c, v in got.items() if v is not None} or prev
        db = ff.detect_kps(b)
        for c in chars:
            fa = got.get(c)
            if fa is None: continue
            r = rows[c]; r["seen"] += 1
            fb = max(db, key=lambda q: ff._iou(fa["box"], q["box"]), default=None)
            if fb is None or ff._iou(fa["box"], fb["box"]) < 0.25:
                r["lost"] += 1; continue
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = fa["box"], fb["box"]; wa, ha = ax1 - ax0, ay1 - ay0
            r["pos"].append(float(np.hypot((ax0 + ax1 - bx0 - bx1) / 2, (ay0 + ay1 - by0 - by1) / 2)) / W); r["size"].append((bx1 - bx0) / max(1.0, wa))
            ka = (fa["kps"] - [ax0, ay0]) / [wa, ha]; kb = (fb["kps"] - [bx0, by0]) / [max(1.0, bx1 - bx0), max(1.0, by1 - by0)]
            r["shape"].append(float(np.abs(ka - kb).mean()))
            # the face itself drawn larger or smaller (a redraw can widen the eyes and lengthen the face while the box stays put)
            ea, eb = float(np.linalg.norm(fa["kps"][1] - fa["kps"][0])), float(np.linalg.norm(fb["kps"][1] - fb["kps"][0]))
            la = float(np.linalg.norm((fa["kps"][3] + fa["kps"][4]) / 2 - (fa["kps"][0] + fa["kps"][1]) / 2)); lb = float(np.linalg.norm((fb["kps"][3] + fb["kps"][4]) / 2 - (fb["kps"][0] + fb["kps"][1]) / 2))
            if ea > 8 and la > 8: r["eyes"].append(eb / ea); r["length"].append(lb / la)
            # mouth: the patch around the mouth corners, compared frame to frame, in both clips at the same place
            mx0, mx1 = int(min(fa["kps"][3][0], fa["kps"][4][0]) - 0.12 * wa), int(max(fa["kps"][3][0], fa["kps"][4][0]) + 0.12 * wa)
            my = int((fa["kps"][3][1] + fa["kps"][4][1]) / 2); my0, my1 = int(my - 0.16 * ha), int(my + 0.2 * ha)
            ca, cb = a[max(0, my0):my1, max(0, mx0):mx1], b[max(0, my0):my1, max(0, mx0):mx1]
            if ca.size and cb.size:      # a fixed patch size, so the mouth can be compared from frame to frame while the face moves
                pa = cv2.resize(cv2.cvtColor(ca, cv2.COLOR_BGR2GRAY), (64, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
                pb = cv2.resize(cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY), (64, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
                if c in last:
                    r["mr"].append(float(np.abs(pa - last[c][0]).mean())); r["mf"].append(float(np.abs(pb - last[c][1]).mean()))
                last[c] = (pa, pb)
    out = {}
    for c, r in rows.items():
        if not r["seen"]:
            out[c] = None; continue
        mouth = None
        if len(r["mr"]) >= 6 and np.max(r["mr"]) > 2.0 and np.std(r["mr"]) > 0.3:      # only when the mouth really moves in the take
            mouth = float(np.corrcoef(r["mr"], r["mf"])[0, 1]) if np.std(r["mf"]) > 1e-6 else 0.0
        out[c] = {"frames": r["seen"], "lost": round(r["lost"] / r["seen"], 3), "pos_p90": round(float(np.percentile(r["pos"], 90)), 4) if r["pos"] else None,
                  "size": round(float(np.median(r["size"])), 3) if r["size"] else None, "shape_p90": round(float(np.percentile(r["shape"], 90)), 4) if r["shape"] else None,
                  "mouth": None if mouth is None else round(mouth, 2)}
        if r["eyes"]:      # median over the clip, and the worst stretch (90th percentile of how far from 1)
            fx = np.sqrt(np.array(r["eyes"]) * np.array(r["length"])); out[c].update(eyes_x=round(float(np.median(r["eyes"])), 3), length_x=round(float(np.median(r["length"])), 3),
                                                                                    face_x=round(float(np.median(fx)), 3), face_x_far=round(float(fx[np.argsort(np.abs(fx - 1))[int(0.9 * (len(fx) - 1))]]), 3))
    return out


def reframed(raw, fin, n=6):
    """Was the whole picture zoomed or shifted by the finish? Matches the take's frames to the finished ones.
    -> {"scale": median, "shift": share of the frame width, "frames": measured} or None when nothing could be matched."""
    H, W = raw[0].shape[:2]; m = min(len(raw), len(fin)); sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02); sc_, sh = [], []
    for i in np.linspace(2, m - 3, n).astype(int):
        a = cv2.cvtColor(raw[i], cv2.COLOR_BGR2GRAY); b = fin[i] if fin[i].shape[:2] == (H, W) else cv2.resize(fin[i], (W, H)); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
        if da is None or db is None or len(ka) < 12 or len(kb) < 12: continue
        g = [x for x, y in (p for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(g) < 12: continue
        M, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in g]), np.float32([kb[x.trainIdx].pt for x in g]), method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None or inl is None or int(inl.sum()) < 12: continue
        c = M @ np.array([W / 2, H / 2, 1.0]); sc_.append(float(np.hypot(M[0, 0], M[1, 0]))); sh.append(float(np.hypot(c[0] - W / 2, c[1] - H / 2)) / W)      # where the centre of the picture went
    return {"scale": round(float(np.median(sc_)), 4), "shift": round(float(np.median(sh)), 4), "frames": len(sc_)} if len(sc_) >= 2 else None


def lights(raw, fin, step=4):
    """Do the lights of the take stay lit? Every bright patch of the take (a torch, a lamp, a screen, a window) is looked
    up at the same place in the finished clip. -> {"lit_px": lit area per frame, "kept": median brightness kept,
    "dimmed": share of the lit area that lost its brightness, "luma_x": whole-picture brightness against the take}"""
    kept, area, lum, n = [], [], [], 0
    for i in range(2, min(len(raw), len(fin)), step):
        a = cv2.cvtColor(raw[i], cv2.COLOR_BGR2GRAY); f = fin[i] if fin[i].shape[:2] == a.shape else cv2.resize(fin[i], a.shape[::-1]); b = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lum.append((float(b.mean()) + 1.0) / (float(a.mean()) + 1.0)); n += 1
        num, lab, st, _ = cv2.connectedComponentsWithStats((a >= 225).astype(np.uint8), 8)
        for k in range(1, num):
            if st[k, cv2.CC_STAT_AREA] < 10: continue
            near = cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0      # a light may sit a pixel or two away after a redraw
            area.append(int(st[k, cv2.CC_STAT_AREA])); kept.append(float(np.percentile(b[near], 90)) / float(a[lab == k].mean()))
    if not n:
        return None
    ar, kp = np.array(area, np.float64), np.array(kept)
    return {"lit_px": round(float(ar.sum()) / n, 1), "kept": round(float(np.median(kp)), 3) if len(kp) else None,
            "dimmed": round(float(ar[kp < 0.7].sum() / ar.sum()), 3) if len(kp) else None, "luma_x": round(float(np.median(lum)), 3)}


def face_detail(frames, gallery, chars):
    from . import faces
    out = {c: [] for c in chars}
    for f in frames[3::6]:
        got, _ = faces.assign([x for x in faces.detect(f) if x["det"] >= 0.5], gallery, list(chars))
        for c in chars:
            x = got.get(c)
            if x is None: continue
            x0, y0, x1, y1 = [int(max(0, v)) for v in x["box"]]; crop = f[y0:y1, x0:x1]
            if crop.size: out[c].append(float(cv2.Laplacian(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (192, 192), interpolation=cv2.INTER_AREA), cv2.CV_64F).var()))
    return {c: round(float(np.median(v)), 1) if v else None for c, v in out.items()}


def second_scores(bible, clips, chars):
    """Identity by a second, independent network (glintr100). -> {clip name: {char: p20}} or None when it is not installed."""
    from . import facefix as ff
    if not (cfg.FACEFIX / "glintr100.onnx").exists():
        return None
    g = bible.gallery(); means = {c: ff.glint_gallery(bible.gallery_images(c)) for c in chars}
    return {pathlib.Path(p).name: {c: (v or {}).get("p20") for c, v in ff.glint_score(p, g, chars, means).items()} for p in clips}


def check(scene, shot, raw, fin, steps=()):
    """Everything that decides whether a finished clip may replace its take. -> {"ok", "problems", "notes", ...}"""
    with heavy("cpu", lambda *_: None):      # scoring uses every core: one heavy job at a time
        return _check(scene, shot, raw, fin, steps)


def _check(scene, shot, raw, fin, steps=()):
    from .shotqc import qc_take
    T = scene.T; g = scene.bible.gallery(); chars = [c for c, v in scene.shot_chars(shot).items() if v.get("face", True)]
    probs, notes = [], []
    q_raw, q_fin = qc_take(scene, shot, raw), qc_take(scene, shot, fin)
    probs += [f"finished clip fails the take checks: {f}" for f in q_fin["fails"] if "chained start" not in f]
    ident = {}
    for c in chars:
        a, b = (q_raw.get("ids") or {}).get(c, {}).get("p20"), (q_fin.get("ids") or {}).get(c, {}).get("p20")
        ident[c] = {"take": a, "finished": b}
        if a is not None and b is not None and b < a - T["finish_id_drop"]:
            probs.append(f"{c}: identity fell from {a:.2f} to {b:.2f} against the master (allowed drop {T['finish_id_drop']})")
        if a is not None and b is None:
            probs.append(f"{c}: face no longer measurable in the finished clip")
    talkers = speakers(shot, chars)
    fr, ff_ = _frames(raw), _frames(fin)
    if abs(len(fr) - len(ff_)) > 1: probs.append(f"finished clip has {len(ff_)} frames, the take has {len(fr)}")
    dr = drift(fr, ff_, g, chars)
    for c, d in dr.items():
        if d is None: continue
        if d["lost"] > T["drift_lost"]: probs.append(f"{c}: face lost or moved away in {d['lost'] * 100:.0f}% of frames")
        if d["pos_p90"] is not None and d["pos_p90"] > T["drift_pos"]: probs.append(f"{c}: face moved {d['pos_p90'] * 100:.1f}% of the frame width from where the take has it (allowed {T['drift_pos'] * 100:.0f}%)")
        if d["size"] is not None and not T["drift_size"][0] <= d["size"] <= T["drift_size"][1]: probs.append(f"{c}: face size x{d['size']:.2f} of the take")
        if d.get("face_x") is not None:
            lo, hi = T["drift_face"]; far = d["face_x_far"] if abs(d["face_x_far"] - 1) > abs(d["face_x"] - 1) else d["face_x"]
            if not lo <= d["face_x"] <= hi: probs.append(f"{c}: the face is redrawn x{d['face_x']:.2f} the size it has in the take (eyes x{d['eyes_x']:.2f}, length x{d['length_x']:.2f}; allowed {lo}-{hi})")
            elif abs(far - 1) > T["drift_face_note"]: notes.append(f"{c}: the face is redrawn up to x{far:.2f} the size it has in the take (eyes x{d['eyes_x']:.2f}, length x{d['length_x']:.2f}): compare the head by eye")
        if d["shape_p90"] is not None and d["shape_p90"] > T["drift_shape"]: probs.append(f"{c}: face shape or expression changed (landmarks off by {d['shape_p90']:.3f}, allowed {T['drift_shape']})")
        if d["mouth"] is not None and d["mouth"] < T["drift_mouth"]:
            if c in talkers: probs.append(f"{c}: mouth movement no longer follows the take (match {d['mouth']:.2f} < {T['drift_mouth']}): lip-sync at risk")
            else: notes.append(f"{c} (not speaking in this shot): mouth moves differently from the take (match {d['mouth']:.2f}): look at the expression")
    rf = reframed(fr, ff_)
    if rf:
        lo, hi = T["drift_frame"]
        if not lo <= rf["scale"] <= hi: probs.append(f"the whole picture is x{rf['scale']:.3f} the size of the take (allowed {lo}-{hi}): the finish zoomed it")
        if rf["shift"] > T["drift_frame_shift"]: probs.append(f"the whole picture moved {rf['shift'] * 100:.1f}% of the frame width against the take (allowed {T['drift_frame_shift'] * 100:.1f}%)")
    li = lights(fr, ff_)
    if li:
        if li["dimmed"] is not None and li["lit_px"] >= T["lights_min_px"]:
            if li["dimmed"] > T["lights_dimmed"]: probs.append(f"a light in the take went dark in the finished clip ({li['dimmed'] * 100:.0f}% of the lit area lost its brightness): refine with the story prompt, or say what must stay lit in finish_opts \"keep\"")
            elif li["dimmed"] > T["lights_dimmed_note"]: notes.append(f"{li['dimmed'] * 100:.0f}% of the lit area of the take is dimmer in the finished clip: look at the lights")
        lo, hi = T["drift_luma"]
        if not lo <= li["luma_x"] <= hi: probs.append(f"the finished clip is x{li['luma_x']:.2f} as bright as the take (allowed {lo}-{hi}): it would jump in the edit")
    det = {"take": face_detail(fr, g, chars), "finished": face_detail(ff_, g, chars)}
    for c in chars:
        a, b = det["take"].get(c), det["finished"].get(c)
        if a and b and b < 0.9 * a: notes.append(f"{c}: the finished face is softer than the take (detail {b:.0f} against {a:.0f})")
    sec = None
    try:
        sec = second_scores(scene.bible, [raw, fin], chars)
        if sec:
            a, b = sec[pathlib.Path(raw).name], sec[pathlib.Path(fin).name]
            for c in chars:
                if a.get(c) is not None and b.get(c) is not None and b[c] < a[c] - T["finish_id_drop"]:
                    probs.append(f"{c}: the second face scorer fell from {a[c]:.2f} to {b[c]:.2f}")
    except Exception as e:      # the second scorer is an extra opinion, not a reason to stop
        notes.append(f"second scorer not run ({type(e).__name__}: {e})")
    return {"ok": not probs, "problems": probs, "notes": notes, "identity": ident, "second_scorer": sec, "drift": dr, "frame": rf, "lights": li, "face_detail": det,
            "words": q_fin.get("words"), "flags": q_fin.get("flags", [])}


# ---------------------------------------------------------------- run
def run(scene, shot, take, steps=None, over=None, redo=False, variant=None, log=print):
    """Finish an accepted take. -> record {"clip", "sha", "steps", "opts", "ok", "checks"} (also when it fails), or None
    when there is nothing to do. With `variant` the clip is written beside the take for comparison only."""
    steps = list(steps if steps is not None else steps_for(scene, shot))
    if not steps:
        return None
    o = opts_for(scene, shot, over); take = pathlib.Path(take); tag = f"_fin_{variant}" if variant else "_fin"
    out = take.with_name(take.stem + tag + ".mp4"); rec = {"steps": steps, "opts": o, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if "refine" in steps and o["mode"] == "redraw":
            if "facefix" not in steps:
                raise ValueError("refine in redraw mode re-draws faces: add the facefix step, or use mode single")
            if _chained(scene, shot):
                raise ValueError("refine in redraw mode on a chained shot would break the join: use facefix alone or mode single")
        if redo or not out.exists():
            cur = take
            if "refine" in steps:
                cur = refine(scene, shot, cur, take.with_name(take.stem + tag + ".ref.mp4"), o, log)
            if "facefix" in steps:
                nxt = take.with_name(take.stem + tag + ".ff.mp4"); facefix(scene, shot, cur, nxt, o, log); cur = nxt
            pathlib.Path(cur).replace(out)
        rec.update(clip=out.name, sha=sha(out)); c = check(scene, shot, take, out, steps); rec.update(ok=c["ok"], checks=c)
        log(f"[finish] {shot['id']}: {'+'.join(steps)} {'PASS' if c['ok'] else 'FAIL'} identity {c['identity']} second {c['second_scorer']} detail {c['face_detail']}"
            + "".join(f"\n      ! {p}" for p in c["problems"]) + "".join(f"\n      . {x}" for x in c["notes"]))
    except ValueError as e:
        rec.update(ok=False, checks={"ok": False, "problems": [str(e)], "notes": []}); log(f"[finish] {shot['id']}: not finished: {e}")
    return rec


def finish_shot(scene, shot_id, steps=None, over=None, redo=False, variant=None, log=print):
    """The accepted take of a shot, finished and recorded (or only compared, with `variant`)."""
    shot = scene.shot(shot_id); rp = scene.D / "qc" / f"{shot_id}.json"
    if not rp.exists() or json.loads(rp.read_text()).get("status") != "accepted":
        return {"shot": shot_id, "ok": False, "checks": {"problems": ["no accepted take: finishing only runs on an approved take"]}}
    r = json.loads(rp.read_text()); take = scene.D / "clips" / r["take"]
    rec = run(scene, shot, take, steps, over, redo, variant, log)
    if rec is None:
        return {"shot": shot_id, "ok": True, "note": "no finish steps set for this shot"}
    if not variant:
        r["finished"] = rec; rp.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        link = scene.D / "clips" / f"{shot_id}.mp4"; link.unlink(missing_ok=True); link.symlink_to(rec["clip"] if rec.get("ok") else r["take"])
    return dict(rec, shot=shot_id, take=r["take"], variant=variant)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    from .scene import Scene
    if a[0] == "check":
        from .bible import Bible
        from . import faces as _f
        with heavy("cpu"):      # scoring uses every core: it waits for a running render instead of running beside it
            raw, fin = _frames(a[1]), _frames(a[2]); b = Bible(a[3]); chars = a[4].split(",")
            rep = {"drift": drift(raw, fin, b.gallery(), chars), "frame": reframed(raw, fin), "lights": lights(raw, fin), "face_detail": {"take": face_detail(raw, b.gallery(), chars), "finished": face_detail(fin, b.gallery(), chars)},
                   "second_scorer": second_scores(b, [a[1], a[2]], chars)}
        print("JSON:" + json.dumps(rep, ensure_ascii=False)); sys.exit(0)
    sc = Scene(a[0], a[1]); flags = {"--steps", "--mode", "--prompt", "--strength", "--model", "--detail", "--detail-scale", "--variant", "--keep"}
    shots = [x for i, x in enumerate(a[2:], 2) if not x.startswith("--") and a[i - 1] not in flags] or [s["id"] for s in sc.shots if steps_for(sc, s)]
    over = {k: v for k, v in {"mode": opt("--mode"), "prompt": opt("--prompt"), "model": opt("--model")}.items() if v}
    if opt("--strength"): over["strength"] = float(opt("--strength"))
    if opt("--keep"): over["keep"] = opt("--keep")
    if opt("--detail") is not None: over["detail"] = float(opt("--detail"))
    if opt("--detail-scale") is not None: over["detail_scale"] = float(opt("--detail-scale"))
    if "--pin" in a: over["pin"] = True
    steps = opt("--steps").split(",") if opt("--steps") else None; bad = 0
    for sid in shots:
        r = finish_shot(sc, sid, steps, over, "--redo" in a, opt("--variant")); bad += not r.get("ok")
        print("JSON:" + json.dumps(r, ensure_ascii=False))
    sys.exit(1 if bad else 0)
