"""Motion transfer: one performance, played by another character (the Higgsfield feature called Genjutsu).

Give it a driving clip (someone moving) and a character. The character does what the performer did.

How (mode "keyframes", works today with nothing extra to download):
  1. the driving clip is sampled about once a second (on LTX's 8-frame grid);
  2. in every sampled frame the performer is replaced by the character: an image edit of that frame with the character
     as reference, "same pose, same position, same framing". The first keyframe is made from the character master, the
     later ones from that first keyframe, so clothes and light stay the same from keyframe to keyframe;
  3. LTX plays one shot through all the keyframes in order, each pinned at its own frame.
So poses and timing follow the driver at about one-second precision, and the motion in between is the model's.
The result is measured, not assumed: identity against the character, and how well the face path and the overall
movement follow the driving clip.

Mode "control" (frame-accurate, a later step): LTX-2.5 has no pose-control LoRA yet. Its control LoRAs are gated on
Hugging Face (the account must accept the licence): Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render, 1.31 GB. When that
file is on disk pass --control-lora PATH and the driving clip is used as the control video (`ltx-2-mlx ic-lora`).

usage: python -m creator.motion DRIVER.mp4 OUT.mp4 --action "what the performer does, present tense"
         (--film FILM --char MEERA/night | --face PORTRAIT.png)      who plays it
         [--gap 24] [--seconds 5] [--start 0] [--background keep|"words for a new place"] [--audio driver|ltx]
         [--strength 0.85] [--seed 7] [--first LOCKED_FIRST_FRAME.png] [--mode auto|keyframes] [--repose]
"""
import json, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, cv2  # noqa: E402
from consistency import cfg, faces, imagegen, layout  # noqa: E402
from consistency.heavy import heavy  # noqa: E402

SIZES = {"wide": (1024, 576), "tall": (576, 1024), "square": (768, 768)}


def _read(p, start=0.0, seconds=None):
    cap = cv2.VideoCapture(str(p)); fps = cap.get(cv2.CAP_PROP_FPS) or 24.0; fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release()
    a = int(start * fps); b = len(fr) if seconds is None else min(len(fr), a + int(seconds * fps))
    return fr[a:b], fps


def _fit(img, w, h):
    H, W = img.shape[:2]; s = max(w / W, h / H); r = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_LANCZOS4)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w]


def _clay_unused(img):
    """A filmed frame made to look like a grey 3D viewport render: no colour, no fine texture, mid-grey shading.
    The LTX-2.5 layout-to-render control LoRA was trained on clay viewports and blockouts, not on footage."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    for _ in range(2): g = cv2.bilateralFilter(g, 9, 40, 9)
    g = cv2.normalize(g.astype(np.float32), None, 60, 215, cv2.NORM_MINMAX)
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _main_face(img):
    fs = [f for f in faces.detect(img) if f["det"] >= 0.5]
    return max(fs, key=lambda f: f["w"]) if fs else None


def _sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def follow(driver, result):
    """How well the result follows the driving clip. Both lists of BGR frames at the same rate and length.
    -> face path error (share of frame width), face size ratio, movement match (flow direction agreement 0-1)."""
    n = min(len(driver), len(result)); idx = list(range(0, n, 4)); ce, sr = [], []
    for i in idx:
        a, b = _main_face(driver[i]), _main_face(result[i])
        if a is None or b is None: continue
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a["box"], b["box"]
        wa, wb = driver[i].shape[1], result[i].shape[1]
        ce.append(float(np.hypot((ax0 + ax1) / 2 / wa - (bx0 + bx1) / 2 / wb, (ay0 + ay1) / 2 / driver[i].shape[0] - (by0 + by1) / 2 / result[i].shape[0])))
        sr.append(((bx1 - bx0) / wb) / max(1e-6, (ax1 - ax0) / wa))
    g = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
    agree, wsum = 0.0, 0.0
    for i in range(0, n - 4, 4):      # flow over 4 frames, compared where the driver really moves
        fa = cv2.calcOpticalFlowFarneback(g(driver[i]), g(driver[i + 4]), None, 0.5, 3, 21, 3, 5, 1.2, 0)
        fb = cv2.calcOpticalFlowFarneback(g(result[i]), g(result[i + 4]), None, 0.5, 3, 21, 3, 5, 1.2, 0)
        fa, fb = cv2.blur(fa, (9, 9)), cv2.blur(fb, (9, 9)); ma = np.linalg.norm(fa, axis=2); mb = np.linalg.norm(fb, axis=2)
        m = ma > max(0.6, np.percentile(ma, 70))
        if m.sum() < 40: continue
        cos = (fa * fb).sum(axis=2)[m] / (ma[m] * mb[m] + 1e-6)
        agree += float(np.clip(cos, -1, 1).mean()) * float(ma[m].mean()); wsum += float(ma[m].mean())
    return {"faces_compared": len(ce), "face_path_error": round(float(np.median(ce)), 3) if ce else None, "face_size_ratio": round(float(np.median(sr)), 2) if sr else None,
            "movement_match": round(agree / wsum, 2) if wsum else None}


def transfer(driver, out, action, film=None, char=None, face=None, gap=24, seconds=5.0, start=0.0, background="keep", audio="ltx",
             strength=0.85, seed=7, control_lora=None, repose_first=False, first=None, mode="auto", log=print):
    # with the layout-control model installed, the driver becomes a grey layout and one first frame sets the look
    if control_lora is None and mode != "keyframes" and layout.available(): control_lora = layout.LORA
    driver, out = pathlib.Path(driver).expanduser().resolve(), pathlib.Path(out).expanduser().resolve()      # LTX runs from its own folder: absolute paths only
    work = out.with_suffix(".work"); work.mkdir(parents=True, exist_ok=True)
    src, fps = _read(driver, start, seconds)
    if len(src) < 9:
        raise SystemExit("the driving clip is too short")
    H0, W0 = src[0].shape[:2]; W, H = SIZES["wide" if W0 / H0 > 1.15 else "tall" if H0 / W0 > 1.15 else "square"]
    frames = min(241, 8 * max(1, int(round((len(src) / fps * cfg.FPS - 1) / 8))) + 1)
    drv = [_fit(src[min(len(src) - 1, int(round(i / cfg.FPS * fps)))], W, H) for i in range(frames)]      # the driver on the 24 fps grid
    # ---- who plays it
    target_emb = None; keep = ""; gal = None; cid = None
    if film and char:
        from consistency.bible import Bible
        b = Bible(film); cid, _, cos = char.partition("/"); gal = b.gallery(); keep = b.chars[cid].get("keep", "")
        ref = b.seed(cid)
        if cos:      # the cut-out master on a plain backdrop is the cleanest reference: no room, fire or props to leak into the keyframe
            kp = b.M / cid / f"key_{cos}.png"; ref = kp if kp.exists() else b.costume(cid, cos)
    elif face:
        ref = pathlib.Path(face); f = _main_face(cv2.imread(str(ref)))
        if f is None: raise SystemExit("no face found in the --face picture")
        target_emb = f["emb"]
    else:
        raise SystemExit("say who plays it: --film FILM --char NAME/costume, or --face PORTRAIT.png")
    def ident(img):
        f = _main_face(img)
        if f is None: return None
        return gal.sim(f["emb"], cid) if gal is not None else _sim(f["emb"], target_emb)
    # ---- keyframes: the performer replaced by the character, pose kept
    ks = list(range(0, frames - 1, max(8, 8 * round(gap / 8)))) + [frames - 1]
    if len(ks) >= 2 and ks[-1] - ks[-2] < 8: ks.pop(-2)
    if control_lora: ks = [0]      # the control clip carries the motion; one keyframe sets the look
    bg = "Keep the background, the light and everything else in the first picture as it is." if background == "keep" else f"Place them in {background}, with the same framing and camera angle as the first picture."
    stills = []; rows = []; ref0 = None
    for n_, k in enumerate(ks):
        raw = work / f"drv_{k:03d}.png"; cv2.imwrite(str(raw), drv[k]); st = work / f"key_{k:03d}.png"; best = None
        if first and k == 0:      # a locked first frame supplied by the caller (a checked scene still): it carries face and clothes
            cv2.imwrite(str(st), _fit(cv2.imread(str(pathlib.Path(first).expanduser())), W, H))
        # every keyframe is made from the character MASTER. Making later keyframes from the first one was tried: the first
        # keyframe's props leaked in (a second phone) and the look turned to an outlined drawing by the third generation.
        who = ref
        look = "Photorealistic cinematic film still, natural skin and cloth, the same light as the first picture."
        wording = [f"Replace the person in the first picture with the person from the second picture: their face, hair, body and exactly the clothes they wear in the second picture. {keep} They hold exactly the pose of the person in the first picture: the same body position, the same arms and hands holding the same things, the same head direction and expression, at the same place and size in the frame. {bg} {look}",
                   f"The person from the second picture, in the clothes they wear there, now stands in for the person in the first picture, copying their pose, gesture, head turn, expression, position and size in the frame exactly. {keep} {bg} {look}"]
        # Later keyframes are edits OF the first keyframe (so face, clothes, room and light stay the same picture) with the
        # driver's frame as the pose reference. If the pose is not taken up, the master-based wording is the fallback.
        repose = (f"Keep this exact person: the same face, hair, clothes, the same room and the same light. Change only their pose and expression to match the person in the second picture: "
                  f"the same body position, the same arms and hands, the same head direction and open or closed mouth, at the same place and size in the frame. {look}")
        # (measured 16 Nov 2026: re-posing the first keyframe keeps clothes but the pose is not taken up, movement match 0.01
        # against 0.44 for master-based keyframes; it stays available as --repose for slow, small moves)
        plans = [([raw, who], w_) for w_ in wording] if (ref0 is None or not repose_first) else [([ref0, raw], repose)] + [([raw, who], wording[0])]
        for t, (refs_, wd) in enumerate(plans if not st.exists() else []):
            cand = work / f"key_{k:03d}.c{t}.png"
            imagegen.edit(refs_, wd.replace("  ", " "), cand, size=f"{W}x{H}", log=lambda *_: None)
            im = cv2.imread(str(cand)); sc = ident(im); fa, fb = _main_face(drv[k]), _main_face(im)
            pose = None if fa is None or fb is None else float(np.hypot((fa["box"][0] + fa["box"][2] - fb["box"][0] - fb["box"][2]) / 2 / W, (fa["box"][1] + fa["box"][3] - fb["box"][1] - fb["box"][3]) / 2 / H))
            score = (sc if sc is not None else 0.3) - 1.5 * (pose if pose is not None else 0.1)
            if best is None or score > best[0]: best = (score, cand, sc, pose)
            if (pose is not None and pose < 0.04) and (ref0 is not None or (sc is not None and sc >= 0.5)): break
        if best: pathlib.Path(best[1]).replace(st)
        for c in work.glob(f"key_{k:03d}.c*.png"): c.unlink()
        im = cv2.imread(str(st)); sc = ident(im) if best is None else best[2]
        rows.append({"frame": k, "identity": None if sc is None else round(sc, 3), "face_offset": None if not best or best[3] is None else round(best[3], 3)})
        log(f"[motion] keyframe {k}: identity {rows[-1]['identity']} face offset {rows[-1]['face_offset']}")
        stills.append(st)
        if ref0 is None: ref0 = st
    # ---- one shot through all keyframes
    if control_lora:
        # the driver as a grey "clay" layout: it carries the framing and the movement, the first keyframe carries the look
        ctrl = work / "control.mp4"
        pr = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(cfg.FPS), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(ctrl)], stdin=subprocess.PIPE)
        for f in drv: pr.stdin.write(layout.clay(f).tobytes())
        pr.stdin.close(); pr.wait()
        cmd = ["uv", "run", "ltx-2-mlx", "ic-lora", "--model", str(cfg.LTX_PACK), "--prompt", action, "--height", str(H), "--width", str(W), "--frames", str(frames), "--frame-rate", str(cfg.FPS), "--seed", str(seed), "-o", str(out),
               "--lora", str(control_lora), "1.0", "--video-conditioning", str(ctrl), "1.0", "--image", str(stills[0]), "0", "1.0"]
    else:
        cmd = ["uv", "run", "ltx-2-mlx", "generate", "--distilled", "--model", str(cfg.LTX_PACK), "--prompt", action, "--height", str(H), "--width", str(W), "--frames", str(frames), "--frame-rate", str(cfg.FPS), "--seed", str(seed), "-o", str(out)]
        for n_, (k, st) in enumerate(zip(ks, stills)):
            cmd += ["--image", str(st), str(k), "1.0" if n_ in (0, len(ks) - 1) else str(strength)]
    t = time.time()
    with heavy("ltx", log):
        subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(work / "ltx.log", "w"), stderr=subprocess.STDOUT)
    if not out.exists():
        log(f"[motion] LTX wrote no video, see {work / 'ltx.log'}"); return {"ok": False, "out": str(out), "keyframes": rows}
    if audio == "driver":      # keep the performer's sound under the new picture
        tmp = out.with_suffix(".a.mp4")
        subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(out), "-ss", f"{start:.3f}", "-i", str(driver), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest", str(tmp)], check=True); tmp.replace(out)
    res_fr, _ = _read(out); ids = [x for x in (ident(res_fr[i]) for i in range(1, len(res_fr), 6)) if x is not None]
    fol = follow(drv, res_fr)
    rep = {"ok": True, "out": str(out), "mode": "control" if control_lora else "keyframes", "frames": frames, "seconds_to_render": round(time.time() - t), "keyframes": rows,
           "identity": {"p20": round(float(np.percentile(ids, 20)), 3), "mean": round(float(np.mean(ids)), 3), "frames": len(ids)} if ids else None, "follows_driver": fol, "problems": []}
    if ids and np.percentile(ids, 20) < 0.40: rep["problems"].append(f"the face does not hold: identity {np.percentile(ids, 20):.2f} against the character (0.40 or more is the same person)")
    if fol["movement_match"] is not None and fol["movement_match"] < 0.35: rep["problems"].append(f"the movement only loosely follows the driver (match {fol['movement_match']}): use a smaller --gap or a clearer --action")
    if fol["face_path_error"] is not None and fol["face_path_error"] > 0.08: rep["problems"].append(f"the head is not where the performer's head is (off by {fol['face_path_error'] * 100:.0f}% of the frame width)")
    rep["ok"] = not rep["problems"]; (work / "report.json").write_text(json.dumps(rep, indent=1)); log("JSON:" + json.dumps(rep))
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or "--action" not in a:
        print(__doc__); sys.exit(2)
    o = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    r = transfer(a[0], a[1], o("--action"), o("--film"), o("--char"), o("--face"), int(o("--gap", 24)), float(o("--seconds", 5)), float(o("--start", 0)), o("--background", "keep"),
                 o("--audio", "ltx"), float(o("--strength", 0.85)), int(o("--seed", 7)), o("--control-lora"), "--repose" in a, o("--first"), o("--mode", "auto"))
    sys.exit(0 if r.get("ok") else 1)
