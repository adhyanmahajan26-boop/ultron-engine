"""Automatic QC of one video take against the bible masters. A take with any FAIL is never used.

Checks (see cfg.T for the numbers):
  IDENTITY  every expected character, sampled 4x per second, ArcFace vs the MASTER gallery (not the take's own still):
            20th percentile >= id_close / id_medium, no frame under id_floor, beats every other cast member by id_margin,
            and does not drift between the first and last third of the take.
  FACES     no extra large face appears that is not in the shot's cast.
  HANDS     extra hands = fail; malformed / melting hands = flag for the visual review.
  GLITCH    frame-difference spikes (non-motion shots).
  JUMP      the background must not turn into another place during the take.
  MOTION    scare / action shots must really move (mean and peak frame difference); a still flash cannot pass.
  WORDS     spoken lines: Whisper overlap, last word not cut off.
  COSTUME   torso colour signature must stay with the take's start (flag).
FLAGS do not reject a take but must be cleared by the reviewer on the scene sheet before the gate opens.
"""
import difflib, io, json, os, re, subprocess, tempfile, unicodedata, pathlib
import numpy as np, cv2, soundfile as sf
from . import cfg, faces, hands, continuity


def read_frames(clip):
    cap = cv2.VideoCapture(str(clip)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def _nz(t):
    t = unicodedata.normalize("NFC", t).replace("ऊ", "उ").replace("ी", "ि").replace("ू", "ु").replace("ं", "").replace("ँ", "").replace("़", "")
    dev = re.sub(r"[^ऀ-ॿ]", "", t).replace("।", "")
    return dev if dev else re.sub(r"[^a-z0-9]", "", t.lower())


def heard(clip, lang="hi"):
    env = dict(os.environ, ULTRON_WHISPER=cfg.WHISPER)
    r = subprocess.run([cfg.PY, str(pathlib.Path(__file__).with_name("words_worker.py")), lang, str(clip)], capture_output=True, text=True, env=env)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON:")]
    return json.loads(line[-1][5:]).get(str(clip), "") if line else ""


def tail_db(clip):
    raw = subprocess.run([cfg.FF, "-v", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", "-"], capture_output=True).stdout
    if not raw:
        return -99.0
    y, sr = sf.read(io.BytesIO(raw)); seg = y[-int(0.12 * sr):]
    return float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9))


def qc_take(scene, shot, clip, log=None):
    T = scene.T; g = scene.bible.gallery(); kind = shot.get("kind", "beat")
    frames = read_frames(clip); n = len(frames)
    res = {"id": shot["id"], "clip": pathlib.Path(clip).name, "frames": n, "kind": kind}
    fails, flags = [], []
    if n < 9:
        return dict(res, ok=False, fails=["take has no frames"], flags=[], score=-9)
    chars = scene.shot_chars(shot)
    facing = [c for c, v in chars.items() if v.get("face", True)]
    idx = list(range(3, n, 6))
    per = {c: [] for c in facing}; widths = {c: [] for c in facing}; others = {c: [] for c in facing}; miss = {c: 0 for c in facing}
    extra_frames = 0; torso = {c: [] for c in facing}; boxes_first, boxes_last = [], []
    for k, i in enumerate(idx):
        fs = [f for f in faces.detect(frames[i]) if f["det"] >= 0.5]
        got, extras = faces.assign(fs, g, facing)
        if k == 0: boxes_first = [f["box"] for f in fs]
        if k == len(idx) - 1: boxes_last = [f["box"] for f in fs]
        if sum(1 for f in extras if f["w"] >= T["small_px"] * 1.3) > (len(chars) - len(facing)) and not shot.get("crowd"):
            extra_frames += 1
        for c in facing:
            f = got[c]
            if f is None or f["w"] < T["small_px"]:
                miss[c] += 1; continue
            per[c].append(f["sim"]); widths[c].append(f["w"])
            others[c].append(max([v for kk, v in f["others"].items() if kk != c and v is not None] or [0]))
            ts = continuity.torso_sig(frames[i], f["box"])
            if ts is not None: torso[c].append(ts)
    ids = {}
    relax = shot.get("id_min")   # lowered only with a written reason (extreme expression, scare)
    for c in facing:
        s = np.array(per[c]); m = len(idx)
        if len(s) < max(2, int(0.25 * m)):
            if chars[c].get("must_face", kind == "talk"):
                fails.append(f"{c}: face visible in only {len(s)}/{m} sampled frames")
            else:
                flags.append(f"{c}: face measurable in only {len(s)}/{m} frames, identity checked by eye")
            ids[c] = {"n": int(len(s))}; continue
        w = float(np.median(widths[c])); need = relax if relax is not None else (T["id_close"] if w >= T["close_px"] else T["id_medium"])
        p20 = float(np.percentile(s, 20)); lo = float(s.min()); margin = float(np.median(s) - np.median(others[c]))
        third = max(1, len(s) // 3); drift = float(s[:third].mean() - s[-third:].mean())
        ids[c] = {"p20": round(p20, 3), "min": round(lo, 3), "mean": round(float(s.mean()), 3), "w": round(w), "margin": round(margin, 3), "drift": round(drift, 3), "n": int(len(s)), "need": need}
        floor = min(T["id_floor"], need - 0.12)
        if p20 < need: fails.append(f"{c}: identity {p20:.2f} < {need:.2f} against the master")
        if lo < floor: fails.append(f"{c}: face breaks in some frames (min {lo:.2f} < {floor:.2f})")
        if margin < T["id_margin"]: fails.append(f"{c}: not clearly this character (margin {margin:.2f})")
        if drift > shot.get("id_drift", T["id_drift"]) and kind != "scare": fails.append(f"{c}: face drifts during the take (-{drift:.2f})")
        if miss[c] > 0.5 * m and kind == "talk": flags.append(f"{c}: face lost in {miss[c]}/{m} frames")
    res["ids"] = ids
    if extra_frames >= max(2, int(0.2 * len(idx))):
        fails.append(f"an extra face that is not in the cast appears in {extra_frames}/{len(idx)} frames")
    # ---- motion / glitch / jump
    d = continuity.frame_diffs(frames); med = float(np.median(d)) + 1e-6
    res["motion"] = {"mean": round(float(d.mean()), 2), "peak": round(float(d.max()), 2), "median": round(med, 2)}
    if kind in ("scare", "action"):
        mmin = shot.get("motion_min", T["motion_min"] if kind == "scare" else T["motion_min"] * 0.5)
        mpeak = shot.get("motion_peak", T["motion_peak"] if kind == "scare" else T["motion_peak"] * 0.5)
        if d.mean() < mmin: fails.append(f"not enough motion for a {kind} beat (mean {d.mean():.1f} < {mmin})")
        if d.max() < mpeak: fails.append(f"no fast move in the {kind} beat (peak {d.max():.1f} < {mpeak})")
        frozen = int((d < 0.15).sum())
        if frozen > 0.4 * len(d): fails.append(f"{frozen}/{len(d)} frames are frozen (a still, not motion)")
    else:
        spikes = [int(k) for k, x in enumerate(d) if x > max(T["spike"] * med, 12)]
        res["spikes"] = spikes[:8]
        if spikes: fails.append(f"glitch spikes at frames {spikes[:6]}")
    if not shot.get("allow_bg_change", kind == "scare"):
        a = continuity.background_sig(frames[1], boxes_first); b = continuity.background_sig(frames[-2], boxes_last)
        jd = continuity.background_dist(a, b); res["bg_change"] = None if jd is None else round(jd, 3)
        if jd is not None and jd > T["scene_jump"]: fails.append(f"the place changes during the take (background distance {jd:.2f})")
    # ---- hands
    hs = dict(scene.spec["stills"].get(shot.get("still", ""), {}).get("hands", {}), **shot.get("hands", {}))
    hmax = hs.get("max", 2 * max(1, len(chars)))
    with tempfile.TemporaryDirectory() as td:
        pick = [int(x) for x in np.linspace(1, n - 2, 8)]
        paths = []
        for k, i in enumerate(pick):
            p = os.path.join(td, f"{k:02d}.jpg"); cv2.imwrite(p, frames[i]); paths.append(p)
        hd = hands.detect(paths); fh = [hd.get(p) or [] for p in paths]
    hf, hfl, hstat = hands.judge(fh, hmax, hs.get("expected", False), hs.get("count"))
    fails += hf; flags += hfl; res["hands"] = hstat
    if hs.get("expected") and not facing:      # a hand close-up with no face: look for skin the detector cannot explain
        un = [hands.unexplained_skin(frames[i], h)[0] for i, h in zip(pick, fh)]
        res["hands"]["unexplained_skin"] = un
        if sum(1 for u in un if u >= 1) >= 0.5 * len(un):
            flags.append(f"skin-coloured regions the hand detector cannot explain in {sum(1 for u in un if u >= 1)}/{len(un)} frames (possible extra or malformed hand)")
    res["hand_boxes"] = [[h["box"] for h in x] for x in fh]; res["hand_frames"] = pick
    # ---- costume (within the take)
    for c in facing:
        if len(torso[c]) >= 3:
            dd = max(continuity.dist(torso[c][0], t) for t in torso[c][1:])
            res.setdefault("costume", {})[c] = round(dd, 3)
            if dd > T["costume_dist"]: flags.append(f"{c}: clothing colours change during the take ({dd:.2f})")
    # ---- words
    if shot.get("line"):
        h = heard(clip, shot.get("lang", "hi")); m = difflib.SequenceMatcher(None, _nz(shot["line"]), _nz(h)).ratio(); td_ = tail_db(clip)
        res.update(heard=h, words=round(m, 3), tail_db=round(td_, 1))
        if m < T["words"]: fails.append(f"spoken words match only {m:.2f} (heard: {h})")
        if td_ > T["tail_db"]: fails.append(f"last word cut off (tail {td_:.0f} dB)")
    sims = [v["p20"] for v in ids.values() if "p20" in v]
    score = (min(sims) if sims else 0.6) + (res.get("words", 0) if shot.get("line") else 0) - 0.05 * len(flags)
    res.update(ok=not fails, fails=fails, flags=flags, score=round(float(score), 3))
    return res
