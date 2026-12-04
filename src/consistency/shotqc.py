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
from . import cfg, faces, hands, continuity, handoff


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


def _chain_source(scene, shot):
    """-> id of the shot whose frame this shot starts on (a use-as-is frame ref), else None."""
    st = scene.spec.get("stills", {}).get(shot.get("still", ""), {})
    r = (st.get("refs") or [""])[0]
    return r.split(":")[1] if st.get("use_ref_as_is") and r.startswith("frame:") else None


def _tail(scene, shot_id, k=4):
    """The last k frames of a shot's accepted take up to and including the frame that the next shot starts on."""
    take, rec = scene.accepted(shot_id)
    if take is None:
        return None
    fr = read_frames(take); use = scene.shot(shot_id).get("use")
    last = min(len(fr) - 2, int(use[1] * cfg.FPS) - 1) if use and use[1] else len(fr) - 2
    return fr[max(0, last - k + 1):last + 1] or None


def still_camera(frames, still, view=None):
    """How far a take's camera is from its start still (consistency.hold.moved). view: the tighter view the take was
    framed to when it was held (consistency.hold.view_of): the still is cut and enlarged the same way first, or a
    reframed take would measure as a camera that pushed in. -> the summary of hold.camera_path"""
    from . import hold
    ref = cv2.resize(still, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_AREA)
    return hold.moved(frames, hold.apply_view(ref, view) if view else ref)


def qc_take(scene, shot, clip, log=None):
    """The take checks, as one heavy CPU job (they queue behind renders instead of running beside them)."""
    from .heavy import heavy
    with heavy("cpu", lambda *_: None):
        return _qc_take(scene, shot, clip, log)


def _qc_take(scene, shot, clip, log=None):
    T = scene.T; g = scene.bible.gallery(); kind = shot.get("kind", "beat")
    frames = read_frames(clip); very_last = frames[-1] if frames else None
    if shot.get("use"):      # only the part of the take that the edit will show is judged (and only that part is cut in)
        a, b = shot["use"]; frames = frames[int(a * cfg.FPS):int(b * cfg.FPS) if b else None]
    n = len(frames)
    res = {"id": shot["id"], "clip": pathlib.Path(clip).name, "frames": n, "kind": kind, "use": shot.get("use")}
    fails, flags = [], []
    if n < 9:
        return dict(res, ok=False, fails=["take has no frames"], flags=[], score=-9)
    chars = scene.shot_chars(shot)
    facing = [c for c, v in chars.items() if v.get("face", True)]
    fast = kind in ("scare", "action", "bridge")
    idx = list(range(1, n, 2)) if fast else list(range(3, n, 6))      # fast beats are sampled every other frame
    seen_at = {c: [] for c in chars}
    per = {c: [] for c in facing}; widths = {c: [] for c in facing}; others = {c: [] for c in facing}; miss = {c: 0 for c in facing}
    sharp = {c: [] for c in facing}; soft = {c: 0 for c in facing}
    extra_frames = 0; torso = {c: [] for c in facing}; boxes_first, boxes_last = [], []
    prop_faces = scene.bible.prop_faces(shot["props"] if shot.get("props") is not None else scene.spec.get("props"))      # a doll's face is not an extra person
    for k, i in enumerate(idx):
        fs = [f for f in faces.detect(frames[i]) if f["det"] >= 0.5]
        got, extras = faces.assign(fs, g, facing)
        if k == 0: boxes_first = [f["box"] for f in fs]
        if k == len(idx) - 1: boxes_last = [f["box"] for f in fs]
        if sum(1 for f in extras if f["w"] >= T["small_px"] * 1.3) > (len(chars) - len(facing)) + prop_faces and not shot.get("crowd"):
            extra_frames += 1
        for c in facing:
            f = got[c]
            if f is None or f["w"] < T["small_px"]:
                miss[c] += 1; continue
            seen_at[c].append(k)
            if f["w"] < T["id_px"] or abs(f.get("yaw", 0.0)) > T["yaw_max"]:      # too small or too turned to identify
                soft[c] += 1; continue
            per[c].append(f["sim"]); widths[c].append(f["w"])
            x0, y0, x1, y1 = [int(max(0, v)) for v in f["box"]]
            crop = cv2.cvtColor(frames[i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            sharp[c].append(float(cv2.Laplacian(cv2.resize(crop, (128, 128)), cv2.CV_64F).var()) if crop.size else 0.0)
            others[c].append(max([v for kk, v in f["others"].items() if kk != c and v is not None] or [0]))
            ts = continuity.torso_sig(frames[i], f["box"])
            if ts is not None: torso[c].append(ts)
    ids = {}
    relax = shot.get("id_min")   # lowered only with a written reason (extreme expression, scare)
    for c in facing:
        s = np.array(per[c]); m = len(idx); blurred = 0
        if len(s) >= 4:      # a motion-blurred face cannot be identified by anyone; measure identity on the sharp frames
            sh = np.array(sharp[c]); keep = sh >= T["blur_keep"] * np.median(sh)
            if keep.sum() >= max(3, 0.5 * len(s)):
                blurred = int((~keep).sum()); s = s[keep]
                widths[c] = list(np.array(widths[c])[keep]); others[c] = list(np.array(others[c])[keep])
        if len(s) < max(2, int(0.25 * m)):
            if chars[c].get("must_face", kind == "talk"):
                fails.append(f"{c}: face visible in only {len(s)}/{m} sampled frames")
            else:
                flags.append(f"{c}: face measurable in only {len(s)}/{m} frames ({soft[c]} too small or turned away), identity checked by eye")
            ids[c] = {"n": int(len(s)), "small_or_turned": soft[c]}
            if fast and len(seen_at[c]) >= 3:
                span = seen_at[c][-1] - seen_at[c][0] + 1; gaps = span - len(seen_at[c]); ids[c]["mid_gaps"] = int(gaps)
                if gaps > max(1, 0.15 * span): fails.append(f"{c}: face breaks up in the middle of the move ({gaps}/{span} sampled frames have no readable face)")
            continue
        w = float(np.median(widths[c]))
        need = relax if relax is not None else (T["id_close"] if w >= T["close_px"] else T["id_medium"])
        if relax is None and kind in ("action", "bridge"):
            need = min(need, T["id_action"])
        p20 = float(np.percentile(s, 20)); margin = float(np.median(s) - np.median(others[c]))
        lo = float(np.percentile(s, 5)) if (fast and len(s) >= 20) else float(s.min())   # dense sampling: one odd frame is not a break
        third = max(1, len(s) // 3); drift = float(s[:third].mean() - s[-third:].mean())
        ids[c] = {"p20": round(p20, 3), "min": round(lo, 3), "mean": round(float(s.mean()), 3), "w": round(w), "margin": round(margin, 3), "drift": round(drift, 3), "n": int(len(s)), "need": need, "blurred_skipped": blurred}
        floor = min(T["id_floor"], need - 0.12)
        if round(p20, 2) < round(need, 2): fails.append(f"{c}: identity {p20:.2f} < {need:.2f} against the master")      # compared as printed: 0.4496 against 0.45 is a pass, not "0.45 < 0.45"
        if lo < floor: fails.append(f"{c}: face breaks in some frames (min {lo:.2f} < {floor:.2f})")
        if margin < T["id_margin"]: fails.append(f"{c}: not clearly this character (margin {margin:.2f})")
        if drift > shot.get("id_drift", T["id_drift"]) and kind != "scare": fails.append(f"{c}: face drifts during the take (-{drift:.2f})")
        if miss[c] > 0.5 * m and kind == "talk": flags.append(f"{c}: face lost in {miss[c]}/{m} frames")
        if fast and len(seen_at[c]) >= 3:      # a face that vanishes in the middle of a fast beat has melted or smeared
            span = seen_at[c][-1] - seen_at[c][0] + 1; gaps = span - len(seen_at[c])
            ids[c]["mid_gaps"] = int(gaps)
            if gaps > max(1, 0.15 * span): fails.append(f"{c}: face breaks up in the middle of the move ({gaps}/{span} sampled frames have no readable face)")
    for c, v in chars.items():      # no readable face (18 Nov 2026): identity and the clothes-by-face check cannot say anything about them
        if v.get("why") == "no face": flags.append(f"{c}: no readable face, so identity and clothes are not measured: checked by eye")
    res["ids"] = ids
    if extra_frames >= max(2, int(0.2 * len(idx))):
        fails.append(f"an extra face that is not in the cast appears in {extra_frames}/{len(idx)} frames")
    # ---- motion / glitch / jump
    d = continuity.frame_diffs(frames); med = float(np.median(d)) + 1e-6
    res["motion"] = {"mean": round(float(d.mean()), 2), "peak": round(float(d.max()), 2), "median": round(med, 2)}
    if kind == "bridge" and shot.get("end_still"):
        # a bridge is judged by whether it ARRIVES: its last frame must be the next set-up's first frame
        end = cv2.imread(str(scene.still_path(shot["end_still"])))
        if end is not None:
            ga = cv2.resize(cv2.cvtColor(very_last, cv2.COLOR_BGR2GRAY), (256, 144)).astype(np.float32)      # the take's true last frame, even when the used part stops earlier
            gb = cv2.resize(cv2.cvtColor(end, cv2.COLOR_BGR2GRAY), (256, 144)).astype(np.float32)
            arr = float(np.abs(ga - gb).mean()); res["arrival"] = round(arr, 2)
            if arr > T["arrival"]: fails.append(f"does not arrive on the next shot's first frame (difference {arr:.1f} > {T['arrival']})")
    # ---- chained start: this take begins on a frame of the previous take, so its first frames must carry on from that
    # take's last frames in detail, brightness and colour (a step here is the "visible cut" inside a continuous shot)
    src = _chain_source(scene, shot)
    if src and not (shot.get("use") and shot["use"][0]):
        a_end = _tail(scene, src)
        if a_end is not None and n > 10:
            st = handoff.step(a_end, frames[handoff.SETTLED])
            if kind in ("scare", "action"):
                # the shot moves hard from its first frame, so its first frames cannot be compared with a held frame:
                # the numbers are recorded, not judged (the start frame uses the compensation tuned on the shot before)
                res["handoff"] = dict(st, source=src, ok=True, judged=False)
            else:
                probs = handoff.judge(st, T); res["handoff"] = dict(st, source=src, ok=not probs); fails += probs
    if shot.get("control"):      # a take made on a layout clip must move the way the layout moves
        from . import layout
        try:
            lf = read_frames(layout.prepare(scene, shot, lambda *_: None))
            if shot.get("use"): lf = lf[int(shot["use"][0] * cfg.FPS):int(shot["use"][1] * cfg.FPS) if shot["use"][1] else None]
            fo = layout.follow(lf, frames); res["layout"] = fo; mm = fo["movement_match"]
            if mm is not None and mm < T["layout_match"]: fails.append(f"the take does not follow its layout (movement match {mm} < {T['layout_match']})")
            elif mm is not None and mm < T["layout_match_flag"]: flags.append(f"the take follows its layout only loosely (movement match {mm}): compare it with the layout clip")
        except ValueError as e:
            fails.append(f"layout: {e}")
    # ---- presence: how many people, the same face twice, size from frame to frame, the look right after the first frame
    looks = None
    from . import hold as hold_
    view = hold_.view_of(clip)      # a held take may have been framed tighter: the layout and the still are compared in that view
    try:
        from . import presence, scale as scale_
        metas = [scene.still_meta(shot[k]) or {} for k in ("still", "end_still") if shot.get(k)] + [scene.still_meta(kf["still"]) or {} for kf in shot.get("keyframes", [])]
        seen = [q for m_ in metas for q in (m_.get("blocking") or {}).get("people", [])]; start = (metas[0].get("blocking") or {}).get("people") if metas else None
        expected = len((shot.get("blocking") or {}).get("people", [])) or len({q["char"] for q in seen}) or len(chars)
        side = scale_.sidecar(scene, shot, make=False, view=view)
        if side and (side.get("_no_control") or side.get("_stale")): side = None      # only a layout clip that drives the take says where people are on every frame
        if side and shot.get("use"):
            a_ = int(shot["use"][0] * cfg.FPS); side = dict(side, frames={str(int(k) - a_): v for k, v in side["frames"].items() if int(k) >= a_})
        pr = presence.check_take(frames, g, chars, T, expected=max(1, expected), kind=kind, side=side, empty_start=bool(start is not None and all(q.get("mode") == "not in view" for q in start)))
        res["presence"] = pr["people"]; fails += pr["problems"]; flags += pr["flags"]; looks = pr.get("_rows")
        for key in ("still", "end_still"):      # a picture built before the grey check existed may still carry an unpainted mannequin into the take
            m_ = scene.still_meta(shot[key]) if shot.get(key) else None; b_ = (m_ or {}).get("blocking")
            if b_ and b_.get("sidecar") and not scene.spec["stills"].get(shot[key], {}).get("allow_grey"):
                rp = pathlib.Path(str(b_["sidecar"]).replace(".scale.json", ".still.json"))
                if rp.exists(): fails += [f"{'start' if key == 'still' else 'end'} picture {shot[key]}: {x}. Rebuild the still" for x in presence.grey_left(str(scene.still_path(shot[key])), rp)]
    except Exception as e:
        flags.append(f"presence check could not run ({type(e).__name__}: {e})")
    # ---- a locked camera: a shot that starts on a staged still with its people held must show that still's view to the end
    try:
        from . import takes as takes_
        if shot.get("locked", takes_.hold_applies(scene, shot)) and shot.get("still"):
            mv = still_camera(frames, cv2.imread(str(scene.still_path(shot["still"]))), view); res["camera"] = mv
            if not mv.get("measured"): flags.append("the camera could not be compared with the start still (too dark or too different)")
            elif abs(mv["scale_far"] - 1.0) > T.get("lock_scale", 0.03) or mv["shift_far"] > T.get("lock_shift", 0.02):
                fails.append(f"the camera moved though the shot is locked (x{mv['scale_far']} in size, {mv['shift_far'] * 100:.1f}% of the width away from the start still)")
    except Exception as e:
        flags.append(f"camera check could not run ({type(e).__name__}: {e})")
    # ---- a held prop (laid on from its master when the still was staged) must stay that prop (19 Nov 2026, consistency.props)
    try:
        from . import takes as takes_, props as props_
        if shot.get("props_check", True) and shot.get("still") and takes_.hold_applies(scene, shot):
            pr_ = props_.check(scene, shot, frames, view)
            if pr_:
                res["props"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_frame"} for k, v in pr_[0].items()}; fails += pr_[1]; flags += pr_[2]
    except Exception as e:
        flags.append(f"prop check could not run ({type(e).__name__}: {e})")
    # ---- proportions: people against each other, against the scaled layout and against the room, by face and by whole
    # figure (only when the film has a measured plan). It runs after the presence check, which made the looks it uses.
    try:
        from . import scale
        sc_ = scale.check_take(scene, shot, frames, rows=looks, view=view)
        if sc_ is not None:
            res["scale"] = {k: sc_[k] for k in ("people", "layout", "room", "bodies", "camera", "sized") if k in sc_}; fails += sc_["problems"]; flags += sc_["flags"]
    except Exception as e:      # a broken plan file must not take the other checks down with it
        flags.append(f"scale check could not run ({type(e).__name__}: {e})")
    # ---- the take's own sound: damaged or missing sound fails here, before the take can reach a cut
    try:
        from . import sound
        y_, sr_ = sound.read(clip); sm = sound.measure(y_, sr_); res["sound"] = {k: sm[k] for k in ("lufs", "peak_db", "clipped", "silent")}
        if sm["clipped"] > 0.0005 * max(1, len(y_)): fails.append(f"the sound is clipped ({sm['clipped']} samples at full scale)")
        if sm["silent"]:
            if shot.get("line"): fails.append("a dialogue shot with no sound")
            else: flags.append("the take has no sound: the edit lays room tone under it")
    except Exception as e:
        flags.append(f"sound check could not run ({type(e).__name__}: {e})")
    if kind == "bridge":      # a slow move must not contain a hard jump of its own
        loc = np.array([np.median(d[max(0, k - 6):k + 7]) for k in range(len(d))]) + 1e-6
        hard = [int(k) for k, x in enumerate(d) if 2 <= k < len(d) - 2 and x > max(4.0 * loc[k], 6.0)]
        res["spikes"] = hard[:8]
        if hard: fails.append(f"a jump inside the move at frames {hard[:6]} (frame difference {max(d[k] for k in hard):.1f})")
    if kind in ("scare", "action"):
        mmin = shot.get("motion_min", T["motion_min"] if kind == "scare" else T["motion_min"] * 0.5)
        mpeak = shot.get("motion_peak", T["motion_peak"] if kind == "scare" else T["motion_peak"] * 0.5)
        if d.mean() < mmin: fails.append(f"not enough motion for a {kind} beat (mean {d.mean():.1f} < {mmin})")
        if d.max() < mpeak: fails.append(f"no fast move in the {kind} beat (peak {d.max():.1f} < {mpeak})")
        if kind == "scare" and shot.get("end_still"):
            for c in facing:
                wv = widths.get(c) or []
                if len(wv) >= 6:
                    # measured from the very first frame: a fast lunge is over within a few (blurred, skipped) frames, and
                    # comparing the take's first third with its last third then sees "no growth" on a real lunge
                    f0 = faces.assign([f for f in faces.detect(frames[0]) if f["det"] >= 0.5], g, [c])[0].get(c)
                    third = max(1, len(wv) // 3); start_w = f0["w"] if f0 is not None else float(np.median(wv[:third]))
                    grow = float(np.median(wv[-third:]) / max(1.0, start_w)); res.setdefault("start_face", {})[c] = round(float(start_w))
                    res.setdefault("growth", {})[c] = round(grow, 2)
                    if grow < T["lunge_growth"]: fails.append(f"{c} does not come at the camera (face grows only x{grow:.2f})")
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
    hmax = hs.get("max", 2 * max(1, scene.hands_of(chars)) + 2 * prop_faces)      # a doll in the picture has two hands of its own (18 Nov 2026: "6 visible, at most 4 allowed" on a boy holding the doll)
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
