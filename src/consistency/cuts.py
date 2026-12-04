"""Cuts: measure every join in a scene, classify it, and make the ones that should be invisible invisible.

Why: the first test cut jumped from a woman crouching with her back to us straight to her bloody face. Each shot was
fine; the JOIN was wrong, and nothing looked at joins.

How shots are joined without a visible cut
  continuous  shot B starts on shot A's last frame ("still": "frame:A:last"). The two takes are one continuous shot;
              the edit trims A to that exact frame and starts B one frame in, so no frame repeats and nothing jumps.
  bridge      a shot whose start is A's last frame and whose END is the next set-up's first frame (end_still). LTX
              plays the move between them (she rises and turns; the camera pushes in), so the next shot also joins
              continuously.
  match       framing differs a little: the edit searches the last/first half second of both takes for the pair of
              frames that differ least and where both are moving (cut on action), and can add a short morph.
  cut         a real change of set-up (cutaway, reverse angle). Nothing to hide, but if the same character is in both
              shots the reviewer must confirm the action carries across.
The scene sheet shows a strip for every join and the review needs "continuity" confirmed for every shot.

usage: python -m consistency.cuts <film> <SCENE>              -> prints the join report and writes qc/cuts.json
       python -m consistency.cuts <film> <SCENE> judge        -> policy verdict for every join
       python -m consistency.cuts <film> <SCENE> final <tag>  -> audit the finished edit final/<SCENE>_<tag>_1080p.mp4
"""
import json, pathlib, sys
import numpy as np, cv2
from . import cfg, continuity, faces
from .scene import Scene
from .shotqc import read_frames


def order(scene, edit=None):
    ed = dict(scene.spec.get("edit", {}), **scene.spec.get("edits", {}).get(edit, {})) if edit else scene.spec.get("edit", {})
    return [o for o in (ed.get("order") or [s["id"] for s in scene.shots]) if isinstance(o, str)]


def all_orders(scene):
    """Every edit of the scene: the main one plus the named alternates. -> {name: [shot ids]}"""
    return {"main": order(scene), **{k: order(scene, k) for k in scene.spec.get("edits", {})}}


def chained_from(scene, shot):
    """-> id of the shot whose last frame this shot starts on, or None (read from the scene file, so it works before
    anything is rendered)."""
    for r in scene.spec.get("stills", {}).get(shot.get("still", ""), {}).get("refs", []):
        if r.startswith("frame:") and r.endswith(":last"):
            return r.split(":")[1]
    return None


def bridged(scene, a_shot, b_shot):
    """True when A ends on the very still that B starts from (A is a bridge into B's set-up)."""
    return bool(a_shot.get("end_still")) and a_shot.get("end_still") == b_shot.get("still")


def used(scene, shot_id):
    """Frames of the accepted take that the edit will show (the shot's "use" window)."""
    take, rec = scene.accepted(shot_id)
    if take is None:
        return None
    fr = read_frames(take); u = scene.shot(shot_id).get("use")
    if u:
        fr = fr[int(u[0] * cfg.FPS):int(u[1] * cfg.FPS) if u[1] else None]
    return fr


def handoff_index(scene, shot_id, n_used):
    """Index, within a shot's used frames, of the frame the next chained shot starts on (the same frame `frame:SHOT:last`
    cuts out). The edit shows A up to and including this frame and B from its frame 1."""
    sh = scene.shot(shot_id); use = sh.get("use")
    return n_used - 1 if (use and use[1] and int(use[1] * cfg.FPS) < sh["frames"]) else n_used - 2


def _g(f):
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (256, 144)).astype(np.float32)


def join_points(scene, a_id, b_id, A, B, window=0.5):
    """Where to leave A and enter B. Chained shots: A's exact source frame and B's second frame. Otherwise search the
    last/first `window` seconds for the least different pair, preferring frames where both shots are moving."""
    b = scene.shot(b_id)
    if chained_from(scene, b) == a_id:
        return handoff_index(scene, a_id, len(A)), 1, "continuous"      # the exact frame B was started on
    n = max(2, int(window * cfg.FPS)); best = None
    ga = [_g(f) for f in A[-n:]]; gb = [_g(f) for f in B[:n]]
    for i in range(1, len(ga)):
        for j in range(len(gb) - 1):
            d = float(np.abs(ga[i] - gb[j]).mean())
            mo = float(np.abs(ga[i] - ga[i - 1]).mean() + np.abs(gb[j + 1] - gb[j]).mean())
            score = d - 0.6 * min(mo, 8.0)      # a cut inside movement hides better than one between two held frames
            if best is None or score < best[0]:
                best = (score, len(A) - n + i, j, d)
    return best[1], best[2], "search"


def measure(scene, a_id, b_id, A=None, B=None):
    A = A if A is not None else used(scene, a_id); B = B if B is not None else used(scene, b_id)
    if A is None or B is None:
        return {"a": a_id, "b": b_id, "class": "missing"}
    ia, ib, how = join_points(scene, a_id, b_id, A, B)
    fa, fb = A[ia], B[ib]; diff = float(np.abs(_g(fa) - _g(fb)).mean())
    within = float(np.median(continuity.frame_diffs(A[-13:]))) if len(A) > 13 else 1.0
    bg = continuity.background_dist(continuity.background_sig(fa), continuity.background_sig(fb))
    ca, cb = scene.shot_chars(scene.shot(a_id)), scene.shot_chars(scene.shot(b_id)); common = sorted(set(ca) & set(cb))
    g = scene.bible.gallery(); jumps = {}
    for c in common:
        if ca[c].get("why") == "no face" or cb[c].get("why") == "no face": jumps[c] = {"no_face": True}; continue      # no readable face (18 Nov 2026): nothing to compare by face; the join is judged by the rest and by eye
        qa, _ = faces.assign(faces.detect(fa), g, [c]); qb, _ = faces.assign(faces.detect(fb), g, [c])
        if qa[c] is not None and qb[c] is not None and min(qa[c]["sim"], qb[c]["sim"]) > 0.3:
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = qa[c]["box"], qb[c]["box"]
            jumps[c] = {"scale": round((bx1 - bx0) / max(1.0, ax1 - ax0), 2), "shift": round(float(np.hypot((ax0 + ax1 - bx0 - bx1) / 2, (ay0 + ay1 - by0 - by1) / 2)) / fa.shape[1], 3)}
        else:
            jumps[c] = {"face_a": qa[c] is not None, "face_b": qb[c] is not None}
    chained = how == "continuous"
    if chained and diff <= max(6.0, 4 * within): cls = "continuous"
    elif chained: cls = "continuous-but-shifted"
    elif diff < 10: cls = "match"
    elif any("scale" in j and 0.8 <= j["scale"] <= 1.25 and j["shift"] < 0.12 for j in jumps.values()): cls = "jump"
    else: cls = "cut"
    warn = []
    if cls == "jump":
        warn.append("same framing, different pose: this reads as a jump cut. Chain the shot, add a bridge, or change the angle by 30 degrees or more")
    if cls == "continuous-but-shifted":
        warn.append(f"the chained start differs from the previous shot's last frame (difference {diff:.1f}); check for a visible bump")
    if cls == "cut" and common:
        flip = [c for c in common if ca[c].get("face", True) != cb[c].get("face", True) or ("face_a" in jumps.get(c, {}) and jumps[c]["face_a"] != jumps[c]["face_b"])]
        warn.append(f"{', '.join(common)} is in both shots and the second does not start where the first ends"
                    + (" (back view to face or the reverse)" if flip else "") + ": confirm the action in between is shown, or add a bridge shot")
    return {"a": a_id, "b": b_id, "class": cls, "a_frame": int(ia), "b_frame": int(ib), "difference": round(diff, 2), "motion_before": round(within, 2),
            "background": None if bg is None else round(bg, 3), "characters": jumps, "warn": warn}


def report(scene, log=print):
    pairs = []
    for ids in all_orders(scene).values():      # every join of every edit, measured once
        pairs += [p for p in zip(ids, ids[1:]) if p not in pairs]
    cache = {i: used(scene, i) for i in {x for p in pairs for x in p}}; rows = []
    for a, b in pairs:
        r = measure(scene, a, b, cache[a], cache[b]); rows.append(r)
        log(f"[cut] {a} > {b}: {r['class']}" + (f" (difference {r['difference']}, frames {r['a_frame']}>{r['b_frame']})" if "difference" in r else "") + "".join(f"\n      ! {w}" for w in r.get("warn", [])))
    (scene.D / "qc" / "cuts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return rows


# ---------------------------------------------------------------- cut judgment (the policy)
SIZES = ["extreme_wide", "wide", "full", "cowboy", "medium", "medium_close", "close", "extreme_close", "insert"]
POLICY = """Cut policy (what a join may be):
  OK    continuous      B starts on A's last frame: no cut exists.
  OK    character cut   B shows different people than A (a cutaway, a reaction).
  OK    big cut         same people, but the angle changes by 30 degrees or more OR the shot size changes by two steps or
                        more, AND the person is in the same state on both sides (pose, facing, props).
  BAD   jump cut        same people, about the same framing, not continuous: a head-spin. Fix: chain B to A.
  BAD   skipped action  same people, and A's end state is not B's start state (crouching with her back to us -> standing
                        facing us). Fix: add a bridge shot that plays the action, or chain.
  BAD   contact cut     the characters are in physical contact (a fight, an embrace, a grab) and the join is not
                        continuous. Fix: chain; a cut is allowed only once they are separated.
"""


def _visible(scene, shot):
    return {c for c in scene.shot_chars(shot)}


def judge(scene, measured=None):
    """Judge every join of the scene's edit order against the policy. Works from the scene file alone (before any render)
    and uses the measured cut report when it exists. -> list of {a, b, verdict: ok|bad, type, why, fix: [...]}.

    Shot fields it reads (all optional, written by whoever authors the scene, usually Claude):
      setup      a name for the camera set-up; shots with the same setup have the same angle and size
      shot_size  one of SIZES;  angle  degrees around the subject (0 front, 90 profile, 180 behind)
      state_in / state_out   a few words on pose, facing and props at the first / last frame
      contact    true or a list of character pairs who touch during the shot;  separated_at_end  true when they part
    """
    out = []; meas = {(r["a"], r["b"]): r for r in (measured or [])}
    blacks = set(); pairs = []
    for name in ["main"] + list(scene.spec.get("edits", {})):
        ed = dict(scene.spec.get("edit", {}), **scene.spec.get("edits", {}).get(name, {})) if name != "main" else scene.spec.get("edit", {})
        seq = ed.get("order") or [s["id"] for s in scene.shots]
        for x, y in zip(seq, seq[1:]):
            if isinstance(x, str) and isinstance(y, dict): blacks.add(x)      # a black / title after x: a hard scene break
        ids = [o for o in seq if isinstance(o, str)]
        pairs += [(a, b, name) for a, b in zip(ids, ids[1:])]      # every join of every edit, under that edit's name
    for a, b, edit_name in pairs:
        A, B = scene.shot(a), scene.shot(b); va, vb = _visible(scene, A), _visible(scene, B); common = va & vb
        m = meas.get((a, b), {}); j = {"a": a, "b": b, "edit": edit_name, "common_characters": sorted(common), "measured": m.get("class")}
        chained = chained_from(scene, B) == a
        contact = bool(A.get("contact") or B.get("contact")) and not A.get("separated_at_end")
        if chained:
            j.update(verdict="ok", type="continuous", why="B starts on A's last frame")
            if m.get("class") == "continuous-but-shifted":
                j.update(verdict="bad", type="bumpy join", why=f"chained, but the frames differ by {m.get('difference')}", fix=["re-render B (its first frame must equal A's last frame)"])
        elif bridged(scene, A, B):
            j.update(verdict="ok", type="continuous (bridge)", why="A ends on the frame B starts from")
            if m.get("class") in ("cut", "jump"):
                j.update(verdict="bad", type="bumpy join", why=f"A should end on B's first frame but they differ by {m.get('difference')}", fix=["re-render A with end_strength 1.0, or trim with match_cuts"])
        elif a in blacks:
            j.update(verdict="ok", type="scene break", why="a black or title separates them")
        elif not common:
            j.update(verdict="ok", type="character cut", why=f"A shows {sorted(va) or 'no one'}, B shows {sorted(vb) or 'no one'}")
        else:
            why = []; fix = []; typ = None
            if contact:
                typ = "contact cut"; why.append(f"{sorted(common)} are in physical contact and the join is not continuous")
                fix.append({"op": "chain", "shot": b, "after": a, "note": "make B start on A's last frame; cut only after they separate"})
            so, si = (A.get("state_out") or "").strip().lower(), (B.get("state_in") or "").strip().lower()
            flip = [c for c in common if scene.shot_chars(A)[c].get("face", True) != scene.shot_chars(B)[c].get("face", True)]
            if typ is None and so and si and so != si:
                typ = "skipped action"; why.append(f"A ends '{A.get('state_out')}', B starts '{B.get('state_in')}'")
            if typ is None and flip and not (so and si and so == si):
                typ = "skipped action"; why.append(f"{flip} goes from {'back view to face' if not scene.shot_chars(A)[flip[0]].get('face', True) else 'face to back view'} with nothing in between")
            if typ == "skipped action":
                fix.append({"op": "bridge", "after": a, "before": b, "note": "add a shot that starts on A's last frame and ends on B's first frame, and plays the action in between"})
            same_setup = A.get("setup") and A.get("setup") == B.get("setup")
            ds = abs(SIZES.index(A["shot_size"]) - SIZES.index(B["shot_size"])) if A.get("shot_size") in SIZES and B.get("shot_size") in SIZES else None
            da = abs(((float(A["angle"]) - float(B["angle"]) + 180) % 360) - 180) if "angle" in A and "angle" in B else None
            small = same_setup or m.get("class") == "jump" or (ds is not None and da is not None and ds < 2 and da < 30)
            if typ is None and small:
                typ = "jump cut"; why.append("same people in about the same framing, not continuous" + (f" (size steps {ds}, angle change {da:.0f})" if ds is not None and da is not None else ""))
                fix.append({"op": "chain", "shot": b, "after": a, "note": "start B on A's last frame"})
                fix.append({"op": "reframe", "shot": b, "note": "or change B's angle by 30 degrees or more, or its size by two steps (use 3D Angle for the new still)"})
            if typ is None:
                known = ds is not None or da is not None or (so and si)
                j.update(verdict="ok" if known else "check", type="big cut" if known else "undeclared cut",
                         why=("angle or size changes enough and the state carries across" if known else
                              f"{sorted(common)} is in both shots; declare state_out / state_in, shot_size and angle so this can be judged, or look at the join strip"))
            else:
                j.update(verdict="bad", type=typ, why="; ".join(why), fix=fix)
        out.append(j)
    return out


def add_bridge(scene_path, after, before, prompt, frames=97, shot_id=None):
    """Insert a bridge shot between two shots in a scene file: starts on `after`'s last frame, ends on `before`'s first
    frame, and plays the action described in `prompt`. -> the new shot id."""
    p = pathlib.Path(scene_path); spec = json.loads(p.read_text()); shots = spec["shots"]; ids = [s["id"] for s in shots]
    B = shots[ids.index(before)]; sid = shot_id or f"{after}_to_{before}"
    start = f"{sid}_START"; spec["stills"][start] = {"refs": [f"frame:{after}:last"], "use_ref_as_is": True, "prompt": "", "chars": dict(spec["stills"].get(shots[ids.index(after)].get("still", ""), {}).get("chars", {})),
                                                   "hands": {"max": 4, "expected": False}, "id_min": 0.35, "why": "a video frame from the previous take"}
    new = {"id": sid, "kind": "bridge", "still": start, "end_still": B["still"], "frames": int(frames), "prompt": prompt,
           "chars": {c: {"face": True, "must_face": False} for c in spec["stills"].get(B["still"], {}).get("chars", {})}, "id_min": 0.4, "why": "a move between two set-ups"}
    shots.insert(ids.index(before), new)
    ed = spec.setdefault("edit", {}); od = ed.get("order")
    if od:
        od.insert(od.index(before), sid)
    ed.setdefault("match_cuts", []).append(f"{sid}>{before}")
    p.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    return sid


def chain_shot(scene_path, shot, after):
    """Make `shot` start on `after`'s last frame (one continuous shot across the join)."""
    p = pathlib.Path(scene_path); spec = json.loads(p.read_text()); S = next(s for s in spec["shots"] if s["id"] == shot)
    name = f"{shot}_START"; old = spec["stills"].get(S.get("still", ""), {})
    spec["stills"][name] = {"refs": [f"frame:{after}:last"], "use_ref_as_is": True, "prompt": "", "chars": dict(old.get("chars", {})), "hands": dict(old.get("hands", {"max": 4, "expected": False})),
                            "id_min": min(0.45, old.get("id_min", 0.45)), "why": "a video frame from the previous take"}
    S["still"] = name; p.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    return name


def morph_frames(fa, fb, k):
    """k in-between frames for a match cut: flow-warped cross-blend (the two frames must already be similar)."""
    ga, gb = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 31, 4, 7, 1.5, 0); back = cv2.calcOpticalFlowFarneback(gb, ga, None, 0.5, 4, 31, 4, 7, 1.5, 0)
    h, w = ga.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); out = []
    for i in range(1, k + 1):
        t = i / (k + 1)
        wa = cv2.remap(fa, xx - t * flow[..., 0], yy - t * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(fb, xx - (1 - t) * back[..., 0], yy - (1 - t) * back[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(wa, 1 - t, wb, t, 0))
    return out


# ---------------------------------------------------------------- the finished file: is each join really invisible?
def _pipe(video, vf, w, h, pix):
    import subprocess
    raw = subprocess.run([cfg.FF, "-v", "error", "-i", str(video), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True).stdout
    per = w * h * (3 if pix == "yuv444p" else 1)
    return np.frombuffer(raw[:len(raw) // per * per], np.uint8).reshape(-1, (3 if pix == "yuv444p" else 1), h, w)


def audit_final(video, edl, log=print, T=None):
    """Measure every join in a FINISHED edit, on the pixels and sound that will actually be watched.

    The first join check compared two shrunken frames of the raw takes and passed a join that a person saw at once:
    the edit step had repeated a frame, the new take was softer, and the sound switched. So this looks at the file:
      repeat    a frame identical to the one before it (a 1-frame freeze) anywhere outside black
      jump      the frame-to-frame change AT the join against the changes around it
      detail    fine detail just before against just after (a softer or sharper take reads as a pop)
      tone      brightness and colour just before against just after
      sound     level just before against just after
    Detail and tone are also measured at two places inside the neighbouring takes; a join is only blamed for a step
    that is clearly bigger than what the shots do on their own.
    -> {"ok", "repeats": [...], "joins": [{a, b, kind, frame, ..., "problems": [...], "notes": [...]}]}"""
    import io, subprocess, soundfile as sf
    T = T or cfg.T; fps = cfg.FPS
    lo = _pipe(video, "scale=240:135:flags=area", 240, 135, "gray")[:, 0].astype(np.float32)
    d = np.abs(lo[1:] - lo[:-1]).mean(axis=(1, 2)); d = np.concatenate([[0.0], d])      # d[i] = change from frame i-1 to i
    n = len(lo); black = np.zeros(n, bool); marks = []
    for k, e in enumerate(edl):
        f = int(round(e["t"] * fps))
        if e["k"] == "black":
            black[max(0, f - 1):min(n, f + int(round(e["d"] * fps)) + 1)] = True
        elif k and edl[k - 1]["k"] != "black":
            prev = edl[k - 1]; kind = e.get("join_in") or ("match" if "morph" in (e["k"], prev["k"]) else "cut")
            marks.append({"a": prev.get("c", prev["k"]), "b": e.get("c", e["k"]), "kind": kind, "frame": f, "time": round(e["t"], 3)})
    bright = lo.mean(axis=(1, 2))
    repeats = [int(i) for i in range(2, n) if d[i] < 0.05 and not black[i] and bright[i] > 1.5 and np.median(d[max(1, i - 8):i + 9]) > 0.2]
    res = {"file": str(video), "frames": int(n), "repeats": repeats, "joins": []}
    probs_all = [f"frame {i} repeats the frame before it (a 1-frame freeze at {i / fps:.2f}s)" for i in repeats[:12]]
    wins = [(max(0, m["frame"] - 13), min(n - 1, m["frame"] + 12)) for m in marks]
    hi = {}
    if wins:
        sel = "+".join(f"between(n\\,{a}\\,{b})" for a, b in wins)
        fr = _pipe(video, f"select='{sel}',scale=960:540:flags=area", 960, 540, "yuv444p")
        hi = dict(zip(sorted({i for a, b in wins for i in range(a, b + 1)}), fr))      # overlapping windows come out once, in order
    raw = subprocess.run([cfg.FF, "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", "-"], capture_output=True).stdout
    au = sf.read(io.BytesIO(raw))[0] if raw else np.zeros(1)

    def lapv(i): return float(cv2.Laplacian(hi[i][0], cv2.CV_64F).var())
    def halves(c, what):      # ratio (or difference) of the 4 frames from c on against the 4 frames before c
        A = [i for i in range(c - 4, c) if i in hi]; B = [i for i in range(c, c + 4) if i in hi]
        if len(A) < 3 or len(B) < 3: return None
        if what == "sharp": return float(np.median([lapv(i) for i in B]) / max(1e-6, np.median([lapv(i) for i in A])))
        ch = {"luma": 0, "cb": 1, "cr": 2}[what]
        a_, b_ = float(np.mean([hi[i][ch].mean() for i in A])), float(np.mean([hi[i][ch].mean() for i in B]))
        return (b_ / max(a_, 1e-6)) if what == "luma" else (b_ - a_)
    def rms(t0, t1):
        seg = au[max(0, int(t0 * 16000)):max(0, int(t1 * 16000))]
        return float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-7)) if len(seg) else -140.0

    for m in marks:
        f = m["frame"]; probs, notes = [], []
        if f < 14 or f > n - 14:
            res["joins"].append(dict(m, problems=[], notes=["too close to the start or end to measure"])); continue
        around = np.concatenate([d[f - 8:f], d[f + 1:f + 9]]); base = float(np.median(around)); stepv = float(d[f])
        m.update(step=round(stepv, 2), around=round(base, 2), ratio=round(stepv / max(base, 0.15), 2))
        for what in ("sharp", "luma", "cb", "cr"):
            v = halves(f, what); c = [halves(f - 8, what), halves(f + 5, what)]
            m[what] = None if v is None else round(v, 3); m[what + "_inside"] = [None if x is None else round(x, 3) for x in c]
        m["sound_db"] = round(rms(m["time"], m["time"] + 0.25) - rms(m["time"] - 0.25, m["time"]), 1)
        if m["kind"] in ("continuous", "match"):      # these are meant to be invisible
            if m["ratio"] > T["join_ratio"]:
                probs.append(f"the picture jumps at the join: change {stepv:.2f} against {base:.2f} around it (x{m['ratio']:.1f})")
            elif m["ratio"] > 0.75 * T["join_ratio"]:
                notes.append(f"a small bump at the join (x{m['ratio']:.1f} of the motion around it)")
            if m["sharp"] is not None:
                own = max([abs(np.log(x)) for x in m["sharp_inside"] if x] or [0.0]); st = abs(np.log(m["sharp"]))
                if st > np.log(1 + T["join_sharp"]) and st > 2 * own:
                    probs.append(f"detail changes across the join: x{m['sharp']:.2f} (the shots themselves vary by x{np.exp(own):.2f})")
            if m["luma"] is not None:
                own = max([abs(x - 1) for x in m["luma_inside"] if x] or [0.0])
                if abs(m["luma"] - 1) > T["join_luma"] and abs(m["luma"] - 1) > 2 * own:
                    probs.append(f"brightness changes across the join: x{m['luma']:.3f}")
            for ch in ("cb", "cr"):
                if m[ch] is not None:
                    own = max([abs(x) for x in m[ch + "_inside"] if x is not None] or [0.0])
                    if abs(m[ch]) > T["join_chroma"] and abs(m[ch]) > 2 * own:
                        probs.append(f"colour changes across the join ({ch} {m[ch]:+.1f} levels)")
            if abs(m["sound_db"]) > T["join_sound_db"]:
                notes.append(f"the sound level changes by {m['sound_db']:+.1f} dB across the join: listen to it")
        m["problems"] = probs; m["notes"] = notes; res["joins"].append(m); probs_all += [f"{m['a']} > {m['b']}: {p}" for p in probs]
        log(f"[join] {m['a']} > {m['b']} ({m['kind']}) frame {f}: jump x{m['ratio']} detail x{m.get('sharp')} brightness x{m.get('luma')} sound {m['sound_db']:+.1f} dB" + "".join(f"\n      ! {p}" for p in probs) + "".join(f"\n      . {x}" for x in notes))
    res["problems"] = probs_all; res["ok"] = not probs_all
    for r in repeats[:12]:
        log(f"[join] ! frame {r} repeats the frame before it ({r / fps:.2f}s)")
    log(f"[join] finished file: {'every join is clean' if res['ok'] else str(len(probs_all)) + ' problem(s)'}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    sc = Scene(a[0], a[1])
    if len(a) > 3 and a[2] == "final":      # audit a finished edit: cuts <film> <SCENE> final <tag>
        w = sc.D / "final" / f"work_{a[3]}"; v = sc.D / "final" / f"{sc.id}_{a[3]}_1080p.mp4"
        r = audit_final(v, json.loads((w / "edl.json").read_text())); (w / "joins.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print("JSON:" + json.dumps({"ok": r["ok"], "problems": r["problems"]}, ensure_ascii=False)); sys.exit(0 if r["ok"] else 3)
    elif len(a) > 2 and a[2] == "judge":      # policy verdicts from the scene file (+ measurements when takes exist)
        cp = sc.D / "qc" / "cuts.json"
        print(json.dumps(judge(sc, json.loads(cp.read_text()) if cp.exists() else None), ensure_ascii=False, indent=1))
    else:
        report(sc)
