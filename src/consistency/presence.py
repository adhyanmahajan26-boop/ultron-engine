"""Presence: who is in the picture, how big, and whether anything is left that should not be there.

Checks that came out of the first full cut of Flat 1104 (17 Nov 2026), where a take passed every existing check and
still showed: the same woman twice, a grey mannequin sitting on a bed, a head that pops in huge on the first frame, a
child who is large on one frame and tiny half a second later. Identity checks cannot see these: they ask "is this face
the right person", never "how many people are there" or "is this person the size they were a moment ago".

  people(frame)                 person-shaped areas of a picture, from a segmentation matte (no person detector needed)
  check_take(...)               too many people, the same face twice, size jumps, a pop on the first frames, a change of
                                look right after the first frame
  grey_left(still, report)      a grey mannequin or door from a blocking still that no edit painted
  anchor_problems(scene, shot)  a shot whose pictures put one person in two places (start + middle + end pictures)

The matte runs on the CPU (about 2.5 s a picture), so a take costs about half a minute. Every check is skipped, with
a flag, when it cannot run; none of them can crash a take check.
"""
import json, pathlib
import numpy as np, cv2
from . import compose, faces


def people(frame, min_h=0.09, min_area=0.0015):
    """Person-shaped areas of a picture. -> [{"box": [x0, y0, x1, y1], "area": px, "h": share of the frame height}]
    A segmentation matte marks whatever stands out from the room; areas that are plainly a flat rigid thing (an open
    door leaf, a bright window) are dropped by shape: a person is never a filled rectangle."""
    m = compose.matte(frame)
    if m is None:
        return None
    H, W = frame.shape[:2]; b = (m > 0.5).astype(np.uint8); b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b); out = []
    for k in range(1, n):
        x, y, w, h, a = [int(v) for v in st[k]]
        if h < min_h * H or a < min_area * W * H: continue
        cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        extent = a / float(w * h); solid = a / max(1.0, hull)
        if extent > 0.8 and solid > 0.92: continue      # a filled rectangle: a door leaf, a panel, a window
        out.append({"box": [x, y, x + w, y + h], "area": a, "h": round(h / H, 3), "extent": round(extent, 2), "solid": round(solid, 2)})
    # A hand or forearm that the matte cut loose from its body (an arm in deep shadow, only the hand lit) is not another
    # person: a small area right beside a far larger one belongs to it (18 Nov 2026: "4 people against 3" at one frame).
    m_ = 0.016 * W; keep = []
    for q in out:
        b = q["box"]; near = [o for o in out if o is not q and o["area"] >= 12 * q["area"] and b[0] - m_ <= o["box"][2] and b[2] + m_ >= o["box"][0] and b[1] <= o["box"][3] and b[3] >= o["box"][1]]
        if not near: keep.append(q)
    return sorted(keep, key=lambda q: q["box"][0])


def _look(frame):
    """Brightness and colour of a whole picture (Lab means of a small copy)."""
    lab = cv2.cvtColor(cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.reshape(-1, 3).mean(0)


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def check_take(frames, gallery, chars, T, expected=None, kind="beat", side=None, sample=8, empty_start=False):
    """frames: the used frames of a take. chars: the shot's cast {cid: {...}}. expected: how many people the shot has in
    view at most (default: the cast). side: the layout's projection file (dict) when the shot has one. empty_start:
    the start picture has nobody in it, so whatever stands out on the first frame is the room (an open door, a lamp)
    and is not counted as a person later either. -> {"people": {...}, "problems": [...], "flags": [...]}"""
    res = {"people": {}, "problems": [], "flags": []}; n = len(frames)
    if n < 9: return res
    expected = len(chars) if expected is None else int(expected); fast = kind in ("scare", "action", "bridge")
    # ---- a change of look right after the first frame (the start picture and the take disagree about the light)
    l0 = _look(frames[0]); l1 = np.median([_look(frames[i]) for i in range(4, min(n, 9))], 0); dL = float(l1[0] - l0[0]); dC = float(np.hypot(*(l1[1:] - l0[1:])))
    res["people"]["start_look"] = {"brightness_step": round(dL, 1), "colour_step": round(dC, 1)}
    if abs(dL) > T["start_pop_L"] or dC > T["start_pop_C"]:
        res["problems"].append(f"the picture changes look right after the first frame (brightness {dL:+.0f}, colour {dC:.0f} of 255): the take does not continue its start picture")
    # ---- people: how many, and how large from frame to frame
    idx = sorted(set([0, 2, 4] + [int(round(x)) for x in np.linspace(8, n - 2, sample)])); rows = {}
    for i in idx:
        p = people(frames[i])
        if p is None:
            res["flags"].append("people could not be counted (no segmentation network on this machine)"); return res
        rows[i] = p
    res["_rows"] = {i: list(v) for i, v in rows.items()}      # for the body size check (not written into the record)
    if empty_start:      # the room's own stand-out things, seen on the first frame, are not people on any frame
        room = [q["box"] for q in rows[idx[0]]]; res["people"]["room_things"] = len(room)
        rows = {i: [q for q in rows[i] if not any(_iou(q["box"], r) > 0.45 for r in room)] for i in idx}; res["_rows"] = {i: list(v) for i, v in rows.items()}
    over = [i for i in idx if len(rows[i]) > expected]
    res["people"]["count"] = {str(i): len(rows[i]) for i in idx}; res["people"]["expected_at_most"] = expected
    if len(over) >= 2 and len(over) >= 0.2 * len(idx):
        res["problems"].append(f"{max(len(rows[i]) for i in over)} people in the picture at frames {over[:6]} but the shot has {expected}: someone appears twice or an extra person was drawn")
    elif over:
        res["flags"].append(f"more people than the shot has at frame {over[0]} ({len(rows[over[0]])} against {expected}): look at it")
    # ---- the same face twice in one frame
    twice = {}
    for i in idx:
        fs = [f for f in faces.detect(frames[i]) if f["det"] >= 0.6 and f["w"] >= T["small_px"]]; best = {}
        for f in fs:
            sims = {c: float(f["emb"] @ gallery.mean[c]) for c in chars if c in gallery.mean}
            if not sims: continue
            c = max(sims, key=sims.get); rest = max([v for k, v in sims.items() if k != c] or [-1.0])
            if sims[c] >= T["twin_sim"] and sims[c] - rest >= 0.08: best.setdefault(c, []).append(i)
        for c, v in best.items():
            if len(v) >= 2: twice.setdefault(c, []).append(i)
    for c, v in twice.items():
        if len(v) >= 2: res["problems"].append(f"{c}'s face is in the picture twice at frames {v[:6]}")
    for c, v in chars.items():      # no readable face (18 Nov 2026): this check cannot see them twice; the count of people above still can
        if isinstance(v, dict) and v.get("why") == "no face": res["flags"].append(f"{c}: no readable face, so the same-face-twice check cannot see {c} twice (the count of people still applies): checked by eye")
    # ---- size: the tallest person area, frame to frame. A real approach is smooth; a head that pops in is not.
    if not fast:
        tall = {i: max([q["h"] for q in rows[i]] or [0.0]) for i in idx}; res["people"]["tallest"] = {str(i): tall[i] for i in idx}
        first = [tall[i] for i in (0, 2, 4) if tall[i] > 0]; later = [tall[i] for i in idx if i >= 8 and tall[i] > 0][:3]
        if tall[0] > 0 and later and not empty_start:
            r = tall[0] / float(np.median(later)); res["people"]["first_frame_size_x"] = round(r, 2)
            if not T["pop_size"][0] <= r <= T["pop_size"][1] and min(tall[0], float(np.median(later))) < 0.97:      # both filling the frame says nothing
                res["problems"].append(f"the person is x{r:.2f} the size on the first frame of what they are right after it: a pop at the start")
        if side and side.get("frames"):      # against the layout: the tallest dummy's height at the nearest recorded frame
            ks = sorted(int(k) for k in side["frames"]); bad = []
            for i in idx:
                sn = side["frames"][str(min(ks, key=lambda k: abs(k - i)))]; want = max([min(1.0, v["feet_y"]) - max(0.0, v["top_y"]) for v in sn["people"].values() if v.get("in_front")] or [0.0])
                if want > 0.12 and tall[i] > 0 and not T["layout_size"][0] <= tall[i] / want <= T["layout_size"][1]: bad.append((i, round(tall[i] / want, 2)))
            res["people"]["against_layout"] = bad
            if len(bad) >= max(2, 0.3 * len(idx)): res["problems"].append(f"people are not the size the layout gives at frames {[b[0] for b in bad][:6]} (x{bad[0][1]} and so on): size wanders through the shot")
        else:      # no layout: a size change between two looks a few frames apart that no walk explains
            seq = [(i, tall[i]) for i in idx if tall[i] > 0 and len(rows[i]) <= expected]; jumps = []      # a look with extra things in it says nothing about a person's size
            for (i0, a), (i1, b) in zip(seq, seq[1:]):
                if i1 - i0 <= 16 and max(a, b) < 0.97 and not (1 / T["size_jump"]) <= b / a <= T["size_jump"]: jumps.append((i0, i1, round(b / a, 2)))
            res["people"]["jumps"] = jumps
            if jumps: res["problems"].append(f"a person changes size x{jumps[0][2]} between frames {jumps[0][0]} and {jumps[0][1]}: nobody grows or shrinks that fast")
    return res


def grey_left(img, rep, changed=14.0):
    """A blocking still's final picture against the picture its edit was given: a grey mannequin or grey door that is
    still there (the same grey pixels, colourless) was not painted. img: BGR picture or path; rep: the still's
    blocking report (blockout.still: "edit_base", "people" with boxes, "doors"), or its path.
    -> ["KABIR: the grey mannequin was not painted (83% of it is still grey)", ...]"""
    if not isinstance(rep, dict): rep = json.loads(pathlib.Path(rep).read_text())
    im = cv2.imread(str(img)) if not isinstance(img, np.ndarray) else img; eb = cv2.imread(str(rep.get("edit_base") or rep.get("base")))
    if im is None or eb is None: return []
    H, W = eb.shape[:2]; im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); d = pathlib.Path(rep["sidecar"]).parent; name = rep["name"]; out = []
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); same = (np.abs(im.astype(np.float32) - eb.astype(np.float32)).mean(2) < changed) & (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 7.0)
    def left(mask_path):
        m = cv2.imread(str(mask_path), 0) if pathlib.Path(mask_path).exists() else None
        if m is None: return None
        m = cv2.resize(m, (W, H)) > 127
        return float(same[m].mean()) if m.sum() > 80 else None
    for q in rep.get("people", []):
        if q.get("mode") != "grey dummy": continue
        s = left(d / f"{name}.mask_{q['char']}.png")
        if s is not None and s > 0.4: out.append(f"{q['char']}: the grey mannequin was not painted ({s:.0%} of it is still grey)")
    if rep.get("doors"):
        s = left(d / f"{name}.mask_doors.png")
        if s is not None and s > 0.5: out.append(f"the grey door ({', '.join(q['id'] for q in rep['doors'])}) was not painted ({s:.0%} of it is still grey)")
    return out


def anchor_problems(scene, shot):
    """A shot's pictures must not put one person in two places. With a start picture, a middle picture AND an end
    picture of the same person, the video model kept both the middle and the end figure (two of the same woman in one
    corridor). One person may be pinned by the start picture and at most ONE more picture; the way between them belongs
    to the layout clip ("control") and the prompt. -> [problem, ...]"""
    pins = [("start", shot.get("still"))] + [(f"frame {k.get('frame')}", k.get("still")) for k in shot.get("keyframes", [])] + [("end", shot.get("end_still"))]
    seen = {}
    for where, name in pins:
        if not name or name not in scene.spec.get("stills", {}): continue
        sp = scene.spec["stills"][name]; cast = sp.get("chars")
        if not cast and sp.get("recipe") in ("blocking", "stage"): cast = (scene.still_meta(name) or {}).get("chars_auto")
        if cast is None and sp.get("recipe") == "stage": cast = {q["char"]: {} for q in sp.get("people", [])}      # a staged still that is not built yet: whoever it stages
        if cast is None and sp.get("recipe") == "blocking":      # not built yet: who the blocking has in the shot
            cast = {p["char"]: {} for p in (scene.shot(sp["shot"]).get("blocking") or {}).get("people", [])} if any(s["id"] == sp.get("shot") for s in scene.shots) else {}
            meta = scene.still_meta(name)
            if meta and meta.get("blocking"): cast = {q["char"]: {} for q in meta["blocking"]["people"] if q.get("mode") != "not in view"}
        for c in (cast or {}): seen.setdefault(c, []).append(where)
    out = []
    for c, wh in seen.items():
        later = [w for w in wh if w != "start"]
        if len(later) >= 2:
            out.append(f"{c} is pinned by {len(wh)} pictures ({', '.join(wh)}): the model keeps a figure from each and {c} appears twice. Keep the start picture and ONE more (the end), and give the way between them to the layout clip")
    return out
