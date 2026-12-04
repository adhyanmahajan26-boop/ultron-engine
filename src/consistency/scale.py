"""Scale: people, doors and furniture in true proportion to each other.

The film's measured plan (<film>/bible/plan.json) holds real sizes in metres: every room (walls, 2.1 m doors, 2.8 m
ceilings, furniture), each character's height, and ONE camera for the whole film (lens and height). A grey 3D blockout
is built from it (consistency.blockout), shots are laid out in it with dummies of each character's height, room plates
are remade from it, and takes are checked against it. Nothing here needs a new model: a face's eye distance is a ruler
(about 63 mm in an adult, 56 mm in a young child), so a face tells how many pixels a metre is at that person's depth.

Checks (check_take / check_still), each skipped when its inputs are missing:
  people    two characters standing at about the same depth: the difference between their eye lines, in metres, must
            match the difference of their heights in the plan. Needs no camera and no blockout.
  layout    a shot rendered on a scaled blockout: every face must be the size and at the place the blockout's dummy
            projects to (the blockout writes that next to its clip, <clip>.scale.json).
  room      how tall each person comes out in the room's own perspective. The blockout knows the camera (lens, tilt,
            height), so a face's place in the frame and its eye distance give the height of that person's eyes above
            the floor: a 1.78 m man who comes out 1.50 m is too small for the room even when nobody stands next to
            him. Runs on shots rendered on a scaled layout, and on shots whose location plate was remade from the
            blockout and adopted (the frame is matched to the plate first, so a crop or a slow push-in still works).
Camera rule: a shot uses the film camera unless it sets its own "camera" with a "why"; `camera_for` resolves it and the
watchers list every shot that departs from it.
"""
import json, math, os, pathlib
import numpy as np, cv2

STD = {
    "ceiling_m": 2.8, "frame_m": 0.07, "ipd_adult_m": 0.063, "ipd_child_m": 0.056,
    "door": {"width_m": 0.9, "height_m": 2.1}, "window": {"sill_m": 0.9, "height_m": 1.2},
    "camera": {"lens_mm": 35.0, "sensor_mm": 36.0, "height_m": 1.55},
    # size = [across, deep, high] in metres; z = height of its base; extra = further boxes (dx, dy from the centre)
    "furniture": {
        "sofa": {"size": [2.0, 0.9, 0.45], "soft": True, "extra": [{"id": "back", "dx": 0.0, "dy": 0.38, "size": [2.0, 0.14, 0.85]},
                                                                  {"id": "armL", "dx": -0.93, "dy": 0.0, "size": [0.14, 0.9, 0.62]}, {"id": "armR", "dx": 0.93, "dy": 0.0, "size": [0.14, 0.9, 0.62]}]},
        # a bed is a low base, a mattress a little smaller on top, two pillows at the head and a headboard: one plain block reads as a bench or a crate
        "bed_double": {"size": [1.6, 2.0, 0.28], "soft": True, "extra": [{"id": "mattress", "dx": 0.0, "dy": 0.0, "z": 0.28, "size": [1.56, 1.96, 0.22], "tone": 0.62},
                                                                        {"id": "pillowL", "dx": -0.38, "dy": 0.72, "z": 0.5, "size": [0.62, 0.4, 0.13], "soft": True, "tone": 0.8}, {"id": "pillowR", "dx": 0.38, "dy": 0.72, "z": 0.5, "size": [0.62, 0.4, 0.13], "soft": True, "tone": 0.8},
                                                                        {"id": "headboard", "dx": 0.0, "dy": 1.03, "size": [1.7, 0.08, 1.1], "tone": 0.4}]},
        "bed_single": {"size": [0.9, 1.9, 0.26], "soft": True, "extra": [{"id": "mattress", "dx": 0.0, "dy": 0.0, "z": 0.26, "size": [0.87, 1.87, 0.19], "tone": 0.62},
                                                                        {"id": "pillow", "dx": 0.0, "dy": 0.7, "z": 0.45, "size": [0.6, 0.38, 0.12], "soft": True, "tone": 0.8},
                                                                        {"id": "headboard", "dx": 0.0, "dy": 0.98, "size": [0.9, 0.06, 0.9], "tone": 0.4}]},
        "nightstand": {"size": [0.45, 0.4, 0.55]}, "lamp": {"size": [0.22, 0.22, 0.4], "z": 0.55, "tone": 0.82}, "side_table": {"size": [0.4, 0.4, 0.5]},
        "wardrobe": {"size": [1.8, 0.6, 2.2]}, "table_dining": {"size": [1.5, 0.9, 0.75]}, "desk": {"size": [1.2, 0.6, 0.75]},
        "chair": {"size": [0.45, 0.45, 0.45], "extra": [{"id": "back", "dx": 0.0, "dy": 0.2, "size": [0.45, 0.05, 0.9]}]},
        "counter": {"size": [1.8, 0.6, 0.9]}, "tv_unit": {"size": [1.6, 0.4, 0.5]}, "box": {"size": [0.5, 0.4, 0.4]},
    },
}


def plan_path(film):
    return pathlib.Path(film) / "bible" / "plan.json"


def load_plan(film):
    """-> the film's plan with the standard camera filled in, or None when the film has no plan."""
    p = plan_path(film)
    if not p.exists():
        return None
    plan = json.loads(p.read_text()); plan["camera"] = dict(STD["camera"], **plan.get("camera", {})); return plan


def camera_for(plan, shot=None):
    """The camera a shot is filmed with: the film's one camera unless the shot overrides it (and says why).
    A shot's "camera" is also the hold switch ("camera": "free", a push-in that is wanted): a word there is not a lens
    override (19 Nov 2026, V2_NIGHT1 B04: "scale check could not run (AttributeError: 'str' object has no attribute
    'items')" on every take of a free-camera shot, so its proportions were never checked)."""
    cam = dict(STD["camera"], **((plan or {}).get("camera", {})))
    over = (shot or {}).get("camera")
    if not isinstance(over, dict): over = {}
    return dict(cam, **{k: v for k, v in over.items() if k in ("lens_mm", "height_m", "sensor_mm")}, overridden=bool(over), why=over.get("why", ""))


def height_of(plan, cid):
    v = (plan or {}).get("people", {}).get(cid)
    return None if v is None else float(v["height_m"] if isinstance(v, dict) else v)


def eye_m(h, posture="standing", seat=0.45):
    """Eye height above the floor for the blockout's postures. A staged still's layout record uses stage.eye_height
    (level + base raise + the posture's own height - 0.064 h, every posture), which gives these same two."""
    if posture == "standing": return 0.936 * h
    if posture == "lying": return seat + 0.10
    return seat + 0.456 * h      # sitting, sitting_up


def ipd_m(h):
    return STD["ipd_adult_m"] if h >= 1.4 else STD["ipd_child_m"]


def ipd_for(bible, plan, cid, costume=None, h=None):
    """The eye distance a character's face must have, in metres: their own, as their full-length master has it
    (Bible.face_ratio x height), when both are known; else the textbook ipd_m(h). The textbook is not the approved
    cast: ISHAAN is a big-headed boy (0.068 m at 1.22 m, not 0.056), and his face in A02_MOTHER_SON read x1.37 the size
    the layout gave and x1.15 against his master (18 Nov 2026). costume: that costume's master first, then the median
    over his costumes. h: the height the person is sized at (default: the plan's)."""
    h = h or height_of(plan, cid); r = None
    try: r = (bible.face_ratio(cid, costume) or (bible.face_ratio(cid) if costume else None)) if bible is not None else None
    except Exception: r = None
    return r * h if (r and h) else ipd_m(h or 1.65)


def mouth_for(bible, cid, costume=None):
    """How far below the eyes a character's mouth line is, in eye distances, on their face square to the camera
    (Bible.face_shape from the full-length master: costume first, then the median over the costumes). None when it is
    not known: the facing test then uses the fixed FACING_MOUTH range."""
    try: return (bible.face_shape(cid, costume)["mouth_ratio"] or (bible.face_shape(cid)["mouth_ratio"] if costume else None)) if bible is not None else None
    except Exception: return None


def _faces(frame, gallery, chars, prev):
    """Faces with eye points, matched to characters and tracked. -> {cid: {"eye": (x, y), "ipd": px, "yaw": ..., "roll",
    "box", "mouth": px from the eye line's midpoint to the mouth line's midpoint, "size": facefix.face_size (a size that
    does not shrink when the head turns)}}"""
    from . import facefix as ff
    got = ff.track_assign(ff.detect_kps(frame), gallery, list(chars), prev); out = {}
    for c, f in got.items():
        if f is None: continue
        le, re_, nose = f["kps"][0], f["kps"][1], f["kps"][2]; ipd = float(np.linalg.norm(re_ - le))
        yaw = float((nose[0] - (le[0] + re_[0]) / 2) / (ipd + 1e-6)); roll = float(abs(re_[1] - le[1]) / (ipd + 1e-6))
        out[c] = {"eye": ((le[0] + re_[0]) / 2, (le[1] + re_[1]) / 2), "ipd": ipd, "yaw": yaw, "roll": roll, "box": f["box"],
                  "mouth": float(np.linalg.norm((f["kps"][3] + f["kps"][4]) / 2 - (le + re_) / 2)), "size": ff.face_size(f)}
    return out, {c: v for c, v in got.items() if v is not None} or prev


def people(frames, gallery, chars, plan, T, step=6):
    """Check 'people': eye-line difference between characters at the same depth against their heights in the plan.
    chars: {cid: {"posture": "standing" | "sitting", ...}}. -> {"pairs": {...}, "problems": [...], "flags": [...]}"""
    ids = [c for c, v in chars.items() if v.get("face", True) and v.get("posture", "standing") == "standing" and not v.get("level_m") and height_of(plan, c)]      # someone on a step ("level_m", a staged still) has eyes higher than their height says: left out (18 Nov 2026)
    res = {"pairs": {}, "problems": [], "flags": []}
    if len(ids) < 2:
        return res
    prev = {}; rows = {}
    for f in frames[1::step]:
        got, prev = _faces(f, gallery, ids, prev)
        ok = {c: v for c, v in got.items() if abs(v["yaw"]) < 0.22 and v["roll"] < 0.2 and v["ipd"] > 14}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if a not in ok or b not in ok: continue
                ppa, ppb = ok[a]["ipd"] / ipd_m(height_of(plan, a)), ok[b]["ipd"] / ipd_m(height_of(plan, b))      # pixels per metre at each face
                if not 0.8 <= ppa / ppb <= 1.25: continue      # different depths: their eye lines cannot be compared
                rows.setdefault((a, b), []).append((ok[b]["eye"][1] - ok[a]["eye"][1]) / ((ppa + ppb) / 2))      # metres a's eyes sit above b's
    for (a, b), v in rows.items():
        if len(v) < 3: continue
        got_m = float(np.median(v)); want = eye_m(height_of(plan, a)) - eye_m(height_of(plan, b)); err = got_m - want
        res["pairs"][f"{a}>{b}"] = {"frames": len(v), "eyes_apart_m": round(got_m, 3), "plan_m": round(want, 3), "error_m": round(err, 3)}
        who = f"{a} ({height_of(plan, a):.2f} m) and {b} ({height_of(plan, b):.2f} m)"
        msg = f"{who}: {a}'s eyes sit {got_m * 100:+.0f} cm above {b}'s, the plan says {want * 100:+.0f} cm"
        if abs(err) > T["scale_pair_m"]: res["problems"].append(f"wrong proportions between {msg}")
        elif abs(err) > T["scale_pair_flag_m"]: res["flags"].append(f"proportions a little off between {msg}")
    return res


def eye_height(eye, ipd_px, cam, W, H, ipd_real):
    """Height of a face's eye line above the floor, from the camera alone. eye and ipd_px in pixels of a W x H picture
    taken by cam = {"f": focal length in frame widths, "pitch_deg": tilt, down positive, "height_m"}. -> (metres, depth)"""
    f = cam["f"] * W; th = math.radians(cam["pitch_deg"]); z = f * ipd_real / max(ipd_px, 1e-6)      # depth along the lens
    v = (eye[1] - H / 2) / f      # how far below the centre of the picture, in focal lengths
    return cam["height_m"] + z * (-v * math.cos(th) - math.sin(th)), z


def room(frames, gallery, chars, plan, T, view, step=6):
    """Check 'room': each person's height as the room's perspective gives it, against the plan.
    view(i, frame) -> None, or {"cam": {...}, "M": 2x3 plate -> frame at the plate's size (None when the frame IS the
    camera's picture), "size": (w, h) of the plate, "eyes_m": {cid: eye height the layout gives, when it knows}}."""
    ids = [c for c, v in chars.items() if v.get("face", True) and height_of(plan, c)]
    res = {"people": {}, "problems": [], "flags": []}; prev = {}; rows = {c: [] for c in ids}; H, W = frames[0].shape[:2]
    for i in range(1, len(frames), step):
        vw = view(i, frames[i])
        if not vw: continue
        got, prev = _faces(frames[i], gallery, ids, prev)
        for c, g in got.items():
            want = (vw.get("eyes_m") or {}).get(c)
            if want is None:
                if chars[c].get("posture", "standing") != "standing": continue      # a seat of unknown height
                want = eye_m(height_of(plan, c))
            if abs(g["yaw"]) > 0.22 or g["roll"] > 0.2 or g["ipd"] < 14: continue
            eye, ipd, w, h = g["eye"], g["ipd"], W, H
            if vw.get("M") is not None:      # back into the plate's own picture
                w, h = vw["size"]; M = np.asarray(vw["M"], np.float64); sc_ = float(np.hypot(M[0, 0], M[1, 0])); Mi = cv2.invertAffineTransform(M)
                e = Mi @ np.array([eye[0] / W * w, eye[1] / H * h, 1.0]); eye = (float(e[0]), float(e[1])); ipd = ipd / W * w / sc_
            got_m, z = eye_height(eye, ipd, vw["cam"], w, h, ipd_m(height_of(plan, c)))
            if 0.3 < z < 30: rows[c].append((got_m - want, got_m, want))
    for c, r in rows.items():
        if len(r) < 3:
            res["people"][c] = {"frames": len(r)}; continue
        err = float(np.median([x[0] for x in r])); want = float(np.median([x[2] for x in r])); h = height_of(plan, c)
        stands = abs(want - eye_m(h)) < 0.03; tall = (want + err) / 0.936
        res["people"][c] = {"frames": len(r), "eyes_at_m": round(want + err, 2), "plan_m": round(want, 2), "error_m": round(err, 3), **({"comes_out_m": round(tall, 2)} if stands else {})}
        msg = (f"{c} comes out about {tall:.2f} m tall against the room; the plan says {h:.2f} m" if stands
               else f"{c}'s eyes are {want + err:.2f} m above the floor in this room; the layout puts them at {want:.2f} m")
        if abs(err) > T["scale_room_m"]: res["problems"].append(f"out of proportion with the room: {msg}")
        elif abs(err) > T["scale_room_flag_m"]: res["flags"].append(f"a little out of proportion with the room: {msg}")
    return res


def _wanted(sn, people, W, H):
    """Where the layout puts each person's body on a frame, in pixels. -> {cid: {"box": [x0, y0, x1, y1] (may reach
    outside the frame), "inside": [..] clipped to the frame, "h": visible height, "whole": head and feet both in frame}}
    A lying person has no height to compare and is left out. A person sitting with the legs out is measured from the
    seat up (the seat height follows from the dummy's eye height)."""
    out = {}
    for c, v in sn.get("people", {}).items():
        if not v.get("in_front") or v.get("posture") == "lying": continue
        top, feet = v["top_y"] * H, v["feet_y"] * H
        if v.get("posture") == "sitting_up":      # the body ends at the seat, not at the floor under it
            h_m = float((people.get(c) or {}).get("height_m") or 1.6); seat = max(0.0, float(v.get("eye_m", 0.456 * h_m)) - 0.456 * h_m); feet = feet + (top - feet) * seat / (seat + 0.52 * h_m)
        if feet - top < 8: continue
        cx = v.get("feet", v["eye"])[0] * W; hw = 0.19 * (feet - top) * (1.0 if v.get("posture", "standing") == "standing" else 1.5)
        box = [cx - hw, top, cx + hw, feet]; ins = [max(0.0, box[0]), max(0.0, top), min(float(W), box[2]), min(float(H), feet)]
        if ins[2] - ins[0] < 4 or ins[3] - ins[1] < 0.1 * H: continue      # (almost) out of the picture on this frame
        out[c] = {"box": box, "inside": ins, "h": ins[3] - ins[1], "whole": top >= 2 and feet <= H - 2}
    return out


def _on(bx, e):
    """Does a person area stand on a wanted body (bodies' own test: half its width, 0.3 of its height)?"""
    ex0, ey0, ex1, ey1 = e["inside"]; ox = min(bx[2], ex1) - max(bx[0], ex0); oy = min(bx[3], ey1) - max(bx[1], ey0)
    return ox >= 0.5 * (ex1 - ex0) and oy >= 0.3 * (ey1 - ey0)


def second_look(frames, rows, side, chars=None):
    """The person finder is a salient-object matte: it marks the picture's dominant figure, not every person. In S02
    (round 2, 18 Nov 2026) it gave the boy (122 px, beside a walking man) 0.00 on the whole frame, marked the car on the
    left half alone, and found him exactly on a crop round where the layout puts him; the take failed "nobody stands
    where the layout puts ISHAAN". So for every look and every wanted person no person area stands on, the finder runs
    again on a square crop of that frame round the wanted box (3 x its height, clipped to the picture); what it finds
    there that stands on that person is added, moved back to frame pixels. One matte call per missed person per look.
    frames: {look index: picture} or a list. -> (rows with the additions, {cid: [looks found only by the second look]})"""
    from . import presence
    ks = sorted(int(k) for k in side.get("frames", {})); out, found = {}, {}
    if not ks: return dict(rows), found
    for i, areas in rows.items():
        out[i] = list(areas)
        try: f = frames[i]
        except (IndexError, KeyError): continue
        H, W = f.shape[:2]; want = _wanted(side["frames"][str(min(ks, key=lambda k: abs(k - i)))], side.get("people", {}), W, H)
        for c, e in want.items():
            if (chars is not None and c not in chars) or any(_on(q["box"], e) for q in areas): continue
            ex0, ey0, ex1, ey1 = e["inside"]; half = 1.5 * (ey1 - ey0); cx, cy = (ex0 + ex1) / 2, (ey0 + ey1) / 2
            x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
            if x1 - x0 < 16 or y1 - y0 < 16: continue
            for q in presence.people(np.ascontiguousarray(f[y0:y1, x0:x1])) or []:
                b = q["box"]; bb = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                if _on(bb, e): out[i].append(dict(q, box=bb, second_look=True)); found.setdefault(c, []).append(i); break
    return out, found


def bodies(rows, side, T, chars=None, size=(1024, 576), need=3):
    """Check 'bodies': people measured by their whole figure, with no face needed. rows: {frame index: person areas of
    that frame} (presence.people); side: the layout's projection file. For every look, each person area is matched to
    the dummy it stands on. Per person: figure height against the dummy's height (both as far as the frame shows
    them). Per pair, where both are whole in frame: the ratio of their heights against the ratio the layout gives.
    Also: a figure where the layout has nobody, and a person of the layout who is not there.
    -> {"people": {...}, "pairs": {...}, "measured": how many figure/dummy matches, "problems": [...], "flags": [...]}"""
    W, H = size; ks = sorted(int(k) for k in side.get("frames", {})); res = {"people": {}, "pairs": {}, "measured": 0, "problems": [], "flags": []}
    if not ks or not rows: return res
    per = {}; pairs = {}; stray = []; gone = {}; looks = 0
    for i in sorted(rows):
        sn = side["frames"][str(min(ks, key=lambda k: abs(k - i)))]; want = _wanted(sn, side.get("people", {}), W, H)
        if chars is not None: want = {c: v for c, v in want.items() if c in chars}
        if not want and not rows[i]: continue
        looks += 1; hit = {}; spans = {}
        for q in rows[i]:
            bx = q["box"]; on = []
            for c, e in want.items():
                ex0, ey0, ex1, ey1 = e["inside"]; ox = min(bx[2], ex1) - max(bx[0], ex0); oy = min(bx[3], ey1) - max(bx[1], ey0)
                sit = (sn.get("people", {}).get(c) or {}).get("posture") == "sitting"      # a sitter's legs below a tabletop are a narrower part of the same figure (CAFE_TWO: 117 of 239 px)
                if ox >= (0.3 if sit else 0.5) * (ex1 - ex0) and oy >= 0.3 * (ey1 - ey0): on.append(c)
            if not on:
                if (bx[3] - bx[1]) >= 0.15 * H: stray.append(i)
                continue
            hgt = float(bx[3] - bx[1])
            if len(on) == 1: hit.setdefault(on[0], []).append(hgt); spans.setdefault(on[0], []).append((bx[1], bx[3]))
            else:      # two people touching are one area: their heights cannot be told apart, the pair's extent can
                top = min(want[c]["inside"][1] for c in on); bot = max(want[c]["inside"][3] for c in on); per.setdefault("+".join(sorted(on)), []).append((i, hgt / max(1.0, bot - top)))
                for c in on: hit.setdefault(c, [])
        for c in list(hit):      # a sitter cut in two by a tabletop (CAFE_TWO, 18 Nov 2026: torso above, lap and legs below) is one figure: the extent of its parts
            if len(spans.get(c, [])) > 1 and (sn.get("people", {}).get(c) or {}).get("posture") == "sitting": hit[c] = hit[c] + [max(b for _, b in spans[c]) - min(t for t, _ in spans[c])]
        for c, e in want.items():
            if c not in hit: gone.setdefault(c, []).append(i)
            elif hit[c]: per.setdefault(c, []).append((i, max(hit[c]) / e["h"]))
        alone = [c for c in want if hit.get(c) and want[c]["whole"]]
        for a_i, a in enumerate(alone):
            for b in alone[a_i + 1:]:
                pairs.setdefault((a, b), []).append((max(hit[a]) / max(hit[b])) / (want[a]["h"] / want[b]["h"]))
    lo, hi = T["body_size"]; flo, fhi = T["body_far"]
    for c, v in per.items():
        r = np.array([x[1] for x in v]); res["measured"] += len(r); med = float(np.median(r)); far = [x[0] for x in v if not flo <= x[1] <= fhi]
        res["people"][c] = {"looks": len(r), "size_x": round(med, 2), "worst_x": round(float(r[np.argmax(np.abs(np.log(r)))]), 2), "frames_far_off": far[:6]}
        who = c.replace("+", " and ")
        if len(r) >= need and not lo <= med <= hi: res["problems"].append(f"{who}: the figure is x{med:.2f} the height the layout gives (allowed {lo} to {hi}): out of proportion with the room")
        elif len(far) >= 2 and len(far) >= 0.2 * len(r): res["problems"].append(f"{who}: the figure is x{res['people'][c]['worst_x']:.2f} the height the layout gives at frames {far[:5]} (far outside {lo} to {hi})")
    plo, phi = T["body_pair"]
    for (a, b), v in pairs.items():
        if len(v) < need: continue
        e = float(np.median(v)); res["pairs"][f"{a}/{b}"] = {"looks": len(v), "ratio_x": round(e, 2)}
        if not plo <= e <= phi: res["problems"].append(f"{a} against {b}: their heights are x{e:.2f} the ratio the layout gives (allowed {plo} to {phi}): one of them is the wrong size for the other")
    for c, fr in gone.items():
        if len(fr) >= max(2, 0.3 * looks) and c not in per: res["problems"].append(f"{c}: nobody stands where the layout puts {c} (frames {fr[:5]})")
        elif len(fr) >= max(2, 0.3 * looks): res["flags"].append(f"{c}: not found where the layout puts them on {len(fr)} of {looks} looks")
    if len(stray) >= max(2, 0.2 * looks): res["problems"].append(f"a figure stands where the layout has nobody (frames {sorted(set(stray))[:5]}): someone was drawn in the wrong place or at the wrong size")
    return res


def adopted(film):
    """Location plates that were remade from the blockout and adopted: {"LID/variant": {"room", "view", "sha", "at"}}."""
    p = pathlib.Path(film) / "blockouts" / "scaled" / "adopted.json"
    return json.loads(p.read_text()) if p.exists() else {}


def plate_view(scene, shot):
    """For a shot filmed on a plate that came from the blockout: -> (plate picture path, its camera) or None."""
    loc = shot.get("location") or (shot["plate"][4:] if str(shot.get("plate", "")).startswith("loc:") else None) or scene.spec.get("location")
    if not loc:
        return None
    lid, _, var = loc.partition("/"); var = var or "master"; ad = adopted(scene.P); rec = ad.get(f"{lid}/{var}"); from .bible import sha
    try: plate = scene.bible.location(lid, var)
    except Exception: return None
    if rec is None:      # a variant (night, ...) rebuilt from an adopted master counts, when it is newer than the adoption
        rec = ad.get(f"{lid}/master")
        if rec is None or os.path.getmtime(plate) < rec.get("at", 0): return None
        try:
            if rec.get("sha") and rec["sha"] != sha(scene.bible.location(lid, "master")): return None      # the master itself was replaced since (a photo plate put back)
        except Exception: return None
    elif rec.get("sha") != sha(plate):
        return None      # the plate was changed by hand since: its camera is not known any more
    cam = rec.get("cam")      # the camera the plate was adopted with; older adoptions read the view's current projection
    if not cam:
        sp = pathlib.Path(scene.P) / "blockouts" / "scaled" / f"{rec['room']}__{rec['view']}.scale.json"
        cam = json.loads(sp.read_text()).get("frame", {}).get("cam") if sp.exists() else None
    return (plate, cam) if cam else None


FACING_YAW = 0.12           # a look that faces us: nose offset under this many eye distances ...
FACING_ROLL = 0.15          # ... the head not tilted (eye line drop over eye distance) ...
FACING_OFF = 0.15           # ... and the eye line to the mouth line within this share of the character's own (the master's, "mouth_ratio" in the layout record)
FACING_MOUTH = (0.85, 1.35)  # without the master's: the eye line to the mouth line this many eye distances (under: lowered or raised; over: turned)


def _facing(g, e):
    """Is a look (g from _faces) square to us and level, for the layout person e? Measured against the character's own
    face: on A02_MOTHER_SON (18 Nov 2026) the boy square to the camera has his mouth line 0.82 eye distances below his
    eyes (0.94 on his master) and read as lowered against the fixed range; the woman turned and tilted (roll 0.35) read
    yaw -0.08 and 1.30 and counted as facing."""
    if abs(g["yaw"]) > FACING_YAW or g["roll"] > FACING_ROLL: return False
    r = g["mouth"] / max(1e-6, g["ipd"]); m = e.get("mouth_ratio")
    return abs(r / m - 1.0) <= FACING_OFF if m else FACING_MOUTH[0] <= r <= FACING_MOUTH[1]


def against_layout(frames, side, gallery, chars, T):
    """Check 'layout': each face against where the layout's person is (size and place), frame by frame. The face's
    size is one that does not shrink when the head turns (facefix.face_size: the eye distance or 0.95 x the eye line to
    the mouth line, the larger). Too BIG fails: a turned head only gets smaller. Too SMALL fails only when the looks
    that face us and are level say so as well, on at least 3 of them; otherwise it is a flag and the figure judges the
    size. A look faces us when it is square and level for THIS face (_facing: yaw, roll, and the eye-to-mouth distance
    against the master's own, which the layout record carries as "mouth_ratio"). A02_MOTHER_SON (18 Nov 2026): NAINA,
    head turned about 35 degrees and lowered, read x0.78 and failed, while her figure was x0.90. -> {"people": {cid: {"frames", "facing" (looks facing us), "size_x", "off_by"}}, "problems", "flags"}"""
    res = {"people": {}, "problems": [], "flags": []}; W = frames[0].shape[1]; H = frames[0].shape[0]; sw = side.get("size", [1024, 576])[0]
    ids = [c for c in chars if c in side.get("people", {})]; prev = {}; rows = {c: {"ratio": [], "pos": [], "facing": []} for c in ids}
    for key, snap in sorted(side["frames"].items(), key=lambda kv: int(kv[0])):
        i = int(key)
        if i >= len(frames): break
        got, prev = _faces(frames[i], gallery, ids, prev)
        for c in ids:
            e = snap["people"].get(c)
            if not e or not e.get("in_front") or c not in got: continue
            g = got[c]
            if abs(g["yaw"]) > 0.22 or g["ipd"] < 12: continue      # beyond 0.22 the key points of a face near profile are not trusted for its size; under 12 px too small to read
            r_ = g["size"] / (e["ipd_px"] * W / sw); rows[c]["ratio"].append(r_); rows[c]["pos"].append(float(np.hypot(g["eye"][0] / W - e["eye"][0], (g["eye"][1] / H - e["eye"][1]) * H / W)))
            if _facing(g, e): rows[c]["facing"].append(r_)
    for c, r in rows.items():
        nf = len(r["facing"])
        if len(r["ratio"]) < 3:
            res["people"][c] = {"frames": len(r["ratio"]), "facing": nf}; continue
        ratio, pos = float(np.median(r["ratio"])), float(np.median(r["pos"]))
        res["people"][c] = {"frames": len(r["ratio"]), "facing": nf, "size_x": round(ratio, 2), "off_by": round(pos, 3)}
        lo, hi = T["scale_ratio"]
        if ratio > hi: res["problems"].append(f"{c} is x{ratio:.2f} the size the scaled layout gives (allowed {lo}-{hi}): out of proportion with the room")
        elif ratio < lo:
            fr = float(np.median(r["facing"])) if r["facing"] else None
            if nf >= 3 and fr < lo: res["problems"].append(f"{c} is x{ratio:.2f} the size the scaled layout gives (x{fr:.2f} on the {nf} looks facing us; allowed {lo}-{hi}): out of proportion with the room")
            else: res["flags"].append(f"{c}'s face reads x{ratio:.2f} the size the layout gives, but the head is turned or lowered ({nf} of {len(r['ratio'])} looks facing us): size judged by the figure")
        if pos > T["scale_pos"]: res["flags"].append(f"{c} stands {pos * 100:.0f}% of the frame width from the place in the layout")
    return res


def blocking_sha(blocking):
    import hashlib
    return hashlib.sha1(json.dumps(blocking, sort_keys=True).encode()).hexdigest()[:12]


def sidecar(scene, shot, make=True, view=None):
    """Where the layout puts everyone in a shot, frame by frame: the projection file of its layout clip, or, for a shot
    that has a "blocking" but is rendered without the clip, the projection of the blocking itself (written on the spot
    by a dry blockout run: numbers only, a second or two). Marks on the result:
      "_stale"       the layout clip was made from an older blocking than the scene file has now
      "_no_control"  the take is not driven by the layout: only where the blocking is still (no moves) or on the first
                     frames (the start picture is frame 0 of the blocking) does it say where people must be
      "_view"        view: the take was framed tighter when it was held (consistency.hold, {"x0", "y0", "w", "h",
                     "zoom"} in pixels of the still): the record is moved into that view, so a take is compared with
                     where people stand in ITS picture (a copy; nothing is written)
    -> dict or None"""
    side = _sidecar(scene, shot, make)
    return in_view(side, view) if (side and view) else side


def in_view(side, view):
    """A layout record moved into a held take's tighter view: eye and feet (shares), top_y, feet_y and ground_y as the picture
    cut to the view and enlarged back to full size has them, ipd_px enlarged by the zoom. -> a deep copy"""
    import copy
    out = copy.deepcopy(side); W, H = (out.get("size") or [1024, 576])[:2]; x0, y0, w, h = (float(view[k]) for k in ("x0", "y0", "w", "h"))
    fx = lambda x: (x * W - x0) / w; fy = lambda y: (y * H - y0) / h
    for sn in (out.get("frames") or {}).values():
        for v in (sn.get("people") or {}).values():
            for k in ("eye", "feet"):
                if v.get(k) is not None: v[k] = [fx(v[k][0]), fy(v[k][1])] + list(v[k][2:])
            for k in ("top_y", "feet_y", "ground_y"):
                if v.get(k) is not None: v[k] = fy(v[k])
            if v.get("ipd_px") is not None: v["ipd_px"] = v["ipd_px"] * W / w
    out["_view"] = dict(view); return out


def _sidecar(scene, shot, make=True):
    bl = shot.get("blocking"); now = blocking_sha(bl) if bl else None
    if shot.get("control"):
        from . import layout
        p = layout.source(scene, shot).with_suffix(".scale.json")
        if not p.exists(): return None
        side = json.loads(p.read_text())
        if now and side.get("blocking_sha") and side["blocking_sha"] != now: side["_stale"] = True
        return side
    if not bl:      # no blocking: a shot that starts on a STAGED still has that still's people as its layout (18 Nov 2026)
        st = scene.spec.get("stills", {}).get(shot.get("still") or "", {})
        if st.get("recipe") != "stage": return None
        p = scene.still_path(shot["still"]).with_suffix(".scale.json")
        if not p.exists(): return None
        side = json.loads(p.read_text()); side["_no_control"] = True; side["_still"] = shot.get("staging", "held") == "held"
        return side
    p = pathlib.Path(scene.P) / "blockouts" / "scaled" / f"{scene.id}_{shot['id']}.scale.json"; side = json.loads(p.read_text()) if p.exists() else None
    if make and (side is None or side.get("blocking_sha") != now):
        try:
            from . import blockout
            blockout.shot(str(scene.P), scene.id, shot["id"], dry=True, log=lambda *_: None); side = json.loads(p.read_text())
        except Exception:
            return None
    if side is None or side.get("blocking_sha") not in (None, now): return None
    side["_no_control"] = True
    side["_still"] = not (bl.get("camera", {}).get("moves") or any(q.get("moves") for q in bl.get("people", [])) or any(isinstance(v, dict) and v.get("moves") for v in (bl.get("doors") or {}).values()))
    return side


def check_take(scene, shot, frames, rows=None, view=None):
    """-> {"ok", "problems", "flags", "people": ..., "layout": ..., "room": ..., "bodies": ..., "camera": ...} or None when
    the film has no plan. rows: person areas per sampled frame (presence), for the check by whole figure.
    A shot that has a layout is never passed unsized: when no face and no figure could be measured, that is a
    problem, not a silent skip (17 Nov 2026: an oversized child went through three accepted takes whose scale record
    was empty because every face was small or turned away). view: the tighter view a held take was framed to
    (consistency.hold.view_of): the layout is moved into it."""
    plan = load_plan(scene.P)
    if plan is None:
        return None
    T = scene.T; g = scene.bible.gallery(); chars = scene.shot_chars(shot); out = {"camera": camera_for(plan, shot), "problems": [], "flags": []}
    pp = people(frames, g, chars, plan, T); out["people"] = pp["pairs"]; out["problems"] += pp["problems"]; out["flags"] += pp["flags"]
    side = sidecar(scene, shot, view=view); loose = None
    if side and side.get("_stale"):
        out["problems"].append(f"the layout clip of {shot['id']} was made from an older blocking than the scene file has now: sizes cannot be judged against it. Render the layout again (blockout shot {scene.id} {shot['id']}), then re-shoot")
        side = None
    if side and side.get("_no_control"):      # no layout clip drives this take: the blocking only says where people are while it stands still, or at the start
        loose, side = side, None
    if side:
        if shot.get("use"):
            a = int(shot["use"][0] * 24); side = dict(side, frames={str(int(k) - a): v for k, v in side["frames"].items() if int(k) >= a})
        la = against_layout(frames, side, g, [c for c, v in chars.items() if v.get("face", True)], T)
        out["layout"] = la["people"]; out["problems"] += la["problems"]; out["flags"] += la["flags"]
        ks = sorted((int(k) for k in side["frames"]))
        def view(i, frame):      # the layout's own camera at the nearest frame it recorded
            if not ks: return None
            sn = side["frames"][str(min(ks, key=lambda k: abs(k - i)))]
            return {"cam": sn["cam"], "M": None, "eyes_m": {c: v["eye_m"] for c, v in sn["people"].items() if "eye_m" in v}} if sn.get("cam") else None
        rm = room(frames, g, chars, plan, T, view)
    else:
        pv = plate_view(scene, shot); rm = None
        if pv:
            from .sets import Sets
            st = Sets(scene.P, scene.bible); pim = cv2.imread(str(pv[0])); key = str(pv[0])
            def view(i, frame):
                r = st.register(frame, pim, key)
                return {"cam": pv[1], "M": r["M"], "size": (pim.shape[1], pim.shape[0])} if r["inliers"] >= 25 and 0.8 <= (r["scale"] or 0) <= 2.5 else None
            rm = room(frames, g, chars, plan, T, view)
    if rm:
        out["room"] = rm["people"]; out["problems"] += rm["problems"]; out["flags"] += rm["flags"]
    ref = side or loose
    if ref and rows:      # by the whole figure: works when faces are small, turned away or not there at all
        use_rows = rows if (side or loose.get("_still")) else {i: v for i, v in rows.items() if i <= 4}      # a moving blocking without its clip holds for the start only
        if loose and shot.get("use") and shot["use"][0]: use_rows = {} if not loose.get("_still") else use_rows
        use_rows, again = second_look(frames, use_rows, ref, list(chars) or None)      # someone small beside a larger figure: looked for again on a crop round where the layout puts them
        bd = bodies(use_rows, ref, T, list(chars) or None, (frames[0].shape[1], frames[0].shape[0]))
        out["bodies"] = {"people": bd["people"], "pairs": bd["pairs"], **({"second_look": again} if again else {})}; out["problems"] += bd["problems"]; out["flags"] += bd["flags"]; out["_measured"] = bd["measured"]
    out["flags"] += _faceless(chars, out.get("bodies"))
    if out["camera"]["overridden"] and not out["camera"]["why"]:
        out["flags"].append("the shot sets its own camera without saying why: the film camera is "
                            f"{plan['camera']['lens_mm']:.0f} mm at {plan['camera']['height_m']} m")
    sized = bool(out.get("people")) or any(v.get("frames", 0) >= 3 for v in (out.get("layout") or {}).values()) or any(v.get("frames", 0) >= 3 for v in (out.get("room") or {}).values()) or out.pop("_measured", 0) >= 3
    out.pop("_measured", None); out["sized"] = sized
    if (side or loose or shot.get("blocking")) and chars and not sized and not shot.get("unsized_ok"):
        out["problems"].append("nobody's size could be measured in this take (faces too small or turned away, and no figure matched the layout): a shot with a layout is not accepted unsized. "
                               "Look at it against the layout clip; \"unsized_ok\": \"why\" on the shot accepts it as it is")
    out["ok"] = not out["problems"]; return out


def _faceless(chars, bd):
    """People with no readable face (why "no face", 18 Nov 2026): the face checks above (people, layout, room) leave
    them out. Unless the check by whole figure measured them, say that their size was not checked. -> flags"""
    got = {c for k in ((bd or {}).get("people") or {}) for c in k.split("+")}
    return [f"{c}: no readable face, and no figure of {c} was measured: {c}'s size is checked by eye" for c, v in (chars or {}).items() if isinstance(v, dict) and v.get("why") == "no face" and c not in got]


def check_still(scene, spec, img):
    """The 'people' and 'room' checks on one picture. -> {"problems", "flags", "pairs", "room"} or None without a plan."""
    plan = load_plan(scene.P)
    if plan is None:
        return None
    seven = [img, img, img, img, img, img, img]; g = scene.bible.gallery(); chars = scene.faces_of(spec.get("chars", {}))      # no readable face in the bible: face false, why "no face" (18 Nov 2026)
    pp = people(seven, g, chars, plan, dict(scene.T), step=2); out = {"pairs": pp["pairs"], "problems": pp["problems"], "flags": pp["flags"]}
    sp = spec.get("_sidecar")
    if sp and pathlib.Path(sp).exists():      # a still made from a blocking: every face against the dummy it stands for, and against the room
        side = json.loads(pathlib.Path(sp).read_text()); sn = side["frames"]["0"]; side = dict(side, frames={str(i): sn for i in range(7)}); T = dict(scene.T)
        la = against_layout(seven, side, g, [c for c, v in chars.items() if v.get("face", True)], T); out["layout"] = la["people"]; out["problems"] += la["problems"]; out["flags"] += la["flags"]
        if sn.get("cam"):      # a staged still has no lens, only horizon and camera height: its people are sized by figure and face
            rm = room(seven, g, chars, plan, T, lambda i, f: {"cam": sn["cam"], "M": None, "eyes_m": {c: v["eye_m"] for c, v in sn["people"].items() if "eye_m" in v}}, step=2)
            out["room"] = rm["people"]; out["problems"] += rm["problems"]; out["flags"] += rm["flags"]
        try:      # and by the whole figure: a dummy drawn up to twice its size has no face problem at all
            from . import presence
            pp_ = presence.people(img)
            if pp_ is not None:      # the same blind spot as a take's (a small person beside a large one is not marked; with one look a miss was silent: unmeasured, never reported)
                rows_, again = second_look([img], {0: pp_}, dict(side, frames={"0": sn}))
                bd = bodies(rows_, dict(side, frames={"0": sn}), T, None, (img.shape[1], img.shape[0]), need=1)
                out["bodies"] = {"people": bd["people"], "pairs": bd["pairs"], **({"second_look": again} if again else {})}; out["problems"] += bd["problems"]; out["flags"] += bd["flags"]
        except Exception as e:
            out["flags"].append(f"figure size check could not run ({type(e).__name__}: {e})")
        out["flags"] += _faceless(chars, out.get("bodies"))
        return out
    out["flags"] += _faceless(chars, None)
    pv = plate_view(scene, spec)
    if pv:      # the still stands on a plate from the blockout: how tall is each person against the room
        from .sets import Sets
        pim = cv2.imread(str(pv[0])); r = Sets(scene.P, scene.bible).register(img, pim, str(pv[0]))
        if r["inliers"] >= 25 and 0.8 <= (r["scale"] or 0) <= 2.5:
            rm = room(seven, g, chars, plan, dict(scene.T), lambda i, f: {"cam": pv[1], "M": r["M"], "size": (pim.shape[1], pim.shape[0])}, step=2)
            out["room"] = rm["people"]; out["problems"] += rm["problems"]; out["flags"] += rm["flags"]
    return out
