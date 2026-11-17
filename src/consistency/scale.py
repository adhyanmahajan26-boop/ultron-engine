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
    """The camera a shot is filmed with: the film's one camera unless the shot overrides it (and says why)."""
    cam = dict(STD["camera"], **((plan or {}).get("camera", {})))
    over = (shot or {}).get("camera") or {}
    return dict(cam, **{k: v for k, v in over.items() if k in ("lens_mm", "height_m", "sensor_mm")}, overridden=bool(over), why=over.get("why", ""))


def height_of(plan, cid):
    v = (plan or {}).get("people", {}).get(cid)
    return None if v is None else float(v["height_m"] if isinstance(v, dict) else v)


def eye_m(h, posture="standing", seat=0.45):
    if posture == "standing": return 0.936 * h
    if posture == "lying": return seat + 0.10
    return seat + 0.456 * h      # sitting, sitting_up


def ipd_m(h):
    return STD["ipd_adult_m"] if h >= 1.4 else STD["ipd_child_m"]


def _faces(frame, gallery, chars, prev):
    """Faces with eye points, matched to characters and tracked. -> {cid: {"eye": (x, y), "ipd": px, "yaw": ...}}"""
    from . import facefix as ff
    got = ff.track_assign(ff.detect_kps(frame), gallery, list(chars), prev); out = {}
    for c, f in got.items():
        if f is None: continue
        le, re_, nose = f["kps"][0], f["kps"][1], f["kps"][2]; ipd = float(np.linalg.norm(re_ - le))
        yaw = float((nose[0] - (le[0] + re_[0]) / 2) / (ipd + 1e-6)); roll = float(abs(re_[1] - le[1]) / (ipd + 1e-6))
        out[c] = {"eye": ((le[0] + re_[0]) / 2, (le[1] + re_[1]) / 2), "ipd": ipd, "yaw": yaw, "roll": roll, "box": f["box"]}
    return out, {c: v for c, v in got.items() if v is not None} or prev


def people(frames, gallery, chars, plan, T, step=6):
    """Check 'people': eye-line difference between characters at the same depth against their heights in the plan.
    chars: {cid: {"posture": "standing" | "sitting", ...}}. -> {"pairs": {...}, "problems": [...], "flags": [...]}"""
    ids = [c for c, v in chars.items() if v.get("face", True) and v.get("posture", "standing") == "standing" and height_of(plan, c)]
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
    elif rec.get("sha") != sha(plate):
        return None      # the plate was changed by hand since: its camera is not known any more
    cam = rec.get("cam")      # the camera the plate was adopted with; older adoptions read the view's current projection
    if not cam:
        sp = pathlib.Path(scene.P) / "blockouts" / "scaled" / f"{rec['room']}__{rec['view']}.scale.json"
        cam = json.loads(sp.read_text()).get("frame", {}).get("cam") if sp.exists() else None
    return (plate, cam) if cam else None


def against_layout(frames, side, gallery, chars, T):
    """Check 'layout': each face against where the blockout's dummy is (size and place), frame by frame."""
    res = {"people": {}, "problems": [], "flags": []}; W = frames[0].shape[1]; H = frames[0].shape[0]; sw = side.get("size", [1024, 576])[0]
    ids = [c for c in chars if c in side.get("people", {})]; prev = {}; rows = {c: {"ratio": [], "pos": []} for c in ids}
    for key, snap in sorted(side["frames"].items(), key=lambda kv: int(kv[0])):
        i = int(key)
        if i >= len(frames): break
        got, prev = _faces(frames[i], gallery, ids, prev)
        for c in ids:
            e = snap["people"].get(c)
            if not e or not e.get("in_front") or c not in got: continue
            g = got[c]
            if abs(g["yaw"]) > 0.22 or g["ipd"] < 12: continue
            rows[c]["ratio"].append(g["ipd"] / (e["ipd_px"] * W / sw)); rows[c]["pos"].append(float(np.hypot(g["eye"][0] / W - e["eye"][0], (g["eye"][1] / H - e["eye"][1]) * H / W)))
    for c, r in rows.items():
        if len(r["ratio"]) < 3:
            res["people"][c] = {"frames": len(r["ratio"])}; continue
        ratio, pos = float(np.median(r["ratio"])), float(np.median(r["pos"]))
        res["people"][c] = {"frames": len(r["ratio"]), "size_x": round(ratio, 2), "off_by": round(pos, 3)}
        lo, hi = T["scale_ratio"]
        if not lo <= ratio <= hi: res["problems"].append(f"{c} is x{ratio:.2f} the size the scaled layout gives (allowed {lo}-{hi}): out of proportion with the room")
        if pos > T["scale_pos"]: res["flags"].append(f"{c} stands {pos * 100:.0f}% of the frame width from the place in the layout")
    return res


def sidecar(scene, shot):
    """The blockout's projection file for a shot's layout clip, or None."""
    if not shot.get("control"):
        return None
    from . import layout
    p = layout.source(scene, shot).with_suffix(".scale.json")
    return json.loads(p.read_text()) if p.exists() else None


def check_take(scene, shot, frames):
    """-> {"ok", "problems", "flags", "people": ..., "layout": ..., "camera": ...} or None when the film has no plan."""
    plan = load_plan(scene.P)
    if plan is None:
        return None
    T = scene.T; g = scene.bible.gallery(); chars = scene.shot_chars(shot); out = {"camera": camera_for(plan, shot), "problems": [], "flags": []}
    pp = people(frames, g, chars, plan, T); out["people"] = pp["pairs"]; out["problems"] += pp["problems"]; out["flags"] += pp["flags"]
    side = sidecar(scene, shot)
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
    if out["camera"]["overridden"] and not out["camera"]["why"]:
        out["flags"].append("the shot sets its own camera without saying why: the film camera is "
                            f"{plan['camera']['lens_mm']:.0f} mm at {plan['camera']['height_m']} m")
    out["ok"] = not out["problems"]; return out


def check_still(scene, spec, img):
    """The 'people' and 'room' checks on one picture. -> {"problems", "flags", "pairs", "room"} or None without a plan."""
    plan = load_plan(scene.P)
    if plan is None:
        return None
    seven = [img, img, img, img, img, img, img]; g = scene.bible.gallery(); chars = spec.get("chars", {})
    pp = people(seven, g, chars, plan, dict(scene.T), step=2); out = {"pairs": pp["pairs"], "problems": pp["problems"], "flags": pp["flags"]}
    sp = spec.get("_sidecar")
    if sp and pathlib.Path(sp).exists():      # a still made from a blocking: every face against the dummy it stands for, and against the room
        side = json.loads(pathlib.Path(sp).read_text()); sn = side["frames"]["0"]; side = dict(side, frames={str(i): sn for i in range(7)}); T = dict(scene.T)
        la = against_layout(seven, side, g, [c for c, v in chars.items() if v.get("face", True)], T); out["layout"] = la["people"]; out["problems"] += la["problems"]; out["flags"] += la["flags"]
        rm = room(seven, g, chars, plan, T, lambda i, f: {"cam": sn["cam"], "M": None, "eyes_m": {c: v["eye_m"] for c, v in sn["people"].items() if "eye_m" in v}}, step=2)
        out["room"] = rm["people"]; out["problems"] += rm["problems"]; out["flags"] += rm["flags"]
        return out
    pv = plate_view(scene, spec)
    if pv:      # the still stands on a plate from the blockout: how tall is each person against the room
        from .sets import Sets
        pim = cv2.imread(str(pv[0])); r = Sets(scene.P, scene.bible).register(img, pim, str(pv[0]))
        if r["inliers"] >= 25 and 0.8 <= (r["scale"] or 0) <= 2.5:
            rm = room(seven, g, chars, plan, dict(scene.T), lambda i, f: {"cam": pv[1], "M": r["M"], "size": (pim.shape[1], pim.shape[0])}, step=2)
            out["room"] = rm["people"]; out["problems"] += rm["problems"]; out["flags"] += rm["flags"]
    return out
