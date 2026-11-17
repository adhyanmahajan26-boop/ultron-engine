"""Stage: people put into a real room picture at their true size, drawn in place.

The room stays the photo it is. Its camera is calibrated (consistency.calib: horizon and camera height), which gives
the exact size of a person at any point of its floor. Each person is then DRAWN IN PLACE by the image edit model, in a
crop of the plate cut so that the figure should fill it, with the character's full-length master as the reference for
who they are and what they wear. The figure that comes back is MEASURED against the size the calibration demands at
the spot where its feet actually are; if it is off, the crop is re-cut by exactly that factor and the person is drawn
again. Then the master face is swapped on, the crop's exposure is brought back to the plate's (the model always shifts
it), and only the figure, with the soft shadow round it, is laid onto the untouched plate.

Why this and not pasting or grey dummies (Flat 1104, 17-18 Nov 2026): a pasted cut-out stands in a room like a paper
doll; a grey dummy handed to an edit over the whole frame came back an adult where a child sat, or twice, or not at
all, because nothing measured what came back. Here the edit model does what it is good at (a person who belongs in
the light, sits with weight, casts a shadow) and arithmetic does what it is bad at (size).

A still in the scene file:
  "BED_NIGHT": {"recipe": "stage", "plate": "loc:BEDROOM/night_lamp",
     "light": "night: warm light from the bedside lamp on the right, cool dim light from the window on the left",
     "people": [
       {"char": "NAINA", "at": [0.50, 0.905], "posture": "sitting", "on": "the foot end of the bed", "seat_m": 0.5, "facing": "camera", "doing": "her hands rest on her knees"},
       {"char": "KABIR", "at": [0.84, 0.80], "posture": "standing", "facing": "left", "doing": "he looks down at her"},
       {"char": "ISHAAN", "at": [0.16, 0.84], "posture": "standing", "facing": "camera", "holds": "DOLL"}]}
"at" is where the feet touch the floor in the picture (x, y as shares of width and height; y may be over 1 when the
feet are below the frame). For someone on a bed or sofa with the legs up ("sitting_up", "lying") it is the floor
point under them and "seat_m" is the height of what they are on. Postures: standing, sitting (on an edge, feet on the
floor), sitting_floor, sitting_up, kneeling, lying. People are drawn far ones first.

usage: python -m consistency.stage <film> <SCENE> <STILL> [--dry]      --dry: only the guide picture with each person's target box
"""
import json, pathlib, sys, time
import numpy as np, cv2
from . import cfg, calib as calib_mod, compose

MIN_SIDE = 220          # px of a 1024-wide plate: the smallest cut handed to the edit (a 160 px cut blown up six times was re-imagined every time; 300 px was kept as it is)
GATE = (0.92, 1.09)      # a drawn figure against the size the calibration demands: inside this it is accepted
LIMIT = (0.86, 1.16)     # the best of all tries outside this: the person failed, the still fails
POSTURE = {      # how high the top of the figure is above its base, as (base raise, own height) in terms of seat and the person's height h
    "standing": lambda h, seat: (0.0, h), "sitting": lambda h, seat: (0.0, seat + 0.52 * h), "sitting_floor": lambda h, seat: (0.0, 0.55 * h),
    "kneeling": lambda h, seat: (0.0, 0.74 * h), "sitting_up": lambda h, seat: (seat, 0.52 * h), "lying": lambda h, seat: (seat, 0.24),
}
WORDS = {"standing": "stands", "sitting": "sits on {on}, feet on the floor", "sitting_floor": "sits on the floor", "kneeling": "kneels on the floor, upright",
         "sitting_up": "sits up in {on}", "lying": "lies on {on}"}
FACING = {"camera": "facing the camera", "left": "turned a little toward the left of the picture, a three-quarter view with both eyes visible", "right": "turned a little toward the right of the picture, a three-quarter view with both eyes visible",
          "profile_left": "in profile, facing the left of the picture", "profile_right": "in profile, facing the right of the picture", "away": "seen from behind, back to the camera",
          "away_left": "seen from behind, turned a little to the left", "away_right": "seen from behind, turned a little to the right"}


def target(person, cal, plan_h, W, H):
    """Where a person's figure must be, from the calibration. -> {"top", "bottom" (rows, px), "cx", "span" (px),
    "width" (px), "top_m" (metres the figure rises above its base), "raise_m", "ipd_px" (eye distance the face must
    have, frame px), "head" (x, y px, for someone lying)}"""
    h = float(person.get("height_m") or plan_h); posture = person.get("posture", "standing"); seat = float(person.get("seat_m", 0.45))
    raise_m, own = POSTURE[posture](h, seat); x, y = person["at"]; top = cal.top(own, y, raise_m) * H; bottom = cal.row(y, raise_m) * H; span = bottom - top
    wide = {"standing": 0.42, "sitting": 0.62, "kneeling": 0.5, "sitting_floor": 0.95, "sitting_up": 0.9, "lying": 0}.get(posture, 0.5)
    width = h * cal.ppm(y) * H if posture == "lying" else span * wide; ipd = (0.063 if h >= 1.4 else 0.055) * cal.ppm(y) * H
    t = {"top": top, "bottom": bottom, "cx": x * W, "span": span, "width": width, "top_m": own, "raise_m": raise_m, "posture": posture, "height_m": h, "ipd_px": ipd}
    if posture == "lying":
        # "at" is the floor point under the HEAD, "seat_m" the height of the bed. The cut shows the bed round the head
        # (eight head-heights: about two metres), because a tighter cut is a blur of bedding blown up six times and the
        # edit then paints a new room instead of adding to this one (three tests, 18 Nov 2026). Sized by the face.
        hh = 0.24 * cal.ppm(y) * H; cy_ = cal.row(y, seat) * H - 0.45 * hh
        t.update(top=cy_ - 3.0 * hh, bottom=cy_ + 5.0 * hh, cx=x * W, span=8.0 * hh, width=8.0 * hh, head=(x * W, cy_))
    return t


def _crop_for(t, W, H, scale=1.0):
    """The part of the plate the person is drawn in: cut so that the figure should fill it (head just under the top
    edge, feet just above the bottom edge). scale: the correction factor from an earlier try."""
    side = max(t["span"] / 0.86, t["width"] / 0.8) * scale; cy = (t["top"] + t["bottom"]) / 2
    if t["posture"] == "lying": side = max(t["span"], t["width"]) * scale      # the box is already the bed round the head
    side = max(side, MIN_SIDE)      # never a cut so small that it is a blur when blown up: the edit paints a new room over a blur
    x0, y0, x1, y1 = t["cx"] - side / 2, cy - side / 2, t["cx"] + side / 2, cy + side / 2
    X0, Y0, X1, Y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    return [X0, Y0, X1, Y1], {"top": y0 < -2, "bottom": y1 > H + 2, "left": x0 < -2, "right": x1 > W + 2}


def _size(w, h, long=1024):
    """An edit size with the crop's shape, sides in steps of 64."""
    k = long / max(w, h); return max(384, int(round(w * k / 64)) * 64), max(384, int(round(h * k / 64)) * 64)


def _cut_words(t, cal, H, pos):
    """What the bottom edge of the frame cuts the figure at, in words (a foreground person whose feet are below the frame)."""
    if t["bottom"] <= H + 2: return ""
    up = (t["bottom"] - H) / max(1e-6, t["span"]) * t["top_m"]      # metres above the base where the frame ends
    part = "ankles" if up < 0.25 else "knees" if up < 0.62 else "hips" if up < 0.95 else "waist" if up < 1.15 else "chest"
    return f" The bottom edge of the picture cuts {pos} off at the {part}: nothing below the {part} is in the picture."


def prompt_for(bible, person, t, cut, light, style, n_refs, others):
    c = bible.chars[person["char"]]; who, pos, subj = c["who"], c["pos"], c["subj"]; posture = t["posture"]
    pose = WORDS[posture].format(on=person.get("on", "the bed" if posture in ("sitting_up", "lying") else "the edge of the bed"))
    if posture == "lying": pose = "lies in " + person.get("on", "the bed")
    face = FACING.get(person.get("facing", "camera"), person.get("facing", "facing the camera"))
    if posture == "sitting_up":
        # Only the upper body is asked for. Asked for a woman sitting up in bed with her legs stretched out, the edit drew a
        # new bed seen from its foot and sat her cross-legged on top of the covers (18 Nov 2026). From the waist up, in a
        # cut that shows the headboard behind her, it adds her to the bed that is there; the covers hide the rest anyway.
        return (f"Add {who} from the second picture into the first picture. {subj.capitalize()} {pose}, {FACING.get(person.get('facing', 'camera'), 'facing the camera')}.{(' ' + person['doing'].strip().rstrip('.') + '.') if person.get('doing') else ''} "
                f"Only {pos} upper body is in the picture, from the waist up: the top of {pos} head just under the top edge, and at the bottom edge the blanket covers {pos} from the waist down. {subj.capitalize()} wears exactly the clothes of the second picture. "
                f"{('It is ' + light.strip().rstrip('.') + '.') if light else ''} Keep the headboard, the pillows and everything else in the first picture exactly as it is, where it is. {style}").replace("  ", " ")
    frame = (f"{pos.capitalize()} whole figure is in the picture: the top of {pos} head just under the top edge" + (f", {pos} feet just above the bottom edge." if not cut else ".") + cut) if posture != "lying" else "The bed, the pillows and the furniture stay exactly where they are and the size they are."
    holds = f" {subj.capitalize()} holds {bible.spec['props'][person['holds']].get('desc', 'the ' + person['holds'].lower())} from the third picture in {pos} hands, exactly as it looks there." if person.get("holds") else ""
    doing = (" " + person["doing"].strip().rstrip(".") + ".") if person.get("doing") else ""
    keep = "Keep everything else in the first picture exactly as it is: the room, the furniture, the light" + (", and the people already there" if others else "") + "."
    if posture == "lying":      # what shows is the director's own words ("doing"); the engine only says where and that the bed stays
        return (f"Add {who} from the second picture into the first picture: {subj} lies asleep in {person.get('on', 'the bed')}, {pos} head on the pillow.{doing} {subj.capitalize()} is alone in the picture and fits the bed: the bed is two metres long. "
                f"{subj.capitalize()} wears exactly the clothes of the second picture. {('It is ' + light.strip().rstrip('.') + '.') if light else ''} Keep the bed, the pillows, the headboard and everything else in the first picture exactly as it is, where it is. {style}").replace("  ", " ")
    return (f"Add {who} from the second picture into the first picture. {subj.capitalize()} {pose}, {face}.{doing} {frame} {subj.capitalize()} wears exactly the clothes of the second picture.{holds} "
            f"{('It is ' + light.strip().rstrip('.') + '. The same light falls on ' + ('her' if subj == 'she' else 'him') + '.') if light else 'The light of the room falls on ' + ('her' if subj == 'she' else 'him') + '.'} {keep} {style}").replace("  ", " ")


def _gain(before, after, keep):
    """The exposure and colour shift the edit gave the whole crop, as one gain per channel, read where nothing was drawn
    (keep: 1 where the picture should be unchanged). after * gain is back in the plate's exposure."""
    k = keep > 0
    if k.sum() < 500: return np.ones(3, np.float32)
    return np.array([float(np.clip(np.median((before[..., c][k].astype(np.float32) + 6.0) / (after[..., c][k].astype(np.float32) + 6.0)), 0.4, 2.5)) for c in range(3)], np.float32)


def measure(before, after, t_in_crop, taken=None):
    """The figure the edit drew. The segmentation matte finds whole people (dark trousers on a dark floor included,
    which a before/after difference loses: first night test, 18 Nov 2026, measured a man as head-to-hips and shrank
    him); the difference only says which matte area is NEW. before, after: BGR at the same size. t_in_crop: the
    target box in these pixels. taken: 1 where people drawn earlier are (they are not the new figure).
    -> {"box", "mask" (uint8, the whole figure), "soft" (the matte, 0..1)} or None"""
    m = compose.matte(after)
    if m is None: return None
    solid = (m > 0.5).astype(np.uint8)
    if taken is not None: solid &= (cv2.dilate(taken, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    g = _gain(before, after, 1 - cv2.dilate(solid, np.ones((41, 41), np.uint8)))
    diff = np.abs(np.clip(after.astype(np.float32) * g, 0, 255) - before.astype(np.float32)).mean(2); changed = cv2.GaussianBlur(diff, (0, 0), 3) > 10
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid); best = None
    for k in range(1, n):
        x, y, w, h, a = [int(v) for v in st[k]]
        if a < 0.006 * solid.size: continue
        if changed[lab == k].mean() < 0.2: continue      # it was there before (a lamp, a pillow): not somebody new
        ox = min(x + w, t_in_crop[2]) - max(x, t_in_crop[0]); oy = min(y + h, t_in_crop[3]) - max(y, t_in_crop[1]); score = max(0, ox) * max(0, oy)
        if best is None or score > best[0]: best = (score, k, [x, y, x + w, y + h])
    if best is None or best[0] <= 0: return None
    mask = (lab == best[1]).astype(np.uint8)
    return {"box": best[2], "mask": mask, "soft": m * cv2.dilate(mask, np.ones((7, 7), np.uint8)), "gain": g, "changed": changed}


def tone_back(before, after, figure):
    """The edit model shifts the exposure and colour of the whole crop. Bring it back to the plate's: one gain per
    channel read where the figure is NOT (white balance and exposure), then the slow left-over difference in
    brightness only, kept small. Per-channel local ratios in dark rooms tinted people purple (first night test)."""
    bg = (cv2.dilate(figure, np.ones((41, 41), np.uint8)) == 0).astype(np.float32); g = _gain(before, after, bg)
    out = np.clip(after.astype(np.float32) * g, 0, 255); s = max(15.0, 0.06 * max(before.shape[:2])); wb = cv2.GaussianBlur(bg, (0, 0), s) + 1e-3
    la = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32) * bg, (0, 0), s) / wb; lb = cv2.GaussianBlur(cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) * bg, (0, 0), s) / wb
    r = np.clip((la + 8.0) / (lb + 8.0), 0.75, 1.33); r = np.where(cv2.GaussianBlur(bg, (0, 0), s) > 0.02, r, 1.0)[..., None]
    return np.clip(out * r, 0, 255).astype(np.uint8)


def shadow_of(before, toned, figure):
    """What the person darkens around them (the shadow on the floor and the wall the edit drew): a soft map, 1 = no
    change, down to 0.5, fading out away from the figure. Multiplied into the plate, so the person stands IN the room."""
    lb = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 5) + 6.0; la = cv2.GaussianBlur(cv2.cvtColor(toned, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 5) + 6.0
    r = np.clip(la / lb, 0.5, 1.0); r = np.where(r > 0.93, 1.0, r)      # only real darkening
    ys, xs = np.nonzero(figure); reach = max(12, int(0.22 * (ys.max() - ys.min() + 1))) | 1
    near = cv2.GaussianBlur(cv2.dilate(figure, np.ones((reach, reach), np.uint8)).astype(np.float32), (0, 0), reach / 3.0)
    return cv2.GaussianBlur(1.0 - (1.0 - r) * near, (0, 0), 2)


def _detect_turned(img):
    """Faces in a picture, also those lying on their side (the detector misses a face turned a quarter round): the
    picture is looked at as it is and turned a quarter either way; everything comes back in the picture's own
    coordinates. For people lying down."""
    from . import facefix as ff
    H, W = img.shape[:2]; out = list(ff.detect_kps(img))
    for code, back in ((cv2.ROTATE_90_CLOCKWISE, lambda q: np.stack([q[:, 1], H - 1 - q[:, 0]], 1)), (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda q: np.stack([W - 1 - q[:, 1], q[:, 0]], 1))):
        for d in ff.detect_kps(cv2.rotate(img, code)):
            k = back(d["kps"]).astype(np.float32); x0, y0, x1, y1 = d["box"]; c = back(np.float32([[x0, y0], [x1, y1]])); bx = [float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())]
            if any(min(bx[2], o["box"][2]) - max(bx[0], o["box"][0]) > 0.5 * (bx[2] - bx[0]) and min(bx[3], o["box"][3]) - max(bx[1], o["box"][1]) > 0.5 * (bx[3] - bx[1]) for o in out): continue      # the same face, found already
            out.append(dict(d, kps=k, box=bx, turned=True))
    return out


def _face_of(dets, fig_box, want_ipd, head=None):
    """The new person's own face among the faces found in the crop: inside the figure, of a believable size for it
    (not the doll in their hands, not somebody behind), the largest of those. head: (x, y) in the crop for someone
    lying down, whose face is wherever the head is: the believable face nearest to it."""
    if head is not None:
        near = [(float(np.hypot((d["kps"][0][0] + d["kps"][1][0]) / 2 - head[0], (d["kps"][0][1] + d["kps"][1][1]) / 2 - head[1])), d) for d in dets]
        near = [q for q in near if q[0] < 14 * want_ipd and 0.3 <= max(float(np.linalg.norm(q[1]["kps"][1] - q[1]["kps"][0])), 1.0) / max(1.0, want_ipd) <= 3.5]
        return min(near, key=lambda q: q[0])[1] if near else None
    ok = []
    for d in dets:
        ex, ey = (d["kps"][0] + d["kps"][1]) / 2; ipd = float(np.linalg.norm(d["kps"][1] - d["kps"][0])); size = max(ipd, 0.95 * float(np.linalg.norm((d["kps"][3] + d["kps"][4]) / 2 - (d["kps"][0] + d["kps"][1]) / 2)))
        if not (fig_box[0] <= ex <= fig_box[2] and fig_box[1] <= ey <= fig_box[1] + 0.45 * (fig_box[3] - fig_box[1])): continue
        if not 0.55 <= size / max(1.0, want_ipd) <= 1.9: continue
        ok.append((size, d))
    return max(ok, key=lambda q: q[0])[1] if ok else None


def _ratio(got, t, person, cal, box, k, clipped, H, eh, after=None):
    """A drawn figure against the size the calibration demands. -> (ratio or None when it could not be measured,
    figure box in the frame [x0, top, x1, bottom])"""
    X0, Y0 = box[0], box[1]; kx, ky = k; gx0, gy0, gx1, gy1 = got["box"]; top_f, bot_f = Y0 + gy0 / ky, Y0 + gy1 / ky; cut_bottom = clipped["bottom"] and gy1 >= eh - 4
    figbox = [round(X0 + gx0 / kx), round(top_f), round(X0 + gx1 / kx), round(bot_f)]
    if t["posture"] == "lying":
        # Under a blanket the matte takes the bed with the person, and a body lying away from the camera is foreshortened:
        # the one thing with a known size is the face. No face found (turned away, covered): not measured, and said so.
        from . import facefix as ff
        try: dets = _detect_turned(after) if after is not None else []
        except Exception: dets = []
        hx, hy = (t["head"][0] - X0) * kx, (t["head"][1] - Y0) * ky; want = t["ipd_px"] * ky; near = [d for d in dets if np.hypot((d["kps"][0][0] + d["kps"][1][0]) / 2 - hx, (d["kps"][0][1] + d["kps"][1][1]) / 2 - hy) < 14 * want and 0.2 <= ff.face_size(d) / want <= 5.0]
        if not near: return None, figbox
        d = min(near, key=lambda q: np.hypot((q["kps"][0][0] + q["kps"][1][0]) / 2 - hx, (q["kps"][0][1] + q["kps"][1][1]) / 2 - hy)); return float(ff.face_size(d) / want), figbox
    if t["posture"] == "sitting_up":      # the legs lie along the bed, under covers: the head's height above the seat is what the calibration fixes
        return float((t["bottom"] - top_f) / max(1.0, t["span"])), figbox
    if cut_bottom:      # the feet are below the frame: the head's height above the frame's bottom edge is what can be compared
        return float((H - top_f) / max(1.0, H - t["top"])), figbox
    # the size the calibration demands WHERE THE FEET ACTUALLY ARE (a figure drawn a little nearer must be a little larger)
    fy = bot_f / H if t["raise_m"] == 0 else person["at"][1]; want = (cal.row(fy, t["raise_m"]) - cal.top(t["top_m"], fy, t["raise_m"])) * H
    return float((bot_f - top_f) / max(1.0, want)), figbox


def draw_person(scene, base, person, cal, light, style, work, log=print, tries=4, others=False, taken=None):
    """One person drawn into the picture `base` (BGR, frame size). taken: uint8 frame-size mask of the people already
    drawn. -> (new picture, record, the new person's mask at frame size). record["ok"] is False when no try came inside
    LIMIT (the picture is then returned unchanged)."""
    from . import imagegen, facefix as ff, faces, scale
    b = scene.bible; H, W = base.shape[:2]; cid = person["char"]; plan = scale.load_plan(scene.P) or {}; c = b.chars[cid]
    h = scale.height_of(plan, cid) or float(person.get("height_m") or 1.65); t = target(person, cal, h, W, H)
    cos = person.get("costume") or (scene.cast.get(cid) if isinstance(scene.cast.get(cid), str) else None)
    back = person.get("facing", "camera").startswith("away"); ref = b.M / cid / f"body_{cos}{'_back' if back else ''}.png"
    if not ref.exists(): ref = b.M / cid / f"body_{cos}.png"
    if not ref.exists(): ref = b.M / cid / f"costume_{cos}.png" if cos and (b.M / cid / f"costume_{cos}.png").exists() else b.seed(cid)
    rec = {"char": cid, "posture": t["posture"], "target": {k: round(float(t[k]), 1) for k in ("top", "bottom", "cx", "span")}, "tries": [], "ok": False, "ref": ref.name}
    scale_k = 1.0; best = None; unread = None; taken = taken if taken is not None else np.zeros((H, W), np.uint8)
    for n in range(tries):
        box, clipped = _crop_for(t, W, H, scale_k); X0, Y0, X1, Y1 = box; cw, ch = X1 - X0, Y1 - Y0
        if cw < 48 or ch < 48: rec["problem"] = f"{cid} would be too small or outside the picture here"; break
        ew, eh = _size(cw, ch); before = cv2.resize(base[Y0:Y1, X0:X1], (ew, eh), interpolation=cv2.INTER_LANCZOS4); kx, ky = ew / cw, eh / ch
        bp = work / f"{cid}.try{n}.in.png"; ap = work / f"{cid}.try{n}.out.png"; cv2.imwrite(str(bp), before)
        cut = _cut_words(t, cal, H, c["pos"]); pr = prompt_for(b, dict(person, holds=None), t, cut, light, style, 2, others)
        try: imagegen.edit([bp, ref], pr + ("" if n < 2 else " Natural unretouched skin."), ap, size=f"{ew}x{eh}", log=lambda *_: None)
        except Exception as e:
            rec["tries"].append({"n": n, "error": str(e)[:160]}); continue
        after = cv2.resize(cv2.imread(str(ap)), (ew, eh)); tin = [(t["cx"] - t["width"] / 2 - X0) * kx, (t["top"] - Y0) * ky, (t["cx"] + t["width"] / 2 - X0) * kx, (t["bottom"] - Y0) * ky]
        tk = cv2.resize(taken[Y0:Y1, X0:X1], (ew, eh), interpolation=cv2.INTER_NEAREST); got = measure(before, after, tin, tk)
        if got is None:
            rec["tries"].append({"n": n, "crop": box, "found": False}); log(f"[stage] {cid} try {n}: nobody new found in the edit"); continue
        try:      # one person was asked for: two faces in the new figure means the edit drew two (first lying test: two women in the bed)
            gx0, gy0, gx1, gy1 = got["box"]; mx_, my_ = 0.06 * (gx1 - gx0), 0.06 * (gy1 - gy0); want_f = t["ipd_px"] * ky
            twice = [d for d in (_detect_turned(after) if t["posture"] == "lying" else ff.detect_kps(after)) if gx0 - mx_ <= (d["kps"][0][0] + d["kps"][1][0]) / 2 <= gx1 + mx_ and gy0 - my_ <= (d["kps"][0][1] + d["kps"][1][1]) / 2 <= gy1 + my_
                     and tk[int(min(eh - 1, max(0, (d["kps"][0][1] + d["kps"][1][1]) / 2))), int(min(ew - 1, max(0, (d["kps"][0][0] + d["kps"][1][0]) / 2)))] == 0 and ff.face_size(d) >= 0.45 * want_f]
        except Exception: twice = []
        if len(twice) >= 2:
            rec["tries"].append({"n": n, "crop": box, "two_people": True}); log(f"[stage] {cid} try {n}: the edit drew two people where one was asked for: thrown away"); scale_k *= 0.94; continue
        ratio, figbox = _ratio(got, t, person, cal, box, (kx, ky), clipped, H, eh, after)
        if ratio is None:      # nothing with a known size to read on this try (lying, the face covered or turned away)
            rec["tries"].append({"n": n, "crop": box, "size": f"{ew}x{eh}", "figure": figbox, "size_x": None})
            log(f"[stage] {cid} try {n}: drawn, but lying with no face to read: the size of this try cannot be measured")
            if unread is None: unread = (1.0, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox)
            scale_k *= 0.95; continue      # a slightly different cut, so the next try is not the same drawing
        rec["tries"].append({"n": n, "crop": box, "size": f"{ew}x{eh}", "figure": figbox, "size_x": round(ratio, 3)})
        log(f"[stage] {cid} try {n}: figure x{ratio:.2f} the size the room demands" + (" (accepted)" if GATE[0] <= ratio <= GATE[1] else ""))
        if best is None or abs(np.log(ratio)) < abs(np.log(best[0])): best = (ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox)
        if GATE[0] <= ratio <= GATE[1]: break
        scale_k *= float(np.clip(1.0 / ratio, 0.6, 1.7))      # too large by x: a crop larger by x makes the same drawing that much smaller in the room
    if best is None and unread is not None:      # no try could be measured at all: the first is taken as drawn, and the still says so
        best = unread; rec["unmeasured"] = True
    if best is None or not LIMIT[0] <= best[0] <= LIMIT[1]:
        small = t["posture"] != "lying" and max(t["span"] / 0.86, t["width"] / 0.8) < MIN_SIDE
        rec["problem"] = rec.get("problem") or ((f"{cid} could not be drawn at the right size in {len(rec['tries'])} tries (best x{best[0]:.2f})" if best else f"{cid} was not drawn by the edit in {len(rec['tries'])} tries")
                                                 + (f": at about {t['span']:.0f} px tall {c['subj']} is too small in this picture to be drawn in place. Stage {('her' if c['subj'] == 'she' else 'him')} nearer the camera or use a closer \"frame\"" if small else ""))
        return base, rec, None
    ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox = best; X0, Y0, X1, Y1 = box
    # ---- the thing in their hands. Its own master picture, cut out, is laid on the person at its real size and in the
    # light the person stands in: described in words a 35 cm doll came out 60 cm three times, and with its master as a
    # second picture (or its description in the prompt) the doll's plaits grew on the boy.
    if person.get("holds"):
        pid = person["holds"]; pspec = b.spec["props"][pid]; desc = pspec.get("desc", "the " + pid.lower()); pname = pspec.get("name", "the " + pid.lower().replace("_", " ")); where = person.get("holds_at", "chest")
        size_m = float(pspec.get("size_m") or 0.26 * h); px_per_m = cal.ppm(person["at"][1]) * H * ky; ys, xs = np.nonzero(got["mask"]); y0f, y1f = int(ys.min()), int(ys.max()); hf = y1f - y0f + 1; done = None
        try: fd = _face_of(ff.detect_kps(after), got["box"], scale.ipd_m(h) * px_per_m)
        except Exception: fd = None
        ztop = int(fd["box"][3] + 0.35 * (fd["box"][3] - fd["box"][1])) if fd is not None else int(y0f + 0.24 * hf); zbot = int(y0f + 0.86 * hf)
        zone = np.zeros(after.shape[:2], np.float32); zone[ztop:zbot] = 1.0; zone = cv2.GaussianBlur(zone, (0, 0), max(4.0, 0.025 * hf))      # only hands and trunk may change: the head, the hair and the feet stay the accepted drawing
        pm = cv2.imread(str(b.prop(pid))); pa = compose.matte(pm)
        if pa is None or not (pa > 0.5).any():
            rec["holds"] = {"prop": pid, "ok": False}; rec["prop_problem"] = f"{cid}: the {pid.lower()} could not be cut out of its master picture"
        else:
            pys, pxs = np.nonzero(pa > 0.5); px0, px1, py0, py1 = pxs.min(), pxs.max() + 1, pys.min(), pys.max() + 1; kk = size_m * px_per_m / max(py1 - py0, px1 - px0)
            cut = cv2.resize(pm[py0:py1, px0:px1], None, fx=kk, fy=kk, interpolation=cv2.INTER_AREA).astype(np.float32); ca = np.clip((cv2.resize(pa[py0:py1, px0:px1], (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_AREA) - 0.3) / 0.5, 0, 1); ph_, pw_ = cut.shape[:2]
            # the light of the room, read off the person: how the drawn figure differs from their studio-lit master, per colour
            gn = np.full(3, 0.6, np.float32)
            try:
                bm = b.body(cid, cos, back); mm = cv2.imread(str(bm), cv2.IMREAD_UNCHANGED) if bm else None
                if mm is not None and mm.shape[2] == 4: gn = np.array([float(np.clip((np.median(after[..., c_][got["mask"] > 0]) + 2.0) / (np.median(mm[..., c_][mm[..., 3] > 128]) + 2.0), 0.03, 1.5)) for c_ in range(3)], np.float32)
            except Exception: pass
            lit = np.clip(cut * gn, 0, 255)

            def lay(k):
                """The prop laid onto the picture. -> (picture, its box)"""
                if where in ("side", "left", "right"):      # hanging from one hand beside the body: the hand is about half way down a standing figure
                    ty = int(y0f + (0.48 + 0.02 * k) * hf); rows_ = (ys >= ty) & (ys <= ty + max(4, ph_ // 3)); bx0, bx1 = (int(xs[rows_].min()), int(xs[rows_].max())) if rows_.any() else (int(got["box"][0]), int(got["box"][2]))
                    tx = int(bx0 - 0.68 * pw_) if where == "left" else int(bx1 - 0.32 * pw_)
                else:
                    fx_ = xs[(ys >= ztop) & (ys <= zbot)]; ty = int(min(ztop + (0.02 + 0.05 * k) * hf, y0f + 0.62 * hf - ph_)); tx = int((np.median(fx_) if len(fx_) else (got["box"][0] + got["box"][2]) / 2) - pw_ / 2)
                ty = max(0, min(ty, after.shape[0] - ph_)); tx = max(0, min(tx, after.shape[1] - pw_)); pic = after.copy().astype(np.float32)
                pic[ty:ty + ph_, tx:tx + pw_] = pic[ty:ty + ph_, tx:tx + pw_] * (1 - ca[..., None]) + lit * ca[..., None]; return pic, (tx, ty)

            if where in ("side", "left", "right"):
                # Beside the body nothing has to be drawn at all: the prop goes BEHIND the person, whose own hand and hip
                # stay in front of it. No edit touches it, so it is the master's prop in every shot.
                pic, (tx, ty) = lay(0); pa_ = np.clip(got["soft"], 0, 1)[..., None]; mix = np.clip(pic * (1 - pa_) + after.astype(np.float32) * pa_, 0, 255).astype(np.uint8)
                full = np.zeros(after.shape[:2], np.float32); full[ty:ty + ph_, tx:tx + pw_] = ca; got = dict(got, mask=cv2.bitwise_or(got["mask"], (full > 0.5).astype(np.uint8)), soft=np.maximum(got["soft"], full))
                after = mix; rec["holds"] = {"prop": pid, "ok": True, "how": "laid behind the hand, no edit"}; rec["prop_tries"] = [{"n": 0, "prop_m": round(size_m, 2), "kept": 1.0}]
                log(f"[stage] {cid}: {pid.lower()} at {c['pos']} side, {size_m:.2f} m, as its master (no edit)")
            else:
                pp_in = work / f"{cid}.prop.in.png"; cv2.imwrite(str(pp_in), after)
                for k in range(3):
                    pic, (tx, ty) = lay(k); hint = np.clip(pic, 0, 255).astype(np.uint8); src_p = work / f"{cid}.prop{k}.in.png"; cv2.imwrite(str(src_p), hint); pp_out = work / f"{cid}.prop{k}.out.png"
                    # Only the picture with the prop already on it goes to the edit, and the prop is called by its plain name.
                    pr = (f"{c['who'].capitalize()} holds {pname} that is in front of {c['pos']} chest with both hands. Draw only {c['pos']} hands and forearms round {pname} so that {c['subj']} really holds it against {c['pos']} body. "
                          f"Keep {pname} exactly as it is: the same place, the same size, the same look. Change nothing else: the same {c['who'].replace('the ', '')}, the same face, the same hair, the same clothes, in the same place at the same size, the same room and the same light. {style}")
                    try: imagegen.edit([src_p], pr, pp_out, size=f"{ew}x{eh}", log=lambda *_: None)
                    except Exception as e:
                        rec.setdefault("prop_tries", []).append({"n": k, "error": str(e)[:160]}); continue
                    a2 = cv2.resize(cv2.imread(str(pp_out)), (ew, eh)); a2 = np.clip(a2.astype(np.float32) * _gain(after, a2, (cv2.dilate(got["mask"], np.ones((41, 41), np.uint8)) == 0).astype(np.uint8)), 0, 255).astype(np.uint8)
                    # is the prop still the prop that was laid on? Its pattern, not its brightness (the edit may relight it): correlation of the two inside its outline
                    solid_ = ca > 0.6; ga = cv2.GaussianBlur(cv2.cvtColor(a2, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)[ty:ty + ph_, tx:tx + pw_][solid_]; gh = cv2.GaussianBlur(cv2.cvtColor(hint, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)[ty:ty + ph_, tx:tx + pw_][solid_]
                    kept = float(np.corrcoef(ga, gh)[0, 1]) if len(ga) > 50 and ga.std() > 1 and gh.std() > 1 else 0.0
                    d = cv2.GaussianBlur(np.abs(a2.astype(np.float32) - after.astype(np.float32)).mean(2), (0, 0), 2) * zone * cv2.dilate(got["mask"], np.ones((31, 31), np.uint8)); ch = d > 18; m_ = int(0.2 * max(pw_, ph_))
                    ch[max(0, ty - m_):ty + ph_ + m_, max(0, tx - m_):tx + pw_ + m_] = False; spill = float(ch.sum() / max(1, solid_.sum()))      # what changed beyond the prop's own place: hands and forearms may, a second prop may not
                    mix = (after.astype(np.float32) * (1 - zone[..., None]) + a2.astype(np.float32) * zone[..., None]).astype(np.uint8)
                    try: stays = measure(before, mix, got["box"], tk)
                    except Exception: stays = None
                    r2 = _ratio(stays, t, person, cal, box, (kx, ky), clipped, H, eh, mix) if stays else None
                    if r2 and r2[0] is None: r2 = (ratio, r2[1])
                    rec.setdefault("prop_tries", []).append({"n": k, "size_x": round(r2[0], 3) if r2 else None, "prop_m": round(size_m, 2), "kept": round(kept, 2), "spill": round(spill, 2)})
                    log((f"[stage] {cid}: {pid.lower()} try {k}: {size_m:.2f} m, its pattern kept {kept:.2f}, {spill:.1f}x its area changed around it, the figure x{r2[0]:.2f}") if r2 else f"[stage] {cid}: {pid.lower()} try {k}: the figure was lost")
                    if r2 is not None and GATE[0] - 0.03 <= r2[0] <= GATE[1] + 0.03 and kept >= 0.5 and spill <= 2.5:
                        done = (mix, stays, r2); break
                rec["holds"] = {"prop": pid, "ok": done is not None}
                if done is not None: after, got, (ratio, figbox) = done[0], done[1], done[2]
                else: rec["prop_problem"] = f"{cid}: the {pid.lower()} could not be put in {c['pos']} hands as it is without changing {c['pos']} own size ({len(rec.get('prop_tries', []))} tries)"
    if person.get("covered"):
        # "covered": "the grey blanket is pulled up to her chin": one small change to the accepted picture. Asked for in
        # the same edit that draws the person, the covers are ignored (she lies on top of them every time).
        cv_in = work / f"{cid}.cover.in.png"; cv_out = work / f"{cid}.cover.out.png"; cv2.imwrite(str(cv_in), after)
        try:
            imagegen.edit([cv_in], f"{person['covered'].strip().rstrip('.').capitalize()}. Change nothing else: the same {c['who'].replace('the ', '')}, the same face, {c['pos']} head in the same place and the same size, the same bed, the same room, the same light. {style}", cv_out, size=f"{ew}x{eh}", log=lambda *_: None)
            a3 = cv2.resize(cv2.imread(str(cv_out)), (ew, eh)); g3 = measure(before, a3, got["box"], tk); r3 = _ratio(g3, t, person, cal, box, (kx, ky), clipped, H, eh, a3) if g3 else None
            okc = r3 is not None and (r3[0] is None or GATE[0] - 0.05 <= r3[0] <= GATE[1] + 0.05) if t["posture"] != "lying" else (r3 is not None and r3[0] is not None and GATE[0] - 0.06 <= r3[0] <= GATE[1] + 0.06)
            rec["covered"] = {"ok": bool(okc), "size_x": round(r3[0], 3) if (r3 and r3[0] is not None) else None}
            log(f"[stage] {cid}: covers: {'kept the size' if okc else 'changed the person, left as drawn without them'}" + (f" (x{r3[0]:.2f})" if (r3 and r3[0] is not None) else ""))
            if okc: after, got = a3, g3; ratio = r3[0] if r3[0] is not None else ratio; figbox = r3[1]
        except Exception as e: rec["covered"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}
        if not rec["covered"].get("ok"): rec["cover_problem"] = f"{cid}: the covers could not be drawn over {c['pos']} body without changing {c['pos']} size"
    fig = got["mask"]; want_ipd = scale.ipd_m(h) * cal.ppm(person["at"][1]) * H * ky; swapped = False
    if t["posture"] in ("lying", "sitting_up") and got.get("changed") is not None:      # the covers over the body, the dent in the pillow: what changed inside the person's own box belongs to them
        gx0_, gy0_, gx1_, gy1_ = got["box"]; mw_, mh_ = 0.25 * (gx1_ - gx0_), 0.25 * (gy1_ - gy0_); bx = [int(gx0_ - mw_), int(gy0_ - 0.1 * mh_), int(gx1_ + mw_), int(gy1_ + mh_)]
        rect = np.zeros(fig.shape, np.uint8); rect[max(0, bx[1]):max(0, bx[3]), max(0, bx[0]):max(0, bx[2])] = 1
        extra = cv2.morphologyEx((got["changed"] & (rect > 0) & (tk == 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); fig = cv2.bitwise_or(fig, extra)
        got = dict(got, mask=fig, soft=np.maximum(got["soft"], cv2.GaussianBlur(extra.astype(np.float32), (0, 0), 5)))
    head_c = ((t["head"][0] - X0) * kx, (t["head"][1] - Y0) * ky) if t.get("head") else None; _dets = _detect_turned if t["posture"] == "lying" else ff.detect_kps
    if not back:      # the master face, and how like the master it is, measured here where the face is large
        try:
            g = b.gallery(); f = _face_of(_dets(after), got["box"], want_ipd, head_c)
            if f is not None and cid in g.mean:
                # Detail carried over from the drawn face brings the drawn face's features back with it (measured on this
                # scene: 0.68 without, 0.40 with 0.8). The swap is 256 px, so a face under about 200 px needs none.
                detail = 0.0 if (f["box"][2] - f["box"][0]) <= 200 else 0.35; src = {cid: ff.source_vec(g, cid, "hyperswap")}
                after = ff.fix_frame(after.copy(), {cid: f}, src, "hyperswap", detail, 40.0); swapped = True; f2 = _face_of(_dets(after), got["box"], want_ipd, head_c)
                if f2 is not None and g.sim(f2["emb"], cid) < scene.T["still_id"]:      # once more on its own result: a little closer each time
                    again = ff.fix_frame(after.copy(), {cid: f2}, src, "hyperswap", detail, 40.0); f3 = _face_of(_dets(again), got["box"], want_ipd, head_c)
                    if f3 is not None and g.sim(f3["emb"], cid) > g.sim(f2["emb"], cid): after, f2 = again, f3
                if f2 is not None:
                    k_ = f2["kps"]; ipd_ = float(np.linalg.norm(k_[1] - k_[0])) + 1e-6; rec["identity"] = round(float(g.sim(f2["emb"], cid)), 3); rec["face_px_in_crop"] = round(float(f2["box"][2] - f2["box"][0]))
                    rec["yaw"] = round(float((k_[2][0] - (k_[0][0] + k_[1][0]) / 2) / ipd_), 2); rec["face_readable"] = bool(abs(rec["yaw"]) <= scene.T["yaw_max"])
                    others = {o: round(float(g.sim(f2["emb"], o)), 3) for o in g.mean if o != cid}; rec["next_best"] = max(others.values()) if others else None
        except Exception as e: rec["face_note"] = f"face not locked ({type(e).__name__}: {e})"
    toned = tone_back(before, after, cv2.bitwise_or(fig, tk)); cw, ch = X1 - X0, Y1 - Y0
    # In a dark room the edit still draws a well-exposed person: a boy in pale pyjamas glowing at the foot of a bed that
    # moonlight barely reaches. Nobody is three times as bright as the brightest tenth of what stands round them unless
    # a light is on them, so the figure is brought down to that. "exposure": 0.7 on the person sets it by hand.
    try:
        lum_ = lambda im_: cv2.cvtColor(im_, cv2.COLOR_BGR2GRAY).astype(np.float32); figm = fig > 0; room_ = cv2.dilate(cv2.bitwise_or(fig, tk), np.ones((41, 41), np.uint8)) == 0
        if figm.sum() > 200 and room_.sum() > 2000:
            fm_ = float(np.median(lum_(toned)[figm])); cap_ = 3.0 * float(np.percentile(lum_(before)[room_], 90)) + 12.0
            ex = float(person["exposure"]) if person.get("exposure") else min(1.0, cap_ / max(1.0, fm_))
            if ex < 0.97 or person.get("exposure"):
                toned = np.clip(toned.astype(np.float32) * ex, 0, 255).astype(np.uint8); rec["exposure"] = round(ex, 2)      # only the figure is laid onto the plate, so only the figure is changed by this
    except Exception as e: rec["exposure_note"] = f"{type(e).__name__}: {e}"
    alpha = np.maximum(got["soft"], cv2.GaussianBlur(cv2.erode(fig, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)); alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), 1.2), 0, 1)
    sh = shadow_of(before, toned, fig) if person.get("shadow", True) else np.ones(fig.shape, np.float32)
    edge = np.zeros(fig.shape, np.float32); m_ = max(8, int(0.07 * min(fig.shape))); edge[m_:-m_, m_:-m_] = 1.0; edge = cv2.GaussianBlur(edge, (0, 0), m_ / 2.0); sh = 1.0 - (1.0 - sh) * edge      # no shadow reaches the edge of the cut
    small = cv2.resize(toned, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32); al = cv2.resize(alpha, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]; sh = cv2.resize(sh, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
    free = (1.0 - cv2.resize(cv2.dilate(tk, np.ones((5, 5), np.uint8)).astype(np.float32), (cw, ch)))[..., None]      # nobody's shadow is painted over a person who is already there
    out = base.astype(np.float32); reg = out[Y0:Y1, X0:X1]; reg = reg * (1 - free * (1 - sh)); out[Y0:Y1, X0:X1] = reg * (1 - al) + small * al
    mask = np.zeros((H, W), np.uint8); mask[Y0:Y1, X0:X1] = (cv2.resize(fig, (cw, ch), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    ys, xs = np.nonzero(fig); top_rows = ys <= ys.min() + 0.13 * (ys.max() - ys.min() + 1); rec["head_x"] = round(float(X0 + xs[top_rows].mean() / kx), 1)
    rec.update(ok=True, size_x=round(ratio, 3), used_try=n, face_swapped=bool(swapped), figure=figbox, crop=box)
    if rec.get("prop_problem") or rec.get("cover_problem"): rec["problem"] = rec.get("prop_problem") or rec.get("cover_problem")
    return np.clip(out, 0, 255).astype(np.uint8), rec, mask


def sidecar(people, recs, cal, plan, W, H):
    """The staged still as a layout record, in the form the size checks read (the same as a blockout's projection
    file): where each person's head, eyes and feet are and how large the face must be. The place is where the figure
    was actually drawn; the SIZE is what the calibration demands there. No lens is known, so "cam" is empty."""
    from . import scale
    out = {"size": [W, H], "source": "stage", "calib": {"horizon_y": cal.yh, "cam_height_m": cal.hc}, "people": {}, "frames": {"0": {"cam": None, "people": {}}}}
    for p, r in zip(people, recs):
        if not r.get("ok"): continue
        cid = p["char"]; h = scale.height_of(plan, cid) or float(p.get("height_m") or 1.65); t = target(p, cal, h, W, H); posture = t["posture"]; seat = float(p.get("seat_m", 0.45))
        x0, top, x1, bot = r["figure"]; cut = bot >= H - 3
        fy = p["at"][1] if (t["raise_m"] or cut) else bot / H      # the floor row the person stands on
        top_y = cal.top(t["top_m"], fy, t["raise_m"]); k = cal.ppm(fy)
        out["people"][cid] = {"height_m": h}
        out["frames"]["0"]["people"][cid] = {"in_front": True, "posture": posture, "top_y": round(top_y, 4), "feet_y": round(fy, 4), "feet": [round((x0 + x1) / 2 / W, 4), round(fy, 4)],
                                             "eye": [round(r.get("head_x", (x0 + x1) / 2) / W, 4), round(top_y + 0.06 * h * k, 4)], "eye_m": round(scale.eye_m(h, posture if posture in ("standing", "sitting", "sitting_up", "lying") else "sitting", seat), 3),
                                             "ipd_px": round(scale.ipd_m(h) * k * H, 2), "drawn": {"figure": r["figure"], "size_x": r["size_x"]}}
    return out


def guide(plate, cal, people, plan, out):
    """The plate with each person's target box: where the calibration puts them, before anything is drawn."""
    from . import scale
    im = cv2.imread(str(plate)) if not isinstance(plate, np.ndarray) else plate.copy(); H, W = im.shape[:2]
    if im.mean() < 60: im = np.clip(im.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
    for p in people:
        t = target(p, cal, scale.height_of(plan, p["char"]) or 1.65, W, H); x0, x1 = int(t["cx"] - t["width"] / 2), int(t["cx"] + t["width"] / 2)
        cv2.rectangle(im, (x0, int(t["top"])), (x1, int(t["bottom"])), (0, 255, 255), 2); cv2.circle(im, (int(p["at"][0] * W), int(min(H - 2, p["at"][1] * H))), 4, (0, 80, 255), -1)
        cv2.putText(im, f"{p['char']} {t['posture']} {t['height_m']:.2f} m", (x0, max(12, int(t["top"]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); return out


def build(scene, name, spec, out, log=print, dry=False):
    """A staged still. -> report {"ok", "problems", "people": [records], "chars", "calib", "plate", "guide"}"""
    from .stills import resolve
    from . import scale
    plate_p, prov = resolve(scene, spec["plate"]); lid = spec["plate"].replace("loc:", "").partition("/")[0]
    cal = calib_mod.load(scene.P, lid) if not spec.get("calib") else calib_mod.Calib(**spec["calib"])
    if cal is None:
        raise ValueError(f"the plate {spec['plate']} is not calibrated: python -m consistency.calib <film> solve {lid} --ref what:height_m:floor_y:top_y (two things of known height on its floor), see docs/STAGE.md")
    base = cv2.resize(cv2.imread(str(plate_p)), (cfg.W, cfg.H), interpolation=cv2.INTER_AREA); H, W = base.shape[:2]; plan = scale.load_plan(scene.P) or {}
    if spec.get("frame"):      # a closer framing from the same camera: a part of the plate [x0, y0, x1, y1] (shares), made the whole picture. "at" then means this picture.
        x0, y0, x1, y1 = [float(v) for v in spec["frame"]]; y1 = min(1.0, y0 + (x1 - x0))      # the same shape as the plate (shares of width and height, so equal spans)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or (x1 - x0) < 0.45:
            raise ValueError(f"still {name}: \"frame\" {spec['frame']} must lie inside the plate and be at least 0.45 of its width (closer than that the room goes soft; a close-up of one face is the compose recipe)")
        base = cv2.resize(base[int(round(y0 * H)):int(round(y1 * H)), int(round(x0 * W)):int(round(x1 * W))], (W, H), interpolation=cv2.INTER_LANCZOS4)
        cal = calib_mod.Calib((cal.yh - y0) / (y1 - y0), cal.hc, **dict(cal.info, frame=[x0, y0, x1, y1]))
    work = pathlib.Path(out).parent / "_work" / name; work.mkdir(parents=True, exist_ok=True); people = sorted(spec.get("people", []), key=lambda p: p["at"][1])      # far ones first
    g = guide(base, cal, people, plan, work / "guide.jpg"); rep = {"name": name, "plate": str(plate_p), "plate_ref": prov, "calib": cal.as_dict(), "guide": str(g), "people": [], "problems": [], "flags": [], "chars": {}}
    if dry:
        rep["ok"] = True; return rep
    style = scene.bible.spec.get("style", ""); light = spec.get("light", "")
    taken = np.zeros((H, W), np.uint8); T = scene.T
    for k, p in enumerate(people):
        base, rec, mask = draw_person(scene, base, p, cal, light, style, work, log, tries=int(spec.get("tries", 4)), others=k > 0, taken=taken); rep["people"].append(rec)
        if mask is not None: taken |= mask
        if not rec["ok"] or rec.get("problem"): rep["problems"].append(rec.get("problem", f"{p['char']} failed"))
        if rec.get("identity") is not None and rec.get("face_readable"):      # a face turned to us must be the master's: under the bar for takes it fails, under the bar for stills it is said
            if round(rec["identity"], 2) < T["id_medium"]: rep["problems"].append(f"{p['char']}: identity {rec['identity']:.2f} < {T['id_medium']:.2f} against the master, measured in the staged crop")
            elif round(rec["identity"], 2) < T["still_id"]: rep["flags"].append(f"{p['char']}: identity {rec['identity']:.2f} in the staged crop is under the still bar {T['still_id']:.2f} (night light, small face): look at the still")
            if rec.get("next_best") is not None and rec["identity"] - rec["next_best"] < T["id_margin"]: rep["problems"].append(f"{p['char']}: looks as much like another cast member ({rec['next_best']:.2f}) as like the master ({rec['identity']:.2f})")
        if rec.get("unmeasured"):      # nobody goes into a still unmeasured without a person saying so (a woman as large as the bed went through as "drawn" in the first lying test)
            msg = f"{p['char']}: lying with no face to read, so the size could not be measured"
            if p.get("unmeasured_ok"): rep["flags"].append(msg + f" (accepted: {p['unmeasured_ok']}): look at the still")
            else: rep["problems"].append(msg + ". Turn the face so that it shows, or put \"unmeasured_ok\": \"why\" on the person after looking at the picture")
        if rec.get("identity") is not None and rec.get("face_readable"): pass
        elif rec.get("ok") and not p.get("facing", "camera").startswith("away"):
            rep["flags"].append(f"{p['char']}: face turned or lowered too far to measure in the staged crop" + (f" (reads {rec['identity']:.2f})" if rec.get("identity") is not None else "") + ": checked by eye")
        ipd = 0.063 * cal.ppm(p["at"][1]) * H; front = not p.get("facing", "camera").startswith(("away", "profile")); big = ipd >= 20
        rep["chars"][p["char"]] = {"face": bool(big and front and p.get("posture") != "lying"), "posture": p.get("posture", "standing"),
                                   **({} if (big and front) else {"why": "turned away from the camera" if not front else f"small in this frame (about {ipd:.0f} px between the eyes): identity {rec.get('identity')} was measured in the staged crop"})}
    side = sidecar(people, rep["people"], cal, plan, W, H); sp = pathlib.Path(out).parent / f"{name}.scale.json"; sp.write_text(json.dumps(side, indent=1)); rep["sidecar"] = str(sp)
    cv2.imwrite(str(out), base); rep["ok"] = not rep["problems"]; rep["extra_faces"] = scene.bible.prop_faces([p["holds"] for p in people if p.get("holds")])
    (work / "stage.json").write_text(json.dumps(rep, indent=1)); return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3:
        print(__doc__); sys.exit(2)
    from .scene import Scene
    sc = Scene(a[0], a[1]); spec = sc.spec["stills"][a[2]]
    try:
        r = build(sc, a[2], spec, sc.still_path(a[2]).with_name(a[2] + ".stage.png"), dry="--dry" in a); print("JSON:" + json.dumps(r))
    except ValueError as e:
        print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
