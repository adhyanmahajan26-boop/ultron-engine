"""Real-scale grey blockout of a film's set, built in Blender from the film's measured plan (bible/plan.json).

Run by consistency.blockout, not by hand:
  Blender -b --factory-startup -P blender_build.py -- '<json job>'
job = {"plan": path, "set": "FLAT1104", "out": dir, "do": "build" | "plate" | "shot", "dry": bool,
       "room": "BEDROOM", "view": "front",                          (plate)
       "blocking": {...}, "frames": 121, "name": "S4_D02",           (shot)
       "size": [1024, 576], "std": {standard sizes}}
Everything is in metres. A room's own coordinates: x from its left wall, y from the wall behind its "front" camera to the
back wall, z up. Rooms are placed in the flat with "at" [x, y] and "rot" (0, 90, 180, 270 degrees).
Writes: <out>/<set>.blend, <out>/<set>.measure.json (what was built, measured back from the scene), and for plate / shot
PNG frames plus a .scale.json: where each dummy's head and each door or table lands in the frame, frame by frame, so
the take checks can compare a rendered shot with the layout it was given.
"""
import bpy, sys, json, math, os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

job = json.loads(sys.argv[sys.argv.index("--") + 1]); plan = json.load(open(job["plan"])); STD = job["std"]
SET = plan["sets"][job["set"]]; CEIL = float(SET.get("ceiling_m", STD["ceiling_m"])); WALL = 0.1
sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
measure = {"set": job["set"], "ceiling_m": CEIL, "rooms": {}, "people": {}, "problems": []}
PROPS = job.get("props", [])      # loose props (furniture with "prop": true) are left out unless named here, or True for all
DOORS = []      # one hung door per doorway, however many rooms declare it
KINDS = {}      # reference id -> what it is, for the plate prompt


def rot2(v, deg):
    a = math.radians(deg); c, s = round(math.cos(a), 6), round(math.sin(a), 6); return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def to_world(room, x, y):
    r = SET["rooms"][room]; ax, ay = r.get("at", [0, 0]); dx, dy = rot2((x, y), r.get("rot", 0)); return ax + dx, ay + dy


TONE = {"floor": 0.46, "ceiling": 0.76, "wall": 0.66, "frame": 0.84, "leaf": 0.56, "handle": 0.16, "furniture": 0.5, "person": 0.36}      # one grey per kind of thing, so a headboard does not melt into its wall


def paint(o, tone):
    o.color = (tone, tone, tone, 1.0); return o


def box(name, room, x, y, z, w, d, h, rot=0.0, tone="furniture"):
    """A box whose centre is at room coordinates (x, y), base at height z; w along the room's x, d along its y."""
    wx, wy = to_world(room, x, y)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(wx, wy, z + h / 2)); o = bpy.context.object; o.name = name
    o.scale = (max(w, 0.005), max(d, 0.005), max(h, 0.005)); o.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + rot)
    return paint(o, TONE[tone] if isinstance(tone, str) else float(tone))


def soften(o, width=0.035):
    """Rounded edges, so a bed or a sofa reads as something soft and not as a crate or a bench."""
    m = o.modifiers.new("soft", "BEVEL"); m.width = width; m.segments = 3; m.limit_method = "ANGLE"; return o


SWING = {("front", "left"): 1, ("front", "right"): -1, ("back", "left"): -1, ("back", "right"): 1, ("left", "left"): -1, ("left", "right"): 1, ("right", "left"): 1, ("right", "right"): -1}


def door_leaf(room, o, side, size):
    """A CLOSED door in a doorway, with exactly one lever handle on each face, 1.0 m up on the latch side. Built once
    per doorway (the room on the other side declares the same opening). It hangs on a hinge pivot, so a plate or a
    shot can open it: positive degrees swing it into the room that declares it ("swing": "out" turns that round)."""
    w, d = size; a, b = o["from"], o["from"] + o["width"]; mid = (a + b) / 2; t = 0.04
    u, v = {"back": (mid, d + WALL / 2), "front": (mid, -WALL / 2), "left": (-WALL / 2, mid), "right": (w + WALL / 2, mid)}[side]
    wx, wy = to_world(room, u, v)
    for dr in DOORS:
        if math.hypot(wx - dr["at"][0], wy - dr["at"][1]) < 0.3:      # the room on the other side already hung this door
            dr["names"] += [o["id"], f"{room}/{o['id']}"]; return
    along_x = side in ("back", "front"); hinge = o.get("hinge", "left"); gap = 0.004; toward = -1 if hinge == "left" else 1      # the lever points from the latch toward the hinges
    leaf = box(f"{room}_{o['id']}_leaf", room, u, v, 0.005, (o["width"] - 2 * gap) if along_x else t, t if along_x else (o["width"] - 2 * gap), o["height"] - 0.01, tone="leaf")
    hu = (b - 0.09) if hinge == "left" else (a + 0.09); parts = [leaf]
    for face in (-1, 1):
        if along_x:
            parts.append(box(f"{room}_{o['id']}_lever{face}", room, hu + toward * 0.05, v + face * (t / 2 + 0.03), 1.0, 0.13, 0.02, 0.022, tone="handle"))
            parts.append(box(f"{room}_{o['id']}_rose{face}", room, hu, v + face * (t / 2 + 0.008), 0.975, 0.05, 0.016, 0.07, tone="handle"))
        else:
            parts.append(box(f"{room}_{o['id']}_lever{face}", room, u + face * (t / 2 + 0.03), hu + toward * 0.05, 1.0, 0.02, 0.13, 0.022, tone="handle"))
            parts.append(box(f"{room}_{o['id']}_rose{face}", room, u + face * (t / 2 + 0.008), hu, 0.975, 0.016, 0.05, 0.07, tone="handle"))
    he = a if hinge == "left" else b; px, py = to_world(room, *((he, v) if along_x else (u, he)))
    piv = bpy.data.objects.new(f"{room}_{o['id']}_hinge", None); sc.collection.objects.link(piv); piv.location = (px, py, 0); bpy.context.view_layer.update()
    for q in parts:
        mw = q.matrix_world.copy(); q.parent = piv; q.matrix_parent_inverse = piv.matrix_world.inverted(); q.matrix_world = mw
    sign = SWING[(side, hinge)] * (-1 if o.get("swing") == "out" else 1)
    DOORS.append({"at": (wx, wy), "names": [o["id"], f"{room}/{o['id']}"], "pivot": piv, "sign": sign, "open": float(o.get("open", 0.0)), "parts": parts,
                  "hole": (room, u, v, (o["width"], 0.02) if along_x else (0.02, o["width"]), o["height"])})
    piv.rotation_euler[2] = math.radians(sign * float(o.get("open", 0.0)))


def door(name, room=None):
    """The hung door a plate or a blocking means by "DOOR", "FRONT_DOOR" or "KIDROOM/DOOR" (the shot's own room first)."""
    for key in ([f"{room}/{name}"] if room and "/" not in name else []) + [name]:
        for dr in DOORS:
            if key in dr["names"]: return dr
    raise SystemExit(f"BLOCKOUT_FAIL no door called {name} (doors: {sorted(n for dr in DOORS for n in dr['names'] if '/' in n)})")


def set_doors(spec, room=None, animate=False):
    """spec: {"FRONT_DOOR": 85} or {"FRONT_DOOR": {"open": 0, "moves": [{"frame": 40, "open": 85}]}} (degrees)."""
    for name, v in (spec or {}).items():
        dr = door(name, room); v = v if isinstance(v, dict) else {"open": v}; piv = dr["pivot"]
        piv.rotation_euler[2] = math.radians(dr["sign"] * float(v.get("open", 0.0)))
        if animate:
            piv.keyframe_insert("rotation_euler", frame=1)
            for mv in v.get("moves", []):
                if "hold" in mv: piv.keyframe_insert("rotation_euler", frame=int(mv["hold"]))      # stays as it is until this frame, then moves
                piv.rotation_euler[2] = math.radians(dr["sign"] * float(mv["open"])); piv.keyframe_insert("rotation_euler", frame=int(mv["frame"]))


WALLS = []; WALL_OBJS = []      # wall slabs already standing in the flat (thin axis, line, from, to, z0, z1), and their objects


def wall_slab(name, room, x, y, z, w, d, h, across):
    """A piece of wall, minus whatever a neighbouring room has already built on the same line: two rooms share ONE wall.
    (Two slabs in the same place flicker against each other in the render and read as a broken surface.)"""
    wx, wy = to_world(room, x, y); quarter = int(round(SET["rooms"][room].get("rot", 0) / 90)) % 2
    thin = across if not quarter else ("x" if across == "y" else "y")      # which axis of the flat the slab is thin across
    length = w if across == "y" else d; line = wy if thin == "y" else wx; c = wx if thin == "y" else wy; spans = [(c - length / 2, c + length / 2)]
    for (t2, l2, lo, hi, a0, a1) in WALLS:
        if t2 != thin or abs(l2 - line) > 0.011 or a0 > z + 0.011 or a1 < z + h - 0.011: continue
        nxt = []
        for (p, q) in spans:
            if hi <= p + 1e-4 or lo >= q - 1e-4: nxt.append((p, q)); continue
            if lo > p + 0.01: nxt.append((p, lo))
            if hi < q - 0.01: nxt.append((hi, q))
        spans = nxt
    for k, (p, q) in enumerate(spans):
        if q - p < 0.01: continue
        WALLS.append((thin, line, p, q, z, z + h)); mid = (p + q) / 2
        bpy.ops.mesh.primitive_cube_add(size=1, location=((mid, wy, z + h / 2) if thin == "y" else (wx, mid, z + h / 2))); o = bpy.context.object; o.name = f"{name}_{k}"
        o.scale = ((q - p), WALL, h) if thin == "y" else (WALL, (q - p), h); WALL_OBJS.append(paint(o, TONE["wall"]))


def wall(room, side, size, openings):
    """One wall as solid pieces around its openings (no booleans): below a window, above every opening, between them."""
    w, d = size; length = w if side in ("front", "back") else d; ops = sorted([o for o in openings if o["wall"] == side], key=lambda o: o["from"]); pos = 0.0
    def piece(a, b, z0, z1, tag):
        if b - a < 0.01 or z1 - z0 < 0.01: return
        mid = (a + b) / 2
        if side == "back": wall_slab(f"{room}_wall_{side}_{tag}", room, mid, d + WALL / 2, z0, b - a, WALL, z1 - z0, "y")
        elif side == "front": wall_slab(f"{room}_wall_{side}_{tag}", room, mid, -WALL / 2, z0, b - a, WALL, z1 - z0, "y")
        elif side == "left": wall_slab(f"{room}_wall_{side}_{tag}", room, -WALL / 2, mid, z0, WALL, b - a, z1 - z0, "x")
        else: wall_slab(f"{room}_wall_{side}_{tag}", room, w + WALL / 2, mid, z0, WALL, b - a, z1 - z0, "x")
    for k, o in enumerate(ops):
        a, b = o["from"], o["from"] + o["width"]; sill = o.get("sill", 0.0); head = sill + o["height"]
        piece(pos, a, 0, CEIL, f"s{k}"); piece(a, b, head, CEIL, f"lintel{k}"); piece(a, b, 0, sill, f"sill{k}"); pos = b
        # the frame: the measured reference a person is compared with
        fr = STD["frame_m"]; mid = (a + b) / 2
        def at(u, z, wu, hz, tag):
            if side == "back": box(f"{room}_{o['id']}_{tag}", room, u, d - 0.01, z, wu, 0.06, hz, tone="frame")
            elif side == "front": box(f"{room}_{o['id']}_{tag}", room, u, 0.01, z, wu, 0.06, hz, tone="frame")
            elif side == "left": box(f"{room}_{o['id']}_{tag}", room, 0.01, u, z, 0.06, wu, hz, tone="frame")
            else: box(f"{room}_{o['id']}_{tag}", room, w - 0.01, u, z, 0.06, wu, hz, tone="frame")
        at(a - fr / 2, sill, fr, o["height"], "jambL"); at(b + fr / 2, sill, fr, o["height"], "jambR"); at(mid, head, o["width"] + 2 * fr, fr, "head")
        kind = o.get("kind", "door"); KINDS[(room, o["id"])] = kind
        if kind == "window":
            at(mid, sill + o["height"] / 2 - 0.02, o["width"], 0.04, "bar")
        elif kind == "glass":      # a glazed sliding door: two tall panes with an upright between them, never a rail across
            at(mid, sill, 0.06, o["height"], "mullion")
        elif kind == "door":
            door_leaf(room, o, side, size)
    piece(pos, length, 0, CEIL, "end")


def furniture(room, f):
    t = STD["furniture"].get(f.get("type", ""), {}); w, d, h = f.get("size", t.get("size", [0.5, 0.5, 0.5])); z = f.get("z", t.get("z", 0.0)); x, y = f["at"]
    KINDS[(room, f["id"])] = f.get("type", "box")
    soft = t.get("soft", False); o = box(f"{room}_{f['id']}", room, x, y, z, w, d, h, f.get("rot", 0), tone=f.get("tone", t.get("tone", "furniture")))
    if soft: soften(o)
    for extra in t.get("extra", []):      # e.g. a headboard behind a bed, pillows, the back of a sofa
        ex, ey = rot2((extra["dx"], extra["dy"]), f.get("rot", 0)); ew, ed, eh = extra["size"]
        e = box(f"{room}_{f['id']}_{extra['id']}", room, x + ex, y + ey, extra.get("z", 0.0), ew, ed, eh, f.get("rot", 0), tone=extra.get("tone", "furniture"))
        if soft or extra.get("soft"): soften(e, 0.03 if extra.get("soft") else 0.035)
    return {"id": f["id"], "type": f.get("type"), "size_m": [w, d, h], "top_m": round(z + h, 3)}


def build_room(room):
    r = SET["rooms"][room]; w, d = r["size"]; ops = r.get("openings", [])
    k = list(SET["rooms"]).index(room) * 0.0005      # neighbours' floors overlap under the shared wall: half a millimetre apart, so they do not flicker
    box(f"{room}_floor", room, w / 2, d / 2, -0.02 - k, w + 2 * WALL, d + 2 * WALL, 0.02, tone="floor")
    box(f"{room}_ceiling", room, w / 2, d / 2, CEIL + k, w + 2 * WALL, d + 2 * WALL, 0.02, tone="ceiling")      # without it the top of every frame is a black void
    for side in ("back", "left", "right", "front"): wall(room, side, (w, d), ops)
    m = {"size_m": [w, d], "height_m": CEIL, "openings": {o["id"]: {"kind": o.get("kind", "door"), "width_m": o["width"], "height_m": o["height"], "sill_m": o.get("sill", 0.0)} for o in ops},
         "furniture": [furniture(room, f) for f in r.get("furniture", []) if not f.get("prop") or PROPS is True or f["id"] in (PROPS or [])],
         "props_left_out": [f["id"] for f in r.get("furniture", []) if f.get("prop") and not (PROPS is True or f["id"] in (PROPS or []))]}
    measure["rooms"][room] = m


def footprint(room, grow=0.0):
    """A room's floor in the flat: (x0, y0, x1, y1), optionally grown by its wall."""
    w, d = SET["rooms"][room]["size"]; pts = [to_world(room, x, y) for x in (-grow, w + grow) for y in (-grow, d + grow)]
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


def check_plan():
    """Walls and doorways that cannot be right, found before anything is filmed."""
    rooms = [r for r in SET["rooms"] if SET["rooms"][r].get("size")]
    for i, a in enumerate(rooms):
        for b in rooms[i + 1:]:
            fa, fb = footprint(a), footprint(b); ox = min(fa[2], fb[2]) - max(fa[0], fb[0]); oy = min(fa[3], fb[3]) - max(fa[1], fb[1])
            if ox > 0.01 and oy > 0.01:
                measure["problems"].append(f"{a} and {b} overlap by {min(ox, oy):.2f} m: two rooms cannot share floor"); continue
            # side by side (they share a stretch of wall): the gap between the floors must be exactly one wall
            for gap, share in ((-ox, oy), (-oy, ox)):
                if share > 0.3 and -0.01 <= gap < 0.5 and abs(gap - WALL) > 0.011:
                    measure["problems"].append(f"{a} and {b} stand {gap:.2f} m apart: neighbours must be one wall apart ({WALL} m), or each room's wall stands inside the other room (doubled walls and door frames). Move one room's \"at\" by {WALL - gap:+.2f} m")
    seen = {}
    for r in rooms:      # a doorway declared by both rooms must be the same hole
        w, d = SET["rooms"][r]["size"]
        for o in SET["rooms"][r].get("openings", []):
            if not o.get("to") or o["to"] not in SET["rooms"]: continue
            a, b = o["from"], o["from"] + o["width"]
            ends = {"back": [(a, d), (b, d)], "front": [(a, 0), (b, 0)], "left": [(0, a), (0, b)], "right": [(w, a), (w, b)]}[o["wall"]]
            seen[(r, o["to"])] = (o["id"], sorted(to_world(r, *q) for q in ends), o["height"])
    for (r, t), (oid, ends, hgt) in seen.items():
        other = seen.get((t, r))
        if other is None:
            measure["problems"].append(f"{r}/{oid} leads to {t}, but {t} has no opening back to {r}: its wall would close the doorway"); continue
        if r < t:
            off = max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(ends, other[1]))
            if off > WALL + 0.03 or abs(hgt - other[2]) > 0.02:
                measure["problems"].append(f"{r}/{oid} and {t}/{other[0]} are the same doorway but sit {off:.2f} m apart: the door would be doubled")


def eye_z(h, posture="standing", seat=0.45):
    if posture == "standing": return 0.936 * h
    if posture == "lying": return seat + 0.10
    return seat + 0.456 * h      # sitting, sitting_up


PARTS = {}      # character -> the objects its dummy is made of (for the per-person masks of a still)


def dummy(name, room, x, y, h, posture="standing", facing=180.0, seat=0.45):
    """A plain human dummy of exactly height h. facing: degrees in the room, 180 = toward the front camera.
    posture: standing | sitting (on an edge: thighs forward, shins down) | sitting_up (legs stretched out in front, as
    in bed or on the floor) | lying (flat on its back at seat height; facing is where the top of the head points)."""
    wx, wy = to_world(room, x, y); root = bpy.data.objects.new(name, None); sc.collection.objects.link(root)
    root.location = (wx, wy, 0); root.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + facing + 90); PARTS[name] = []
    def part(kind, loc, scale, rot=(0, 0, 0)):
        if kind == "sphere": bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=loc)
        elif kind == "cyl": bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1, location=loc)
        else: bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        o = bpy.context.object; o.scale = scale; o.rotation_euler = rot; o.parent = root; o.name = f"{name}_{kind}"; PARTS[name].append(o); return paint(o, TONE["person"])
    r = h / 15.0; Q = math.radians(90)      # head radius: the head is 1/7.5 of the height. Local +x is where the dummy faces.
    eye_local = (0.0, 0.0)
    if posture == "standing":
        leg = 0.47 * h; part("cyl", (0, 0.045 * h, leg / 2), (0.085 * h, 0.085 * h, leg)); part("cyl", (0, -0.045 * h, leg / 2), (0.085 * h, 0.085 * h, leg))
        part("box", (0, 0, leg + 0.17 * h), (0.13 * h, 0.25 * h, 0.34 * h)); part("cyl", (0, 0, h - 2 * r - 0.01 * h), (0.06 * h, 0.06 * h, 0.04 * h))
        part("sphere", (0, 0, h - r), (2 * r * 0.82, 2 * r * 0.78, 2 * r))
        for s_ in (1, -1): part("cyl", (0, s_ * 0.16 * h, leg + 0.17 * h), (0.055 * h, 0.055 * h, 0.33 * h))
        top = h
    elif posture == "lying":      # on the back: head toward local +x, feet toward -x, resting on a surface at seat height
        z = seat + 0.065 * h; top = seat + 2 * r
        part("sphere", (0.5 * h - r, 0, seat + r * 0.95), (2 * r, 2 * r * 0.78, 2 * r * 0.82)); part("box", (0.5 * h - 2 * r - 0.17 * h, 0, z), (0.34 * h, 0.25 * h, 0.13 * h))
        for s_ in (1, -1):
            part("cyl", (0.5 * h - 2 * r - 0.34 * h - 0.235 * h, s_ * 0.045 * h, seat + 0.045 * h), (0.085 * h, 0.085 * h, 0.47 * h), (0, Q, 0))
            part("cyl", (0.5 * h - 2 * r - 0.17 * h, s_ * 0.16 * h, seat + 0.03 * h), (0.055 * h, 0.055 * h, 0.33 * h), (0, Q, 0))
        eye_local = (0.5 * h - r, 0.0)
    else:      # sitting, sitting_up: the torso upright on the seat
        top = seat + 0.52 * h
        part("box", (0, 0, seat + 0.17 * h), (0.13 * h, 0.25 * h, 0.34 * h)); part("cyl", (0, 0, top - 2 * r - 0.01 * h), (0.06 * h, 0.06 * h, 0.04 * h)); part("sphere", (0, 0, top - r), (2 * r * 0.82, 2 * r * 0.78, 2 * r))
        for s_ in (1, -1):
            part("cyl", (0, s_ * 0.16 * h, seat + 0.17 * h), (0.055 * h, 0.055 * h, 0.3 * h))
            if posture == "sitting_up":      # both legs straight out in front, on the surface
                part("cyl", (0.235 * h, s_ * 0.045 * h, seat + 0.045 * h), (0.09 * h, 0.09 * h, 0.47 * h), (0, Q, 0))
            else:      # thighs forward to the knee, shins down to the floor (or as far as a leg reaches)
                part("cyl", (0.12 * h, s_ * 0.045 * h, seat + 0.03 * h), (0.09 * h, 0.09 * h, 0.25 * h), (0, Q, 0))
                shin = min(0.25 * h, seat + 0.03 * h); part("cyl", (0.245 * h, s_ * 0.045 * h, seat + 0.03 * h - shin / 2), (0.08 * h, 0.08 * h, shin))
    root["height_m"] = h; root["top_m"] = top; root["eye_m"] = eye_z(h, posture, seat); root["ipd_m"] = STD["ipd_adult_m"] if h >= 1.4 else STD["ipd_child_m"]
    root["eye_x"] = eye_local[0]; root["posture"] = posture
    return root


def camera(room, frm, look, height, lens):
    wx, wy = to_world(room, *frm); lx, ly = to_world(room, *look[:2]); lz = look[2] if len(look) > 2 else height
    bpy.ops.object.camera_add(location=(wx, wy, height)); c = bpy.context.object; sc.camera = c
    c.data.lens = lens; c.data.sensor_width = plan["camera"].get("sensor_mm", 36.0); c.data.sensor_fit = "HORIZONTAL"; c.data.clip_start = 0.05
    t = bpy.data.objects.new("cam_target", None); sc.collection.objects.link(t); t.location = (lx, ly, lz)
    con = c.constraints.new("TRACK_TO"); con.target = t; con.track_axis = "TRACK_NEGATIVE_Z"; con.up_axis = "UP_Y"
    return c, t


def project(p):
    v = world_to_camera_view(sc, sc.camera, Vector(p)); return [round(v.x, 4), round(1 - v.y, 4), round(v.z, 3)]      # x, y from the top-left, distance


def snapshot(people, refs, room=None):
    """Where every dummy's head and every reference lands in the frame right now."""
    bpy.context.view_layer.update(); W = sc.render.resolution_x; out = {"people": {}, "refs": {}}
    cam = sc.camera; f_px = cam.data.lens / cam.data.sensor_width * W
    fw = cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))      # the camera itself: focal length in frame widths, tilt (down is positive), height
    cpos = cam.matrix_world.translation
    out["cam"] = {"f": round(f_px / W, 5), "pitch_deg": round(-math.degrees(math.asin(max(-1.0, min(1.0, fw.z)))), 3), "height_m": round(cpos.z, 3),
                  "pos": [round(cpos.x, 4), round(cpos.y, 4), round(cpos.z, 4)], "forward": [round(fw.x, 6), round(fw.y, 6), round(fw.z, 6)]}
    for cid, root in people.items():
        p = root.matrix_world.translation; ew = root.matrix_world @ Vector((float(root.get("eye_x", 0.0)), 0.0, float(root["eye_m"])))      # the eyes (a lying dummy's head is not over its middle)
        eye = project((ew.x, ew.y, ew.z)); top = project((p.x, p.y, root["top_m"])); feet = project((p.x, p.y, 0.0))
        face_dir = root.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0)); to_cam = Vector((cpos.x - p.x, cpos.y - p.y, 0.0)); n = to_cam.length or 1.0
        toward = math.degrees(math.acos(max(-1.0, min(1.0, (face_dir.x * to_cam.x + face_dir.y * to_cam.y) / n))))      # 0 = facing the camera, 180 = back to it
        out["people"][cid] = {"eye": eye[:2], "top_y": top[1], "feet_y": feet[1], "feet": feet[:2], "dist_m": eye[2], "feet_dist_m": feet[2], "ipd_px": round(f_px * root["ipd_m"] / max(eye[2], 0.05), 2), "in_front": eye[2] > 0,
                              "eye_m": round(float(root["eye_m"]), 3), "posture": root.get("posture", "standing"), "toward_deg": round(toward, 1)}
        if root.get("posture") == "lying":      # which way a lying body runs in the picture: where its head end and its foot end land
            hh = float(root["height_m"]) / 2; z = float(root["eye_m"]); a_ = root.matrix_world @ Vector((hh, 0.0, z)); b_ = root.matrix_world @ Vector((-hh, 0.0, z))
            out["people"][cid]["lies"] = {"head": project((a_.x, a_.y, a_.z))[:2], "feet": project((b_.x, b_.y, b_.z))[:2]}
    for rid, ref in refs.items():
        pts, size = ref[0], ref[1]; normal = ref[2] if len(ref) > 2 else None
        pr = [project(q) for q in pts]
        if min(q[2] for q in pr) < 0.15: continue      # behind or at the camera: not in this view
        bx = [min(q[0] for q in pr), min(q[1] for q in pr), max(q[0] for q in pr), max(q[1] for q in pr)]
        if bx[2] < 0 or bx[0] > 1 or bx[3] < 0 or bx[1] > 1: continue      # outside the frame
        out["refs"][rid] = {"box": [round(v, 4) for v in bx], "dist_m": round(sum(q[2] for q in pr) / len(pr), 3), "height_m": size, "kind": KINDS.get((room, rid), "")}
        if normal is not None:      # 0 = the opening faces the camera squarely, 90 = seen edge-on along its wall
            cx, cy = sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts); vx, vy = cpos.x - cx, cpos.y - cy; n = math.hypot(vx, vy) or 1.0
            out["refs"][rid]["turn_deg"] = round(math.degrees(math.acos(min(1.0, abs(vx * normal[0] + vy * normal[1]) / n))), 1)
    return out


def refs_for(room):
    """Door and table references of a room: their corner points in the world and their real height."""
    r = SET["rooms"][room]; w, d = r["size"]; out = {}
    for o in r.get("openings", []):
        a, b = o["from"], o["from"] + o["width"]; z0, z1 = o.get("sill", 0.0), o.get("sill", 0.0) + o["height"]
        xy = {"back": [(a, d), (b, d)], "front": [(a, 0), (b, 0)], "left": [(0, a), (0, b)], "right": [(w, a), (w, b)]}[o["wall"]]
        out[o["id"]] = ([(*to_world(room, *q), z) for q in xy for z in (z0, z1)], o["height"], rot2((0, 1) if o["wall"] in ("back", "front") else (1, 0), r.get("rot", 0)))
    for f in r.get("furniture", []):
        if f.get("prop") and not (PROPS is True or f["id"] in (PROPS or [])): continue
        t = STD["furniture"].get(f.get("type", ""), {}); fw, fd, fh = f.get("size", t.get("size", [0.5, 0.5, 0.5])); z = f.get("z", t.get("z", 0.0)); x, y = f["at"]
        cs = [rot2((sx * fw / 2, sy * fd / 2), f.get("rot", 0)) for sx in (-1, 1) for sy in (-1, 1)]
        out[f["id"]] = ([(*to_world(room, x + cx, y + cy), zz) for cx, cy in cs for zz in (z, z + fh)], fh)
    return out


# ---------------------------------------------------------------- build
for room in SET["rooms"]:
    if SET["rooms"][room].get("size"): build_room(room)
check_plan(); measure["doors"] = sorted(dr["names"][1] for dr in DOORS)
if WALL_OBJS:      # all walls as ONE object: no outline is drawn where two pieces of the same wall meet (a seam reads as a panel joint or a column)
    bpy.ops.object.select_all(action="DESELECT")
    for o in WALL_OBJS: o.select_set(True)
    bpy.context.view_layer.objects.active = WALL_OBJS[0]; bpy.ops.object.join(); bpy.context.object.name = "walls"
sc.render.engine = "BLENDER_WORKBENCH"; sh = sc.display.shading
sh.light = "STUDIO"; sh.color_type = "OBJECT"
sh.show_object_outline = True; sh.object_outline_color = (0.08, 0.08, 0.08)      # a dark line round every object: edges are what the picture models follow
sh.cavity_type = "BOTH"; sh.cavity_ridge_factor = 1.2; sh.cavity_valley_factor = 1.6; sh.curvature_ridge_factor = 1.0; sh.curvature_valley_factor = 1.2
try: sc.view_settings.view_transform = "Standard"
except Exception: pass
light = job.get("light", "paint.sl")      # an even light: with the default one every wall on one side comes out near black and reads as a hole or a dark slab
try:
    if light.startswith("matcap:"): sh.light = "MATCAP"; sh.studio_light = light[7:]
    else: sh.studio_light = light
except Exception:
    pass      # an older Blender without this light keeps its default; sh.single_color = (0.62, 0.62, 0.62); sh.show_shadows = False; sh.show_cavity = True      # no cast shadows: a hard shadow edge reads as a wall line and ends up painted into the plate
sc.render.resolution_x, sc.render.resolution_y = job.get("size", [1024, 576]); sc.render.resolution_percentage = 100
sc.render.fps = 24; sc.render.image_settings.file_format = "PNG"; sc.render.film_transparent = False
out = job["out"]; os.makedirs(out, exist_ok=True); CAM = plan["camera"]; do = job["do"]
for cid, v in plan.get("people", {}).items(): measure["people"][cid] = v

if do == "plate":
    room = job["room"]; v = dict(SET["rooms"][room].get("views", {}).get(job.get("view", "front"), {})); w, d = SET["rooms"][room]["size"]
    frm = v.get("cam", [w / 2, 0.35]); look = v.get("look", [w / 2, d]); hgt = v.get("height_m", CAM["height_m"]); lens = v.get("lens_mm", CAM["lens_mm"])
    camera(room, frm, look, hgt, lens); sc.frame_start = sc.frame_end = 1; set_doors(job.get("doors"), room)
    name = f"{room}__{job.get('view', 'front')}"; snap = snapshot({}, refs_for(room), room)
    json.dump({"room": room, "view": job.get("view", "front"), "camera": {"lens_mm": lens, "height_m": hgt, "from": frm, "look": look}, "frame": snap, "doors": {dr["names"][1]: round(math.degrees(dr["pivot"].rotation_euler[2]) * dr["sign"], 1) for dr in DOORS}, "size": list(job.get("size", [1024, 576]))}, open(os.path.join(out, name + ".scale.json"), "w"), indent=1)
    if not job.get("dry"):
        sc.render.filepath = os.path.join(out, name + ".png"); bpy.ops.render.render(write_still=True)
elif do in ("shot", "still"):
    b = job["blocking"]; room = b["room"]; w, d = SET["rooms"][room]["size"]; n = int(job["frames"]); sc.frame_start, sc.frame_end = 1, n
    c0 = b.get("camera", {}); view = SET["rooms"][room].get("views", {}).get(c0.get("view", "front"), {})
    frm = c0.get("from", view.get("cam", [w / 2, 0.35])); look = c0.get("look", view.get("look", [w / 2, d])); hgt = c0.get("height_m", view.get("height_m", CAM["height_m"])); lens = c0.get("lens_mm", view.get("lens_mm", CAM["lens_mm"]))
    cam, tgt = camera(room, frm, look, hgt, lens)
    def key(o, f, loc): o.location = loc; o.keyframe_insert("location", frame=f)
    key(cam, 1, cam.location[:]); key(tgt, 1, tgt.location[:])
    for mv in c0.get("moves", []):      # {"frame": 121, "from": [x, y], "look": [x, y], "height_m": 1.3}
        f = int(mv["frame"]); p = to_world(room, *mv.get("from", frm)); l = to_world(room, *mv.get("look", look)[:2]); hz = mv.get("height_m", hgt)
        key(cam, f, (p[0], p[1], hz)); key(tgt, f, (l[0], l[1], mv.get("look", look)[2] if len(mv.get("look", look)) > 2 else hz))
    people = {}
    for p in b.get("people", []):
        h = float(p.get("height_m", plan["people"][p["char"]]["height_m"])); root = dummy(p["char"], room, p["at"][0], p["at"][1], h, p.get("posture", "standing"), p.get("facing", 180.0), p.get("seat_m", 0.45))
        people[p["char"]] = root; key(root, 1, root.location[:]); rz0 = root.rotation_euler[2]; root.keyframe_insert("rotation_euler", frame=1)
        for mv in p.get("moves", []):      # {"frame": 150, "at": [x, y], "facing": 90}; "hold": frame keeps the pose until then
            f = int(mv["frame"]); wx, wy = to_world(room, *mv.get("at", p["at"]))
            if "hold" in mv: root.keyframe_insert("location", frame=int(mv["hold"])); root.keyframe_insert("rotation_euler", frame=int(mv["hold"]))
            key(root, f, (wx, wy, 0))
            if "facing" in mv:
                root.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + mv["facing"] + 90); root.keyframe_insert("rotation_euler", frame=f)
    set_doors(b.get("doors"), room, animate=True)
    refs = refs_for(room)
    if do == "shot":
        frames = {}
        for f in sorted(set(list(range(1, n + 1, 4)) + [n])):
            sc.frame_set(f); frames[str(f - 1)] = snapshot(people, refs, room)
        json.dump({"room": room, "frames_total": n, "size": list(job.get("size", [1024, 576])), "camera": {"lens_mm": lens, "height_m": hgt}, "frames": frames,
                   "people": {c: {"height_m": r["height_m"], "ipd_m": r["ipd_m"]} for c, r in people.items()}}, open(os.path.join(out, job["name"] + ".scale.json"), "w"), indent=1)
        if not job.get("dry"):
            fd = os.path.join(out, job["name"] + "_frames"); os.makedirs(fd, exist_ok=True); sc.render.filepath = os.path.join(fd, "f_"); bpy.ops.render.render(animation=True)
    else:      # one frame of the shot as a still: the grey picture, where everyone is, and masks to lay people and doors onto the room's photo plate
        fi = max(0, min(n - 1, int(job.get("frame", 0)))); sc.frame_set(fi + 1); snap = snapshot(people, refs, room); name = job["name"]
        doors_now = {dr["names"][1]: round(math.degrees(dr["pivot"].rotation_euler[2]) * dr["sign"], 1) for dr in DOORS}
        json.dump({"room": room, "frame": fi, "frames_total": n, "size": list(job.get("size", [1024, 576])), "camera": {"lens_mm": lens, "height_m": hgt}, "frames": {"0": snap}, "doors": doors_now,
                   "people": {c: {"height_m": r["height_m"], "ipd_m": r["ipd_m"]} for c, r in people.items()}}, open(os.path.join(out, name + ".scale.json"), "w"), indent=1)
        if not job.get("dry"):
            sc.render.filepath = os.path.join(out, name + ".grey.png"); bpy.ops.render.render(write_still=True)
            meshes = [o for o in sc.objects if o.type == "MESH"]; mine = {c: set(PARTS.get(c, [])) for c in people}; everyone = set().union(*mine.values()) if mine else set()
            for o in everyone: o.hide_render = True      # the same grey picture with nobody in it: where a door is laid onto the plate, no dummy may come with it
            sc.render.filepath = os.path.join(out, name + ".grey_room.png"); bpy.ops.render.render(write_still=True)
            for o in everyone: o.hide_render = False
            sh.light = "FLAT"; sh.show_object_outline = False; sh.show_cavity = False; sh.color_type = "OBJECT"
            if sc.world is None: sc.world = bpy.data.worlds.new("w")
            sc.world.color = (0.0, 0.0, 0.0); clip0 = cam.data.clip_end
            def flat(path, white, hidden=(), clip_end=None):      # white where `white` objects show, black elsewhere; hidden objects are not there at all
                for o in meshes:
                    o.color = (1, 1, 1, 1) if o in white else (0, 0, 0, 1); o.hide_render = o in hidden
                cam.data.clip_end = clip_end or clip0; sc.render.filepath = path; bpy.ops.render.render(write_still=True)
            for c in people:
                pp = snap["people"][c]
                if not pp["in_front"]: continue
                flat(os.path.join(out, f"{name}.mask_{c}.png"), mine[c])      # the dummy as far as it is seen (furniture, frames and nearer people cover it)
                near = pp["feet_dist_m"] - 0.25      # everything of the room nearer than the person: what must stay in front of a pasted figure
                if near > cam.data.clip_start + 0.05: flat(os.path.join(out, f"{name}.occ_{c}.png"), set(meshes) - everyone, hidden=everyone, clip_end=near)
            want = job.get("plate_doors", {}); moved = [dr for dr in DOORS if abs(doors_now[dr["names"][1]] - float(want.get(dr["names"][1], 0.0))) > 1.0]
            if moved:      # doors that stand differently from the plate: the leaf where it is now, and the doorway it left
                holes = []
                for dr in moved:
                    hr, hu, hv, (hw, hd), hh = dr["hole"]; q = box(dr["names"][1].replace("/", "_") + "_hole", hr, hu, hv, 0.0, hw, hd, hh, tone="leaf"); holes.append(q); meshes.append(q)
                flat(os.path.join(out, f"{name}.mask_doors.png"), set(holes) | {q for dr in moved for q in dr["parts"]}, hidden=everyone)
json.dump(measure, open(os.path.join(out, job["set"] + ".measure.json"), "w"), indent=1)
if do == "build" or job.get("save"): bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, job["set"] + ".blend"))
print("BLOCKOUT_OK " + json.dumps({"do": do, "out": out}))
