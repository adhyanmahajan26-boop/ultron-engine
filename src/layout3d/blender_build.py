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
measure = {"set": job["set"], "ceiling_m": CEIL, "rooms": {}, "people": {}}


def rot2(v, deg):
    a = math.radians(deg); c, s = round(math.cos(a), 6), round(math.sin(a), 6); return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def to_world(room, x, y):
    r = SET["rooms"][room]; ax, ay = r.get("at", [0, 0]); dx, dy = rot2((x, y), r.get("rot", 0)); return ax + dx, ay + dy


def box(name, room, x, y, z, w, d, h, rot=0.0):
    """A box whose centre is at room coordinates (x, y), base at height z; w along the room's x, d along its y."""
    wx, wy = to_world(room, x, y)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(wx, wy, z + h / 2)); o = bpy.context.object; o.name = name
    o.scale = (max(w, 0.005), max(d, 0.005), max(h, 0.005)); o.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + rot); return o


def wall(room, side, size, openings):
    """One wall as solid pieces around its openings (no booleans): below a window, above every opening, between them."""
    w, d = size; length = w if side in ("front", "back") else d; ops = sorted([o for o in openings if o["wall"] == side], key=lambda o: o["from"]); pos = 0.0
    def piece(a, b, z0, z1, tag):
        if b - a < 0.01 or z1 - z0 < 0.01: return
        mid = (a + b) / 2
        if side == "back": box(f"{room}_wall_{side}_{tag}", room, mid, d + WALL / 2, z0, b - a, WALL, z1 - z0)
        elif side == "front": box(f"{room}_wall_{side}_{tag}", room, mid, -WALL / 2, z0, b - a, WALL, z1 - z0)
        elif side == "left": box(f"{room}_wall_{side}_{tag}", room, -WALL / 2, mid, z0, WALL, b - a, z1 - z0)
        else: box(f"{room}_wall_{side}_{tag}", room, w + WALL / 2, mid, z0, WALL, b - a, z1 - z0)
    for k, o in enumerate(ops):
        a, b = o["from"], o["from"] + o["width"]; sill = o.get("sill", 0.0); head = sill + o["height"]
        piece(pos, a, 0, CEIL, f"s{k}"); piece(a, b, head, CEIL, f"lintel{k}"); piece(a, b, 0, sill, f"sill{k}"); pos = b
        # the frame: the measured reference a person is compared with
        fr = STD["frame_m"]; mid = (a + b) / 2
        def at(u, z, wu, hz, tag):
            if side == "back": box(f"{room}_{o['id']}_{tag}", room, u, d - 0.01, z, wu, 0.06, hz)
            elif side == "front": box(f"{room}_{o['id']}_{tag}", room, u, 0.01, z, wu, 0.06, hz)
            elif side == "left": box(f"{room}_{o['id']}_{tag}", room, 0.01, u, z, 0.06, wu, hz)
            else: box(f"{room}_{o['id']}_{tag}", room, w - 0.01, u, z, 0.06, wu, hz)
        at(a - fr / 2, sill, fr, o["height"], "jambL"); at(b + fr / 2, sill, fr, o["height"], "jambR"); at(mid, head, o["width"] + 2 * fr, fr, "head")
        if o.get("kind") in ("glass", "window"):
            at(mid, sill + o["height"] / 2 - 0.02, o["width"], 0.04, "bar")
    piece(pos, length, 0, CEIL, "end")


def furniture(room, f):
    t = STD["furniture"].get(f.get("type", ""), {}); w, d, h = f.get("size", t.get("size", [0.5, 0.5, 0.5])); z = f.get("z", t.get("z", 0.0)); x, y = f["at"]
    box(f"{room}_{f['id']}", room, x, y, z, w, d, h, f.get("rot", 0))
    for extra in t.get("extra", []):      # e.g. a headboard behind a bed, the back of a sofa
        ex, ey = rot2((extra["dx"], extra["dy"]), f.get("rot", 0)); ew, ed, eh = extra["size"]
        box(f"{room}_{f['id']}_{extra['id']}", room, x + ex, y + ey, extra.get("z", 0.0), ew, ed, eh, f.get("rot", 0))
    return {"id": f["id"], "type": f.get("type"), "size_m": [w, d, h], "top_m": round(z + h, 3)}


def build_room(room):
    r = SET["rooms"][room]; w, d = r["size"]; ops = r.get("openings", [])
    box(f"{room}_floor", room, w / 2, d / 2, -0.02, w + 2 * WALL, d + 2 * WALL, 0.02)
    for side in ("back", "left", "right", "front"): wall(room, side, (w, d), ops)
    m = {"size_m": [w, d], "height_m": CEIL, "openings": {o["id"]: {"kind": o.get("kind", "door"), "width_m": o["width"], "height_m": o["height"], "sill_m": o.get("sill", 0.0)} for o in ops},
         "furniture": [furniture(room, f) for f in r.get("furniture", [])]}
    measure["rooms"][room] = m


def eye_z(h, posture="standing", seat=0.45):
    return 0.936 * h if posture == "standing" else seat + 0.456 * h


def dummy(name, room, x, y, h, posture="standing", facing=180.0, seat=0.45):
    """A plain human dummy of exactly height h (standing). facing: degrees in the room, 180 = toward the front camera."""
    wx, wy = to_world(room, x, y); root = bpy.data.objects.new(name, None); sc.collection.objects.link(root)
    root.location = (wx, wy, 0); root.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + facing + 90)
    def part(kind, loc, scale, rot=(0, 0, 0)):
        if kind == "sphere": bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=loc)
        elif kind == "cyl": bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1, location=loc)
        else: bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        o = bpy.context.object; o.scale = scale; o.rotation_euler = rot; o.parent = root; o.name = f"{name}_{kind}"; return o
    r = h / 15.0      # head radius: the head is 1/7.5 of the height
    if posture == "standing":
        leg = 0.47 * h; part("cyl", (0, 0.045 * h, leg / 2), (0.085 * h, 0.085 * h, leg)); part("cyl", (0, -0.045 * h, leg / 2), (0.085 * h, 0.085 * h, leg))
        part("box", (0, 0, leg + 0.17 * h), (0.13 * h, 0.25 * h, 0.34 * h)); part("cyl", (0, 0, h - 2 * r - 0.01 * h), (0.06 * h, 0.06 * h, 0.04 * h))
        part("sphere", (0, 0, h - r), (2 * r * 0.82, 2 * r * 0.78, 2 * r))
        for s in (1, -1): part("cyl", (0, s * 0.16 * h, leg + 0.17 * h), (0.055 * h, 0.055 * h, 0.33 * h))
        top = h
    else:
        top = seat + 0.52 * h
        part("box", (0, 0, seat + 0.17 * h), (0.13 * h, 0.25 * h, 0.34 * h)); part("sphere", (0, 0, top - r), (2 * r * 0.82, 2 * r * 0.78, 2 * r))
        for s in (1, -1):
            part("cyl", (0.12 * h, s * 0.045 * h, seat + 0.03 * h), (0.09 * h, 0.09 * h, 0.25 * h), (0, math.radians(90), 0))
            part("cyl", (0, s * 0.16 * h, seat + 0.17 * h), (0.055 * h, 0.055 * h, 0.3 * h))
    root["height_m"] = h; root["top_m"] = top; root["eye_m"] = eye_z(h, posture, seat); root["ipd_m"] = STD["ipd_adult_m"] if h >= 1.4 else STD["ipd_child_m"]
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


def snapshot(people, refs):
    """Where every dummy's head and every reference lands in the frame right now."""
    bpy.context.view_layer.update(); W = sc.render.resolution_x; out = {"people": {}, "refs": {}}
    cam = sc.camera; f_px = cam.data.lens / cam.data.sensor_width * W
    fw = cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))      # the camera itself: focal length in frame widths, tilt (down is positive), height
    out["cam"] = {"f": round(f_px / W, 5), "pitch_deg": round(-math.degrees(math.asin(max(-1.0, min(1.0, fw.z)))), 3), "height_m": round(cam.matrix_world.translation.z, 3)}
    for cid, root in people.items():
        p = root.matrix_world.translation; eye = project((p.x, p.y, root["eye_m"])); top = project((p.x, p.y, root["top_m"])); feet = project((p.x, p.y, 0.0))
        out["people"][cid] = {"eye": eye[:2], "top_y": top[1], "feet_y": feet[1], "dist_m": eye[2], "ipd_px": round(f_px * root["ipd_m"] / max(eye[2], 0.05), 2), "in_front": eye[2] > 0, "eye_m": round(float(root["eye_m"]), 3)}
    for rid, (pts, size) in refs.items():
        pr = [project(q) for q in pts]
        if min(q[2] for q in pr) < 0.15: continue      # behind or at the camera: not in this view
        bx = [min(q[0] for q in pr), min(q[1] for q in pr), max(q[0] for q in pr), max(q[1] for q in pr)]
        if bx[2] < 0 or bx[0] > 1 or bx[3] < 0 or bx[1] > 1: continue      # outside the frame
        out["refs"][rid] = {"box": [round(v, 4) for v in bx], "dist_m": round(sum(q[2] for q in pr) / len(pr), 3), "height_m": size}
    return out


def refs_for(room):
    """Door and table references of a room: their corner points in the world and their real height."""
    r = SET["rooms"][room]; w, d = r["size"]; out = {}
    for o in r.get("openings", []):
        a, b = o["from"], o["from"] + o["width"]; z0, z1 = o.get("sill", 0.0), o.get("sill", 0.0) + o["height"]
        xy = {"back": [(a, d), (b, d)], "front": [(a, 0), (b, 0)], "left": [(0, a), (0, b)], "right": [(w, a), (w, b)]}[o["wall"]]
        out[o["id"]] = ([(*to_world(room, *q), z) for q in xy for z in (z0, z1)], o["height"])
    for f in r.get("furniture", []):
        t = STD["furniture"].get(f.get("type", ""), {}); fw, fd, fh = f.get("size", t.get("size", [0.5, 0.5, 0.5])); z = f.get("z", t.get("z", 0.0)); x, y = f["at"]
        cs = [rot2((sx * fw / 2, sy * fd / 2), f.get("rot", 0)) for sx in (-1, 1) for sy in (-1, 1)]
        out[f["id"]] = ([(*to_world(room, x + cx, y + cy), zz) for cx, cy in cs for zz in (z, z + fh)], fh)
    return out


# ---------------------------------------------------------------- build
for room in SET["rooms"]:
    if SET["rooms"][room].get("size"): build_room(room)
sc.render.engine = "BLENDER_WORKBENCH"; sh = sc.display.shading
sh.light = "STUDIO"; sh.color_type = "SINGLE"; sh.single_color = (0.62, 0.62, 0.62); sh.show_shadows = False; sh.show_cavity = True      # no cast shadows: a hard shadow edge reads as a wall line and ends up painted into the plate
sc.render.resolution_x, sc.render.resolution_y = job.get("size", [1024, 576]); sc.render.resolution_percentage = 100
sc.render.fps = 24; sc.render.image_settings.file_format = "PNG"; sc.render.film_transparent = False
out = job["out"]; os.makedirs(out, exist_ok=True); CAM = plan["camera"]; do = job["do"]
for cid, v in plan.get("people", {}).items(): measure["people"][cid] = v

if do == "plate":
    room = job["room"]; v = dict(SET["rooms"][room].get("views", {}).get(job.get("view", "front"), {})); w, d = SET["rooms"][room]["size"]
    frm = v.get("cam", [w / 2, 0.35]); look = v.get("look", [w / 2, d]); hgt = v.get("height_m", CAM["height_m"]); lens = v.get("lens_mm", CAM["lens_mm"])
    camera(room, frm, look, hgt, lens); sc.frame_start = sc.frame_end = 1
    name = f"{room}__{job.get('view', 'front')}"; snap = snapshot({}, refs_for(room))
    json.dump({"room": room, "view": job.get("view", "front"), "camera": {"lens_mm": lens, "height_m": hgt, "from": frm, "look": look}, "frame": snap, "size": list(job.get("size", [1024, 576]))}, open(os.path.join(out, name + ".scale.json"), "w"), indent=1)
    if not job.get("dry"):
        sc.render.filepath = os.path.join(out, name + ".png"); bpy.ops.render.render(write_still=True)
elif do == "shot":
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
            f = int(mv["frame"]); wx, wy = to_world(room, *mv.get("at", p["at"])); key(root, f, (wx, wy, 0))
            if "facing" in mv:
                root.rotation_euler[2] = math.radians(SET["rooms"][room].get("rot", 0) + mv["facing"] + 90); root.keyframe_insert("rotation_euler", frame=f)
    refs = refs_for(room); frames = {}
    for f in sorted(set(list(range(1, n + 1, 4)) + [n])):
        sc.frame_set(f); frames[str(f - 1)] = snapshot(people, refs)
    json.dump({"room": room, "frames_total": n, "size": list(job.get("size", [1024, 576])), "camera": {"lens_mm": lens, "height_m": hgt}, "frames": frames,
               "people": {c: {"height_m": r["height_m"], "ipd_m": r["ipd_m"]} for c, r in people.items()}}, open(os.path.join(out, job["name"] + ".scale.json"), "w"), indent=1)
    if not job.get("dry"):
        fd = os.path.join(out, job["name"] + "_frames"); os.makedirs(fd, exist_ok=True); sc.render.filepath = os.path.join(fd, "f_"); bpy.ops.render.render(animation=True)
json.dump(measure, open(os.path.join(out, job["set"] + ".measure.json"), "w"), indent=1)
if do == "build" or job.get("save"): bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, job["set"] + ".blend"))
print("BLOCKOUT_OK " + json.dumps({"do": do, "out": out}))
