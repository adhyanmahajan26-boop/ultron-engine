"""Blockout: the film's set built to real scale in Blender, and everything made from it.

From the measured plan (<film>/bible/plan.json, see consistency.scale and docs/SCALE.md):
  build     the whole set as one grey .blend at true size (2.1 m door frames, 2.8 m ceilings, furniture, every room
            where it really is), measured back and compared with the plan.
  plate     one grey still of a room from one of its views, through the FILM camera (one lens and height per film).
  shot      the grey layout clip for a shot from its "blocking" (who stands where, who moves when, any camera move),
            with a dummy of each character's real height. The clip is what the shot's "control" points at; next to it
            goes <clip>.scale.json, which the take checks use to see whether people came out the right size.
  replate   a room's photo plate remade FROM the grey still: an image edit keeps the geometry of the blockout and takes
            materials, light and mood from the old plate. Writes a candidate and an overlay to look at; nothing in the
            bible changes until `adopt`.
  adopt     put an approved candidate in as the location master (the old one is kept beside it), then re-lock.
Grey renders are Blender Workbench (seconds, no AI model). `replate` is an image edit on the GPU.

usage: python -m consistency.blockout <film> build
       python -m consistency.blockout <film> plate <ROOM> [view] [--dry] [--open FRONT_DOOR=85]
       python -m consistency.blockout <film> shot <SCENE> <SHOT> [--dry]        -> prints the "control" path for the shot
       python -m consistency.blockout <film> layout <NAME> <blocking.json> [--frames 121] [--dry]   the same from a file
       python -m consistency.blockout <film> replate <ROOM> [view] [--tries 2] [--seed N] [--look text|plate] [--style-from loc:ID]
       python -m consistency.blockout <film> adopt <ROOM> [view] [--attempt N] [--no-variants]
       python -m consistency.blockout <film> status
A shot's blocking, in the scene file (metres in the room: x from its left wall, y from the wall behind the front camera):
  "blocking": {"room": "BEDROOM",
               "camera": {"view": "front", "moves": [{"frame": 121, "from": [1.8, 2.9], "look": [1.65, 4.45, 1.05]}]},
               "people": [{"char": "NAINA", "at": [1.65, 4.45], "posture": "sitting", "seat_m": 0.5, "facing": 180,
                           "moves": [{"frame": 95, "at": [1.2, 3.0], "facing": 150}]}],
               "doors": {"DOOR": {"open": 0, "moves": [{"frame": 40, "open": 80}]}},      doors are CLOSED unless a shot opens them
               "props": ["BOXES"]}                                                       loose props only where a shot names them
"""
import json, os, pathlib, shutil, subprocess, sys
import numpy as np, cv2
from . import cfg, scale

BLENDER = pathlib.Path(os.environ.get("ULTRON_BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"))
SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "layout3d" / "blender_build.py"


def _dir(film):
    d = pathlib.Path(film) / "blockouts" / "scaled"; d.mkdir(parents=True, exist_ok=True); return d


def _set_of(plan, room=None):
    for sid, sv in plan["sets"].items():
        if room is None or room in sv.get("rooms", {}):
            return sid
    raise ValueError(f"room {room} is not in the plan (rooms: {[r for sv in plan['sets'].values() for r in sv['rooms']]})")


def _run(film, job, log=print):
    if not BLENDER.exists():
        raise ValueError(f"Blender not found at {BLENDER} (set ULTRON_BLENDER)")
    plan = scale.load_plan(film)
    if plan is None:
        raise ValueError(f"this film has no measured plan: write {scale.plan_path(film)} first (docs/SCALE.md)")
    job = dict(job, plan=str(scale.plan_path(film)), out=str(job.get("out") or _dir(film)), std=scale.STD, size=[cfg.W, cfg.H])
    if job.get("blocking") and "props" not in job: job["props"] = job["blocking"].get("props", [])      # loose props only where a shot asks for them
    job.setdefault("set", _set_of(plan, job.get("room") or (job.get("blocking") or {}).get("room")))
    cmd = [str(BLENDER), "-b", "--factory-startup", "-P", str(SCRIPT), "--", json.dumps(job)]
    if job["do"] == "shot" and not job.get("dry"):      # a clip of grey frames: it waits for a running render instead of running beside it
        from .heavy import heavy
        with heavy("cpu", log): r = subprocess.run(cmd, capture_output=True, text=True)
    else:
        r = subprocess.run(cmd, capture_output=True, text=True)
    if "BLOCKOUT_OK" not in r.stdout:
        raise ValueError("Blender did not finish the blockout:\n" + (r.stdout[-1500:] + r.stderr[-1500:]))
    return plan, job


def _grey(p):
    """The even studio light is faintly tinted: plates and layouts go out as neutral grey."""
    im = cv2.imread(str(p))
    if im is not None: cv2.imwrite(str(p), cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR))


def build(film, log=print):
    """Build the whole set and compare what was built with the plan. -> report"""
    plan, job = _run(film, {"do": "build"}, log); m = json.loads((_dir(film) / f"{job['set']}.measure.json").read_text()); probs = list(m.get("problems", []))
    for room, r in m["rooms"].items():
        for oid, o in r["openings"].items():
            if o["kind"] in ("door", "arch") and not 1.95 <= o["height_m"] <= 2.2: probs.append(f"{room}/{oid}: door height {o['height_m']} m (doors are 2.0-2.1 m)")
        for f in r["furniture"]:
            if f["type"] in ("table_dining", "desk") and not 0.7 <= f["top_m"] <= 0.8: probs.append(f"{room}/{f['id']}: table top at {f['top_m']} m (tables are 0.72-0.76 m)")
        if not 2.4 <= r["height_m"] <= 3.2: probs.append(f"{room}: ceiling at {r['height_m']} m")
    for c, v in m["people"].items():
        h = v["height_m"] if isinstance(v, dict) else v
        if not 0.9 <= h <= 2.05: probs.append(f"{c}: height {h} m")
    rep = {"ok": not probs, "blend": str(_dir(film) / f"{job['set']}.blend"), "camera": plan["camera"], "rooms": {k: {"size_m": v["size_m"], "doors": {i: o["height_m"] for i, o in v["openings"].items()}} for k, v in m["rooms"].items()},
           "people": m["people"], "doors_hung": m.get("doors", []), "props_left_out": {k: v["props_left_out"] for k, v in m["rooms"].items() if v.get("props_left_out")}, "problems": probs}
    log("JSON:" + json.dumps(rep)); return rep


def plate(film, room, view="front", dry=False, log=print, doors=None):
    """A grey still of a room view through the film camera. -> path of the png (or of its .scale.json when dry).
    doors: {"FRONT_DOOR": 85} opens a door by that many degrees (doors are closed unless told otherwise)."""
    _run(film, {"do": "plate", "room": room, "view": view, "dry": dry, "doors": doors or {}}, log)
    p = _dir(film) / f"{room}__{view}.png"
    if not dry: _grey(p)
    log(f"[blockout] {room}/{view}: {'projection only' if dry else p}")
    t = tilt(film, room, view)
    if t is not None and abs(t) > TILT_MAX:
        log(f"[blockout] WARNING {room}/{view} tilts {abs(t):.1f} degrees {'down' if t > 0 else 'up'}: walls lean in the grey picture and the picture model straightens them, which moves every door, window and wardrobe. "
            f"For a room plate keep the tilt under {TILT_MAX:.0f} degrees: raise the view's look height toward the camera height, or lower the camera.")
    return p


TILT_MAX = 5.0


def tilt(film, room, view):
    """How far a room view's camera tilts, in degrees (down is positive), from the projection the blockout wrote."""
    sp = _dir(film) / f"{room}__{view}.scale.json"
    try: return float(json.loads(sp.read_text())["frame"]["cam"]["pitch_deg"])
    except Exception: return None


def shot(film, scene_id, shot_id, dry=False, log=print):
    """The grey layout clip of a shot from its "blocking". -> {"control": relative path to put on the shot, ...}"""
    from .scene import Scene
    sh = Scene(film, scene_id).shot(shot_id)
    if not sh.get("blocking"):
        raise ValueError(f"{shot_id} has no \"blocking\": say who stands where in the room, in metres (docs/SCALE.md)")
    return layout(film, f"{scene_id}_{shot_id}", sh["blocking"], sh["frames"], dry, log)


def layout(film, name, blocking, frames, dry=False, log=print):
    """A grey layout clip straight from a blocking (a dict, or the path of a json file): for trying a layout before it
    goes into a scene. -> {"control": relative path, "scale": sidecar path}"""
    if not isinstance(blocking, dict): blocking = json.loads(pathlib.Path(blocking).read_text())
    frames = int(frames); d = _dir(film)
    if (frames - 1) % 8: raise ValueError(f"frames must be 8k+1 (25, 49, 73, 97, 121 ...), not {frames}")
    _run(film, {"do": "shot", "blocking": blocking, "frames": frames, "name": name, "dry": dry}, log)
    rep = {"name": name, "scale": str(d / f"{name}.scale.json"), "control": f"blockouts/scaled/{name}.mp4", "rendered": not dry}
    if not dry:
        fd = d / f"{name}_frames"
        subprocess.run([cfg.FF, "-v", "error", "-y", "-framerate", str(cfg.FPS), "-start_number", "1", "-i", str(fd / "f_%04d.png"), "-frames:v", str(frames), "-vf", "hue=s=0",
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(d / f"{name}.mp4")], check=True)
        shutil.rmtree(fd, ignore_errors=True)
    side = json.loads((d / f"{name}.scale.json").read_text()); ks = sorted(side["frames"], key=int)
    rep["people"] = {c: {"first": {"eye": side["frames"][ks[0]]["people"][c]["eye"], "dist_m": side["frames"][ks[0]]["people"][c]["dist_m"], "eye_distance_px": side["frames"][ks[0]]["people"][c]["ipd_px"]},
                         "last": {"eye": side["frames"][ks[-1]]["people"][c]["eye"], "dist_m": side["frames"][ks[-1]]["people"][c]["dist_m"], "eye_distance_px": side["frames"][ks[-1]]["people"][c]["ipd_px"]}} for c in side["people"]}
    log("JSON:" + json.dumps(rep)); return rep


def _loc_of(film, room, view):
    """The bible location a room view is the plate of (from bible/sets.json: views.<view>.from = "loc:ID")."""
    sp = pathlib.Path(film) / "bible" / "sets.json"
    if sp.exists():
        for sv in json.loads(sp.read_text()).values():
            v = sv.get("rooms", {}).get(room, {}).get("views", {}).get(view, {})
            if v.get("from", "").startswith("loc:"): return v["from"][4:]
    return room if view == "front" else f"{room}_{view.upper()}"


WORDS = {"door": "a closed door", "arch": "an open archway", "glass": "a glazed balcony door", "window": "a window", "bed_double": "a double bed", "bed_single": "a single bed",
         "nightstand": "a bedside table", "lamp": "a table lamp", "side_table": "a small side table", "wardrobe": "a tall wardrobe", "sofa": "a sofa", "table_dining": "a dining table",
         "desk": "a desk", "chair": "a chair", "counter": "a counter", "tv_unit": "a low TV unit", "box": "a box"}


def _plan_room(film, room):
    plan = scale.load_plan(film) or {}
    for sv in plan.get("sets", {}).values():
        if room in sv.get("rooms", {}): return sv, sv["rooms"][room]
    return {}, {}


def in_view(film, room, view):
    """What the blockout really shows in a room view, in words, from the projection it wrote: the plate prompt names
    exactly these things, each with the look the plan gives it, so that nothing else (a door from an old plate, a
    second handle, a bench) gets drawn in. A door in a side wall that the camera looks along is said to be edge-on:
    told only "a door with a handle", the model turns it to face the camera and gives it handles."""
    sp = _dir(film) / f"{room}__{view}.scale.json"
    if not sp.exists():
        return ""
    _, r = _plan_room(film, room); looks = {o["id"]: o.get("look") for o in r.get("openings", []) + r.get("furniture", [])}
    refs = json.loads(sp.read_text()).get("frame", {}).get("refs", {}); parts = []; facing = 0; edge = 0
    for rid, q in sorted(refs.items(), key=lambda kv: kv[1]["box"][0]):
        x = (q["box"][0] + q["box"][2]) / 2; where = "far left" if x < 0.15 else "left" if x < 0.4 else "centre" if x < 0.6 else "right" if x < 0.85 else "far right"
        what = looks.get(rid) or WORDS.get(q.get("kind", ""), "a " + rid.lower().replace("_", " ")); kind = q.get("kind", ""); turn = q.get("turn_deg", 0.0)
        cut = " (partly cut off by the edge of the frame)" if q["box"][0] < -0.02 or q["box"][2] > 1.02 else ""
        if kind in ("door", "arch", "glass", "window") and turn > 62:      # seen along its wall
            side = "left" if x < 0.5 else "right"; plain = what.split(" with ")[0]; edge += kind == "door"
            parts.append(f"in the {side} wall: {plain}, seen edge-on from along the wall so it shows only as a narrow upright strip with its frame, exactly as narrow as in the grey picture{cut}")
        else:
            angle = ", seen at an angle" if kind in ("door", "arch", "glass", "window") and turn > 35 else ""
            parts.append(f"{where}: {what}" + (", closed" if kind == "door" and "closed" not in what else "") + angle + cut); facing += kind == "door"
    if not parts:
        return "The view shows bare walls and floor only: no doors, no windows, no furniture."
    if facing: handles = f" Exactly {facing} door{'s face' if facing != 1 else ' faces'} the camera, {'with' if facing == 1 else 'each with'} one lever handle exactly where the grey picture has it."
    else: handles = " No door faces the camera in this view."
    if edge: handles += f" The {'door' if edge == 1 else str(edge) + ' doors'} in the side wall{'s' if edge != 1 else ''} must stay edge-on: never turn {'it' if edge == 1 else 'them'} to face the camera, never widen {'it' if edge == 1 else 'them'}, and draw no handle on {'it' if edge == 1 else 'them'} beyond the small one the grey picture shows."
    if not facing and not edge: handles = " There is no room door in this view: draw no door, no door frame and no door lever."
    return ("The view holds exactly these things: " + "; ".join(parts) + "." + handles + " No other door handles or door knobs anywhere."
            " Nothing else: no other doors, archways or windows, no extra furniture, no bench, no boxes, no rugs, no curtains over a bare wall.")


def look_text(film, room, variant="master"):
    """Materials and light for a room in words, from the plan ("look" on the set and on the room). The plate is made
    from the grey picture and these words alone: a photo of the old plate as a second picture gets its CONTENT copied
    (its doors, its sofa, its boxes), not only its materials."""
    sv, r = _plan_room(film, room); sl = sv.get("look", {}); mats = "; ".join(x for x in (sl.get("materials"), r.get("look")) if x)
    light = (sl.get("light_" + variant) or r.get("light_" + variant) or sl.get("light") or "soft natural daylight, no lamps switched on") if variant != "master" else (r.get("light") or sl.get("light") or "soft natural daylight, no lamps switched on")
    return mats, light


def overlay(clay, photo, out):
    """The blockout's edges drawn over the remade plate, for the eye, and a rough 0-1 score of how well they agree."""
    a = cv2.resize(cv2.imread(str(clay)), (cfg.W, cfg.H)); b = cv2.resize(cv2.imread(str(photo)), (cfg.W, cfg.H))
    ea = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.5), 20, 60)
    eb = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 2.0), 30, 90)
    near = cv2.dilate(eb, np.ones((13, 13), np.uint8)); score = float((near[ea > 0] > 0).mean()) if (ea > 0).any() else 0.0      # share of blockout edges with a plate edge within 6 px
    vis = b.copy(); vis[ea > 0] = (62, 255, 215); cv2.imwrite(str(out), np.hstack([a, vis]), [cv2.IMWRITE_JPEG_QUALITY, 88]); return round(score, 3)


def _room_loc(film, room):
    """The bible location that is this room's main plate (for a new view's description and variants)."""
    sp = pathlib.Path(film) / "bible" / "sets.json"
    if sp.exists():
        for sv in json.loads(sp.read_text()).values():
            r = sv.get("rooms", {}).get(room) if isinstance(sv, dict) else None
            if r:
                f = r.get("views", {}).get("front", {}).get("from", "")
                return f[4:] if f.startswith("loc:") else r.get("location")
    return None


ATTEMPT_SIZES = ["1024x576", "1280x720", "1088x608", "1216x688", "960x544"]


def replate(film, room, view="front", variant="master", tries=2, log=print, look="text", style_from=None, seed=None):
    """Remake a room's photo plate from the scaled blockout. -> report with the candidate path and the overlay.
    look "text" (default): the grey picture is the ONLY picture; materials and light come in words from the plan.
    look "plate": the old plate (or --style-from loc:ID[/variant]) goes in as a second picture; it gets its contents
    copied as well as its materials, so use it only to compare. A view with no bible location yet (a new view) is
    made the same way; `adopt` then creates the location."""
    from . import imagegen
    from .bible import Bible
    b = Bible(film); d = _dir(film); lid = _loc_of(film, room, view); clay = d / f"{room}__{view}.png"
    if not clay.exists(): plate(film, room, view, log=log)
    is_new = lid not in b.spec.get("locations", {}); _, r = _plan_room(film, room); pv = r.get("views", {}).get(view, {})
    if is_new and variant != "master":
        raise ValueError(f"{lid} is a new location: replate and adopt its master first; its {variant} variant is then made from that master by adopt")
    style = b.spec.get("style", ""); seen = in_view(film, room, view); mats, light = look_text(film, room, variant)
    desc = pv.get("desc") or (b.spec["locations"][lid].get("desc", "") if not is_new else "") or f"{r.get('name', room.lower())}, {view} view"
    name = r.get("name") or desc.split(":")[0]
    old = None
    if look == "plate":
        if style_from:
            sl, _, svr = style_from.replace("loc:", "").partition("/"); old = b.location(sl, svr or variant)
        elif not is_new: old = b.location(lid, variant)
        else:
            rl = _room_loc(film, room)
            if not rl: raise ValueError(f"{lid} has no plate of its own and the room has no other plate: use --look text, or --style-from loc:ID")
            old = b.location(rl, variant)
    if look == "text" and not mats:
        raise ValueError(f"the plan says nothing about materials: add \"look\": {{\"materials\": \"...\", \"light\": \"...\"}} to the set and \"look\": \"...\" to room {room} in bible/plan.json (docs/SCALE.md), or use --look plate")
    keep = ("Keep the exact geometry of the grey picture: every wall, corner, ceiling line, door, door frame, door handle, window and piece of furniture stays exactly where it is, "
            "at exactly the same size and shape, seen from the same camera. Do not add, remove or move anything.")
    if look == "text":
        refs = [clay]
        wording = [f"Turn this grey 3D model of a room into a photorealistic film still of {name}. {keep} {seen} Materials: {mats}. Light: {light}. No people. {style}",
                   f"A real photograph of the room this grey 3D model shows ({name}). {keep} {seen} Surfaces and colours: {mats}. Lighting: {light}. No people, no added objects. {style}",
                   f"Render this grey clay model as a photograph: {name}. Paint real materials onto the shapes that are already there and change no shape. {seen} {keep} Materials: {mats}. Light: {light}. Empty of people. {style}"]
    else:
        refs = [clay, old]
        wording = [f"Turn the grey 3D room in the first picture into a photorealistic film still of {name}. {keep} {seen} Take only the materials, colours, light and mood from the second picture, never its doors, windows, furniture or layout. No people. {style}",
                   f"Photorealistic version of the grey blockout in the first picture ({name}). {keep} {seen} Materials, colours, light and time of day as in the second picture, but none of its doors, windows, furniture or layout. No people. {style}"]
    # The edit model gives the same picture for the same words and size (a seed changes nothing we have seen), so every
    # attempt uses another wording x size pair. A run carries on where the last one for this plate stopped; --seed N picks
    # the pair to start from. Every attempt is kept (<LOC>__<variant>.a<N>.png + overlay) so a person can choose.
    rp = d / f"{lid}__{variant}.replate.json"; prev = json.loads(rp.read_text()) if rp.exists() else {}
    pool = [(w_, sz) for sz in ATTEMPT_SIZES for w_ in range(len(wording))]; start = int(seed) if seed is not None else int(prev.get("next_seed", 0)); best = None; atts = []
    for t in range(max(1, int(tries))):
        n = (start + t) % len(pool); wi, size = pool[n]; cand = d / f"{lid}__{variant}.a{n}.png"
        imagegen.edit(refs, wording[wi].strip(), cand, size=size, seed=1000 + n, log=lambda *_: None)
        sc_ = overlay(clay, cand, d / f"{lid}__{variant}.a{n}.overlay.jpg"); atts.append({"attempt": n, "size": size, "wording": wi, "geometry_match": sc_, "picture": str(cand), "overlay": str(d / f"{lid}__{variant}.a{n}.overlay.jpg")})
        if best is None or sc_ > best[0]: best = (sc_, cand, wi, n)
    out = d / f"{lid}__{variant}.png"; shutil.copy(best[1], out); shutil.copy(d / f"{lid}__{variant}.a{best[3]}.overlay.jpg", d / f"{lid}__{variant}.overlay.jpg")
    probs = [f"the plate follows only {best[0] * 100:.0f}% of the blockout's lines: look closely before adopting"] if best[0] < 0.5 else []
    rep = {"room": room, "view": view, "location": lid, "new_location": is_new, "variant": variant, "look": look, "candidate": str(out), "overlay": str(d / f"{lid}__{variant}.overlay.jpg"),
           "geometry_match": best[0], "chosen_attempt": best[3], "attempts": atts, "seed": start, "next_seed": (start + max(1, int(tries))) % len(pool), "ok": not probs, "problems": probs,
           "geometry_note": "a rough number (share of the grey picture's lines that have an edge near them in the plate). It has passed a bad plate and failed a clean one: the eye decides, the number only orders the attempts",
           "prompt": wording[best[2]].strip(), "in_view": seen, "desc": desc, "old_plate": str(old) if old else None,
           "look_for": "count the doors, handles and furniture against the grey picture; a door, archway, handle, bench, box or window the grey picture does not have is a reject",
           "next": f"look at every attempt; if one is right: python -m consistency.blockout {film} adopt {room} {view} [--attempt N]. If none is: run replate again, it makes new attempts"}
    rp.write_text(json.dumps(rep, indent=1))
    log("JSON:" + json.dumps(rep)); return rep


KEEP_SAME = "Keep the exact same room: every wall, door, door frame, door handle, window and piece of furniture in exactly the same places, same camera angle. Add nothing. "


def _variant_prompt(prompt):
    """A variant made from a blockout plate keeps the room as it is: the old prompts list things the old plate had
    (boxes, a half-open door), which would be painted back in. Only the part that says what changes is kept."""
    k = prompt.find("Change only"); return (KEEP_SAME + prompt[k:]) if k >= 0 else (KEEP_SAME + prompt)


def adopt(film, room, view="front", variant="master", log=print, force=False, variants=True, attempt=None):
    """Make an approved candidate the location master. For a location the bible has, the old plate is kept in
    blockouts/scaled/replaced/. For a new view the location is created in the bible (bible.json, refs/, the room's
    view in sets.json). With `variants` (default) the location's other versions (night ...) are then remade FROM the
    new master by the bible's own variant edits, so day and night share one geometry. The bible and set locks must
    then be renewed by a person (`bible lock --by NAME`, `sets lock --by NAME`) and the stills on the plate rebuilt."""
    import time
    from .bible import Bible, sha
    P = pathlib.Path(film).resolve(); b = Bible(film); d = _dir(film); lid = _loc_of(film, room, view); cand = d / f"{lid}__{variant}.png"
    rp = d / f"{lid}__{variant}.replate.json"; rr = json.loads(rp.read_text()) if rp.exists() else {}
    if attempt is not None:      # the attempt a person chose, not the one the rough number put first
        pick = d / f"{lid}__{variant}.a{int(attempt)}.png"
        if not pick.exists():
            raise ValueError(f"no attempt {attempt} for {lid}/{variant} (attempts: {sorted(int(p.stem.split('.a')[-1]) for p in d.glob(f'{lid}__{variant}.a*.png'))})")
        shutil.copy(pick, cand); ov = d / f"{lid}__{variant}.a{int(attempt)}.overlay.jpg"
        if ov.exists(): shutil.copy(ov, d / f"{lid}__{variant}.overlay.jpg")
        rr["chosen_attempt"] = int(attempt); rr["chosen_by"] = "a person (adopt --attempt)"; rp.write_text(json.dumps(rr, indent=1))
    if not cand.exists():
        raise ValueError(f"no candidate {cand.name}: run replate first")
    bj = P / "bible" / "bible.json"; spec = json.loads(bj.read_text()); is_new = lid not in spec.get("locations", {}); keep = d / "replaced"; keep.mkdir(exist_ok=True); kept = []; at = time.time()
    if is_new:
        if variant != "master":
            raise ValueError(f"{lid} is not in the bible yet: adopt its master first")
        src = spec["locations"].get(_room_loc(film, room) or "", {}); seed = P / "refs" / f"{lid}.png"; seed.parent.mkdir(exist_ok=True); shutil.copy(cand, seed)
        spec.setdefault("locations", {})[lid] = {"desc": rr.get("desc") or f"{room.lower()}, {view} view", "seed": f"refs/{lid}.png", "from_blockout": {"room": room, "view": view},
                                                 "variants": {v: {"prompt": _variant_prompt(vs["prompt"])} for v, vs in src.get("variants", {}).items()} if variants else {}}
        bj.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
        sp = P / "bible" / "sets.json"
        if sp.exists():      # the room gets the new view, so the set knows which plate shows it
            sets = json.loads(sp.read_text())
            for sv in sets.values():
                if isinstance(sv, dict) and room in sv.get("rooms", {}):
                    _, r = _plan_room(film, room); sv["rooms"][room].setdefault("views", {})[view] = {"from": f"loc:{lid}", "facing": r.get("views", {}).get(view, {}).get("why", "")}
            sp.write_text(json.dumps(sets, indent=1, ensure_ascii=False))
    else:
        old = b.location(lid, variant); k = keep / f"{lid}__{variant}.png"
        if k.exists(): k = keep / f"{lid}__{variant}.{int(os.path.getmtime(old))}.png"      # never write over an earlier original
        shutil.copy(old, k); kept.append(str(k)); shutil.copy(cand, old)
        if variant == "master" and variants:      # its other versions were made from the old master: set them aside so they are made again from the new one
            st = json.loads((P / "bible" / "state.json").read_text()) if (P / "bible" / "state.json").exists() else {"locs": {}}
            for v, vs in spec["locations"][lid].get("variants", {}).items():
                vp = P / "bible" / "masters" / "_loc" / lid / f"{v}.png"
                if vp.exists():
                    k = keep / f"{lid}__{v}.png"
                    if k.exists(): k = keep / f"{lid}__{v}.{int(os.path.getmtime(vp))}.png"
                    shutil.move(str(vp), str(k)); kept.append(str(k))
                st.get("locs", {}).get(lid, {}).pop(v, None)
                if "Keep the exact same room: every wall" not in vs["prompt"]:
                    vs["prompt_before_blockout"] = vs["prompt"]; vs["prompt"] = _variant_prompt(vs["prompt"])
            (P / "bible" / "state.json").write_text(json.dumps(st)); bj.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    made = []
    if variant == "master":
        b = Bible(film); before = {p.name for p in (b.M / "_loc" / lid).glob("*.png")} if (b.M / "_loc" / lid).exists() else set()
        b.build_locations(log)      # a new master from its seed; every missing variant as an edit of the master
        made = sorted(p.name for p in (b.M / "_loc" / lid).glob("*.png") if p.name not in before)
    master = Bible(film).location(lid, variant)
    ad = scale.adopted(film); ad[f"{lid}/{variant}"] = {"room": room, "view": view, "sha": sha(master), "at": at}; (d / "adopted.json").write_text(json.dumps(ad, indent=1))
    rep = {"location": lid, "new_location": is_new, "variant": variant, "master": str(master), "made": made, "old_kept": kept,
           "look_at": [str(p) for p in sorted((Bible(film).M / "_loc" / lid).glob("*.png"))],
           "next": [f"look at every picture under look_at (a variant is a new picture: count its doors and handles too)",
                    f"python -m consistency.bible {film} lock --by NAME   (masters changed: nothing renders on this film until the lock is renewed; a person's approval is recorded separately)",
                    f"python -m consistency.sets {film} lock --by NAME   (only when a new view was added)" if is_new else "",
                    "rebuild the scene stills that use this plate (stills --force) and re-shoot their shots"]}
    rep["next"] = [x for x in rep["next"] if x]
    log("JSON:" + json.dumps(rep)); return rep


def status(film):
    plan = scale.load_plan(film); d = _dir(film)
    if plan is None:
        return {"ok": False, "summary": "no measured plan for this film", "problems": [f"{scale.plan_path(film)} is missing"], "next_actions": ["write bible/plan.json (docs/SCALE.md), then: blockout build"]}
    rooms = {r: {"size_m": v.get("size"), "views": list(v.get("views", {"front": {}})), "grey_plates": sorted(p.name for p in d.glob(f"{r}__*.png")),
                 "tilted_views": {vw: round(tilt(film, r, vw), 1) for vw in v.get("views", {"front": {}}) if tilt(film, r, vw) is not None and abs(tilt(film, r, vw)) > TILT_MAX}}
             for sv in plan["sets"].values() for r, v in sv["rooms"].items() if v.get("size")}
    return {"ok": True, "camera": plan["camera"], "people_m": {c: (v["height_m"] if isinstance(v, dict) else v) for c, v in plan.get("people", {}).items()}, "rooms": rooms,
            "built": [p.name for p in d.glob("*.blend")], "adopted_plates": sorted(scale.adopted(film)), "layout_clips": sorted(p.name for p in d.glob("*.mp4")), "plate_candidates": sorted(p.name for p in d.glob("*__*.png") if not any(p.name.startswith(r + "__") for r in rooms)),
            "summary": f"film camera {plan['camera']['lens_mm']:.0f} mm at {plan['camera']['height_m']} m; {len(rooms)} rooms in the plan"}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    pos = [x for i, x in enumerate(a[2:], 2) if not x.startswith("--") and a[i - 1] not in ("--variant", "--tries", "--frames", "--open", "--look", "--style-from", "--seed", "--attempt")]
    try:
        if a[1] == "build": r = build(a[0]); sys.exit(0 if r["ok"] else 1)
        elif a[1] == "plate": plate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", "--dry" in a, doors={k: float(v) for k, v in (x.split("=") for x in opt("--open", "").split(",") if "=" in x)})
        elif a[1] == "shot": shot(a[0], pos[0], pos[1], "--dry" in a)
        elif a[1] == "layout": layout(a[0], pos[0], pos[1], opt("--frames", 121), "--dry" in a)
        elif a[1] == "replate": replate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), int(opt("--tries", 2)), look=opt("--look", "text"), style_from=opt("--style-from"), seed=opt("--seed"))
        elif a[1] == "adopt": adopt(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), force="--force" in a, variants="--no-variants" not in a, attempt=opt("--attempt"))
        elif a[1] == "status": print("JSON:" + json.dumps(status(a[0])))
        else: print(__doc__); sys.exit(2)
    except ValueError as e:
        print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
