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
       python -m consistency.blockout <film> still <SCENE> <SHOT> [--frame 0|last|N] [--variant night]
                                             the base of a still: the room's plate with everyone laid on where the blocking has them
       python -m consistency.blockout <film> replate <ROOM> [view] [--tries 2] [--seed N] [--look text|plate] [--style-from loc:ID]
       python -m consistency.blockout <film> adopt <ROOM> [view] [--attempt N] [--no-variants] [--edit-variants]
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
    side["blocking_sha"] = scale.blocking_sha(blocking); (d / f"{name}.scale.json").write_text(json.dumps(side, indent=1))      # which blocking these numbers belong to: a restaged shot must not be judged against its old layout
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
        imagegen.edit(refs, wording[wi].strip(), cand, size=size, seed=1000 + n, log=lambda *_: None, model=b.edit_model)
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


def _variant_spec(name, vs, edit=False):
    """How a location's other version is made from an adopted master. A night (or dusk, dim) version is a GRADE of the
    master: an edit repainted the room (sun patches on the floor, a window drawn into a door). Anything else, or
    everything with edit=True, stays an edit with the prompt cut down to what changes."""
    from . import grade as grade_
    if vs.get("grade"): return {k: v for k, v in vs.items() if k != "prompt_before_blockout"}
    g = next((k for k in grade_.PRESETS if k in name.lower()), None)
    if g and not edit: return {"grade": g, "prompt_was": vs.get("prompt_before_blockout") or vs.get("prompt", "")}
    return {"prompt": vs["prompt"] if "Keep the exact same room: every wall" in vs.get("prompt", "") else _variant_prompt(vs.get("prompt", "")), **({"prompt_before_blockout": vs["prompt"]} if "Keep the exact same room: every wall" not in vs.get("prompt", "") else {})}


def _variant_prompt(prompt):
    """A variant made from a blockout plate keeps the room as it is: the old prompts list things the old plate had
    (boxes, a half-open door), which would be painted back in. Only the part that says what changes is kept."""
    k = prompt.find("Change only"); return (KEEP_SAME + prompt[k:]) if k >= 0 else (KEEP_SAME + prompt)


def restore(film, lid, log=print):
    """Put a location's ORIGINAL pictures back: the photo plates that `adopt` set aside in blockouts/scaled/replaced/
    when it made the blockout's repainted room the master. For a film whose repainted rooms came out as bare showrooms
    (Flat 1104, 18 Nov 2026) this is the way back to rooms that look lived in. Nothing is deleted: the repainted
    pictures move to blockouts/scaled/unadopted/. The location's adoption record is taken out (its camera is from now
    on the plate's calibration: `calib solve`, docs/STAGE.md). The bible lock must then be renewed by a person, and
    stills and takes made on the repainted room are stale. -> report"""
    import time
    from .bible import Bible, sha
    from . import continuity, faces as faces_
    P = pathlib.Path(film).resolve(); b = Bible(film); d = _dir(film); keep = d / "replaced"; away = d / "unadopted"; back, moved = [], []
    if lid not in b.spec.get("locations", {}): raise ValueError(f"{lid} is not a location of this film")
    for orig in sorted(keep.glob(f"{lid}__*.png")):
        var = orig.stem.split("__", 1)[1]
        if "." in var: continue      # a later copy of an already replaced plate (name.<time>.png): the first one is the original
        cur = b.M / "_loc" / lid / f"{var}.png"
        if cur.exists() and sha(cur) == sha(orig): continue
        if cur.exists():
            away.mkdir(exist_ok=True); k = away / f"{lid}__{var}.{int(os.path.getmtime(cur))}.png"; shutil.move(str(cur), str(k)); moved.append(str(k))
        cur.parent.mkdir(parents=True, exist_ok=True); shutil.copy(orig, cur); back.append(str(cur))
        b.state["locs"].setdefault(lid, {})[var] = {"sig": continuity.background_sig(faces_.read(cur)), "restored_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not back:
        return {"ok": False, "location": lid, "problems": [f"no original pictures of {lid} are waiting in {keep} (or they are already back)"]}
    b.save_state(); ad = scale.adopted(film); gone = {k: ad.pop(k) for k in [k for k in ad if k.split("/")[0] == lid]}
    if gone:
        (d / "adopted.json").write_text(json.dumps(ad, indent=1)); up = d / "unadopted.json"; old_ = json.loads(up.read_text()) if up.exists() else []
        up.write_text(json.dumps(old_ + [{"at": time.strftime("%Y-%m-%d %H:%M:%S"), "location": lid, "records": gone}], indent=1))
    log(f"[blockout] {lid}: {len(back)} original picture(s) back, the repainted ones kept in {away}")
    return {"ok": True, "location": lid, "restored": back, "repainted_kept": moved, "look_at": back,
            "next": [f"calibrate it: python -m consistency.calib {film} solve {lid} --ref what:height_m:floor_y:top_y (two things of known height), and look at the sheet",
                     "a person renews the locks: bible lock --by NAME, sets lock --by NAME",
                     f"stills and takes made on the repainted {lid} are stale: make the stills again with recipe \"stage\" (docs/STAGE.md)"]}


def adopt(film, room, view="front", variant="master", log=print, force=False, variants=True, attempt=None, edit_variants=False):
    """Make an approved candidate the location master. For a location the bible has, the old plate is kept in
    blockouts/scaled/replaced/. For a new view the location is created in the bible (bible.json, refs/, the room's
    view in sets.json). With `variants` (default) the location's other versions are then remade FROM the new master:
    night, dusk and dim versions as a GRADE (plain image maths, nothing can move), anything else as an edit
    (edit_variants=True forces edits for all). Day and night share one geometry. The bible and set locks must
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
                                                 "variants": {v: _variant_spec(v, vs, edit_variants) for v, vs in src.get("variants", {}).items()} if variants else {}}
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
                st.get("locs", {}).get(lid, {}).pop(v, None); spec["locations"][lid]["variants"][v] = _variant_spec(v, vs, edit_variants)
            (P / "bible" / "state.json").write_text(json.dumps(st)); bj.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    made = []
    if variant == "master":
        b = Bible(film); before = {p.name for p in (b.M / "_loc" / lid).glob("*.png")} if (b.M / "_loc" / lid).exists() else set()
        b.build_locations(log)      # a new master from its seed; every missing variant as an edit of the master
        made = sorted(p.name for p in (b.M / "_loc" / lid).glob("*.png") if p.name not in before)
    master = Bible(film).location(lid, variant)
    sp = d / f"{room}__{view}.scale.json"; sj = json.loads(sp.read_text()) if sp.exists() else {}      # the camera and the doors this plate was made with: the view may be changed in the plan later
    ad = scale.adopted(film); ad[f"{lid}/{variant}"] = {"room": room, "view": view, "sha": sha(master), "at": at, "cam": sj.get("frame", {}).get("cam"), "doors": sj.get("doors", {})}; (d / "adopted.json").write_text(json.dumps(ad, indent=1))
    rep = {"location": lid, "new_location": is_new, "variant": variant, "master": str(master), "made": made, "old_kept": kept,
           "look_at": [str(p) for p in sorted((Bible(film).M / "_loc" / lid).glob("*.png"))],
           "next": [f"look at every picture under look_at (a variant is a new picture: count its doors and handles too)",
                    f"python -m consistency.bible {film} lock --by NAME   (masters changed: nothing renders on this film until the lock is renewed; a person's approval is recorded separately)",
                    f"python -m consistency.sets {film} lock --by NAME   (only when a new view was added)" if is_new else "",
                    "rebuild the scene stills that use this plate (stills --force) and re-shoot their shots"]}
    rep["next"] = [x for x in rep["next"] if x]
    log("JSON:" + json.dumps(rep)); return rep


# ---------------------------------------------------------------- a still straight from the blocking
def _M(fwd):
    """World -> camera rows (right, down, forward) of a camera with no roll that looks along fwd."""
    f = np.array(fwd, float); f /= np.linalg.norm(f); r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r); return np.stack([r, -np.cross(r, f), f])


def _turn_plate(img, cam_plate, cam_now, W, H):
    """The plate as a camera sees it that stands in the same place but looks elsewhere or through another lens (exact:
    nothing moves against anything else when a camera only turns). -> (picture, share of the frame the plate covers)"""
    K0 = np.array([[cam_plate["f"] * W, 0, W / 2], [0, cam_plate["f"] * W, H / 2], [0, 0, 1.0]]); K1 = np.array([[cam_now["f"] * W, 0, W / 2], [0, cam_now["f"] * W, H / 2], [0, 0, 1.0]])
    Hm = K1 @ _M(cam_now["forward"]) @ _M(cam_plate["forward"]).T @ np.linalg.inv(K0)
    return cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), float((cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (W, H)) > 127).mean())


def _plate_cam(film, room, view, lid, variant):
    """The camera and door state an adopted plate was made with (kept at adoption; older adoptions fall back to the
    view's current projection)."""
    ad = scale.adopted(film); rec = ad.get(f"{lid}/{variant}") or ad.get(f"{lid}/master")
    if rec is None:
        raise ValueError(f"the plate of {room}/{view} ({lid}) was not made from the blockout, so its camera is unknown and nobody can be placed on it: replate and adopt it first")
    cam = rec.get("cam")
    if not cam or "pos" not in cam:
        sp = _dir(film) / f"{room}__{view}.scale.json"; cam = json.loads(sp.read_text()).get("frame", {}).get("cam") if sp.exists() else None
        if not cam or "pos" not in cam:
            raise ValueError(f"the projection of {room}/{view} is from an older build: run `blockout {film} plate {room} {view} --dry` once (it only rewrites the numbers)")
    return cam, rec.get("doors", {})


def lay_people(img, pastes):
    """The pasted people of a blocking still laid onto a picture (the plate, or the picture an edit made of it), far
    ones first, each at exactly the size and place the blocking gave. No model touches them, so nothing can re-scale
    them (an edit enlarged standing people by 1.4 to 1.7, Flat 1104, 17 Nov 2026). They are fitted to the picture by
    plain image maths instead: brightness and colour cast taken from what surrounds them, a soft shadow where the feet
    stand, a slightly soft edge. img: BGR uint8 at the frame size -> BGR uint8."""
    out = img.astype(np.float32); H, W = out.shape[:2]
    def mask(p):
        m = cv2.imread(str(p), 0) if p and pathlib.Path(p).exists() else None
        return None if m is None else cv2.resize(m, (W, H)).astype(np.float32) / 255.0
    for q in sorted(pastes, key=lambda q: -q["dist_m"]):
        fg = cv2.imread(str(q["cut"]), cv2.IMREAD_UNCHANGED)
        if fg is None: continue
        ys, xs = np.where(fg[..., 3] > 40); fg = fg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; th, tw, left, top = q["height_px"], q["width_px"], q["left"], q["top"]
        fg = cv2.resize(fg, (tw, th), interpolation=cv2.INTER_AREA if th < fg.shape[0] else cv2.INTER_LANCZOS4)
        X0, Y0, X1, Y1 = max(0, left), max(0, top), min(W, left + tw), min(H, top + th)
        if X1 <= X0 or Y1 <= Y0: continue
        sub = fg[Y0 - top:Y1 - top, X0 - left:X1 - left].astype(np.float32); al = cv2.GaussianBlur(cv2.erode(sub[..., 3], np.ones((3, 3), np.uint8)), (0, 0), 0.9) / 255.0
        hide = np.zeros((H, W), np.float32)
        for mp in [q.get("occ")] + list(q.get("behind", [])):      # the bed, the door frame, a nearer person: they stay in front
            m_ = mask(mp)
            if m_ is not None: hide = np.maximum(hide, m_)
        al = al * (1 - hide[Y0:Y1, X0:X1])
        if float(al.sum()) < 20: continue
        # the light around the figure: a band of the picture round its box, the figure's own area left out
        gx, gy = int(0.6 * tw) + 8, int(0.12 * th) + 8; RX0, RY0, RX1, RY1 = max(0, X0 - gx), max(0, Y0 - gy), min(W, X1 + gx), min(H, Y1 + gy)
        ring = np.ones((RY1 - RY0, RX1 - RX0), bool); ring[Y0 - RY0:Y1 - RY0, X0 - RX0:X1 - RX0] = al < 0.05
        lab_bg = cv2.cvtColor(np.clip(out[RY0:RY1, RX0:RX1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)[ring]
        lab = cv2.cvtColor(np.clip(sub[..., :3], 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32); w_ = al / max(1e-6, float(al.sum()))
        Lf = float((lab[..., 0] * w_).sum()); Lb = float(np.median(lab_bg[:, 0])); ab = np.median(lab_bg[:, 1:], 0)
        g = float(np.clip((Lb * 0.9 + 14.0) / max(12.0, Lf), 0.12, 1.2))      # a person is lit like the room round them: in a dark room they go dark with it
        lab[..., 0] = np.clip(lab[..., 0] * g, 0, 255); keep = 0.55 + 0.45 * min(1.0, g)      # darker light carries less of a person's own colour
        for k in (1, 2): lab[..., k] = 128 + (lab[..., k] - 128) * keep + (ab[k - 1] - 128) * 0.55
        rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        if top + th <= H - 2:      # the feet are in the picture: a soft shadow where they touch the floor
            row = al[max(0, al.shape[0] - max(3, th // 12)):, :].max(0); cols = np.where(row > 0.3)[0]
            if len(cols) > 2 and float(hide[min(H - 1, top + th - 2), min(W - 1, max(0, left + tw // 2))]) < 0.5:
                cx = X0 + int((cols[0] + cols[-1]) / 2); rx = max(6, int((cols[-1] - cols[0]) * 0.7)); ry = max(3, int(th * 0.035)); sh_ = np.zeros((H, W), np.float32)
                cv2.ellipse(sh_, (cx, top + th - ry // 2), (rx, ry), 0, 0, 360, 1.0, -1); sh_ = cv2.GaussianBlur(sh_, (0, 0), max(2.0, th * 0.02)) * (1 - hide); out *= (1 - 0.42 * sh_)[..., None]
        out[Y0:Y1, X0:X1] = out[Y0:Y1, X0:X1] * (1 - al[..., None]) + rgb * al[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def still(film, scene_id, shot_id, frame="0", variant=None, log=print):
    """One frame of a shot's blocking as the base of a still: the room's adopted photo plate for that camera, with every
    person laid on at the dummy's place and size. A standing person whose full-length master exists is pasted from it
    (front or back as they stand to the camera), behind whatever furniture or door frame is in front of them; everyone
    else, and any door that stands differently from the plate, is laid on in grey for the still's one edit to turn
    into the real thing. Pasted people are laid on AFTER that edit (lay_people), so nothing can re-scale them; a still
    with no grey thing in it needs no edit at all. Positions and heights are exact by construction.
    frame: "0" | "last" | N. -> report {"base", "sidecar", "prompt", "refs", "chars", "people", "doors", "edit", ...}"""
    from .scene import Scene
    from .bible import Bible
    sc_ = Scene(film, scene_id); sh = sc_.shot(shot_id); b = sc_.bible; bl = sh.get("blocking")
    if not bl:
        raise ValueError(f"{shot_id} has no \"blocking\": say who stands where in the room, in metres (docs/SCALE.md)")
    n = int(sh["frames"]); fi = 0 if str(frame) in ("0", "first", "start") else n - 1 if str(frame) in ("last", "end") else max(0, min(n - 1, int(frame)))
    room = bl["room"]; d = _dir(film) / "stills"; d.mkdir(exist_ok=True); name = f"{scene_id}_{shot_id}_f{fi}"; W, H = cfg.W, cfg.H
    _run(film, {"do": "still", "blocking": bl, "frames": n, "frame": fi, "name": name, "out": str(d), "dry": True}, log)      # numbers first: which plate is this camera on
    side = json.loads((d / f"{name}.scale.json").read_text()); cam = side["frames"]["0"]["cam"]; _, r = _plan_room(film, room); best = None
    for vw in r.get("views", {"front": {}}):
        lid = _loc_of(film, room, vw)
        try: pc, pdoors = _plate_cam(film, room, vw, lid, "master")
        except ValueError: continue
        off = float(np.linalg.norm(np.array(pc["pos"]) - np.array(cam["pos"]))); ang = float(np.degrees(np.arccos(np.clip(np.dot(pc["forward"], cam["forward"]), -1, 1))))
        if off < 0.06 and (best is None or ang < best[0]): best = (ang, vw, lid, pc, pdoors)
    if best is None:
        raise ValueError(f"at frame {fi} the camera of {shot_id} stands where no adopted plate of {room} was made (views: {list(r.get('views', {}))}). A still needs the camera on a room view: "
                         f"use the shot's first frame, or add a view at this camera position to the plan, then plate, replate and adopt it")
    ang, vw, lid, pc, pdoors = best; var = variant or (sc_.spec.get("location", "").partition("/")[2] or "master")
    if not (b.M / "_loc" / lid / f"{var}.png").exists(): var = "master"
    plate_p = b.location(lid, var); plate = cv2.resize(cv2.imread(str(plate_p)), (W, H), interpolation=cv2.INTER_AREA); cover = 1.0
    if ang > 0.2 or abs(pc["f"] - cam["f"]) > 0.005 * pc["f"]:
        plate, cover = _turn_plate(plate, pc, cam, W, H)
        if cover < 0.9:
            raise ValueError(f"the camera of {shot_id} looks {ang:.0f} degrees away from the {room}/{vw} plate: only {cover:.0%} of the frame is covered by it. Add a view for this camera to the plan")
    _run(film, {"do": "still", "blocking": bl, "frames": n, "frame": fi, "name": name, "out": str(d), "plate_doors": pdoors}, log)
    side = json.loads((d / f"{name}.scale.json").read_text()); sn = side["frames"]["0"]
    grey = cv2.imread(str(d / f"{name}.grey.png")); grey = cv2.cvtColor(cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32); base = plate.astype(np.float32)
    amb = float(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).mean())
    grey = grey * float(np.clip((amb + 25.0) / 165.0, 0.18, 1.0))      # grey things sit in the room's own light level: a bright mannequin in a night plate makes the edit light the room
    def lay(mask_path):
        if not pathlib.Path(mask_path).exists(): return None
        m = cv2.imread(str(mask_path), 0)
        return None if m is None else (m.astype(np.float32) / 255.0)[..., None]
    doors = []; md = lay(d / f"{name}.mask_doors.png")
    if md is not None and float(md.mean()) > 0.0005:
        gr = cv2.imread(str(d / f"{name}.grey_room.png")); gr = grey if gr is None else cv2.cvtColor(cv2.cvtColor(gr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * float(np.clip((amb + 25.0) / 165.0, 0.18, 1.0))
        base[:] = base * (1 - md) + gr * md; _, rr = _plan_room(film, room)      # the door from the grey picture WITHOUT people
        for o in rr.get("openings", []):
            now = [v for k, v in side["doors"].items() if k.endswith("/" + o["id"])]
            if o.get("kind", "door") == "door" and now and abs(now[0] - float(pdoors.get(f"{room}/{o['id']}", 0.0))) > 1.0:
                doors.append({"id": o["id"], "open_deg": now[0], "look": o.get("look") or "a door"})
    people = []; refs = []; chars = {}; pastes = []; drawn = []      # drawn: (distance, mask file) of the people the edit draws, so a pasted person further away goes behind them
    for c, pp in sorted(sn["people"].items(), key=lambda kv: -kv[1].get("feet_dist_m", kv[1]["dist_m"])):      # far ones first, so nearer people cover them
        m = lay(d / f"{name}.mask_{c}.png")
        if not pp["in_front"] or m is None or float((m > 0.5).sum()) < 60:
            people.append({"char": c, "mode": "not in view"}); continue
        cos = sc_.cast.get(c) if isinstance(sc_.cast.get(c), str) else None; posture = pp.get("posture", "standing"); toward = pp.get("toward_deg", 0.0)
        cut = None
        if posture == "standing" and cos and (toward < 50 or toward > 130): cut = b.body(c, cos, back=toward > 130)
        x0 = y0 = x1 = y1 = None
        if cut is not None:      # the locked full-length master, scaled to the dummy's height, feet on the dummy's feet. It goes on AFTER any edit, so no edit can re-scale it.
            fg = cv2.imread(str(cut), cv2.IMREAD_UNCHANGED); ys, xs = np.where(fg[..., 3] > 40); fh, fw = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
            th = max(8, int(round((pp["feet_y"] - pp["top_y"]) * H))); tw = max(2, int(round(fw * th / fh))); left = int(round(pp["feet"][0] * W - tw / 2)); top = int(round(pp["feet_y"] * H)) - th
            X0, Y0, X1, Y1 = max(0, left), max(0, top), min(W, left + tw), min(H, top + th)
            if X1 > X0 and Y1 > Y0:
                x0, y0, x1, y1 = X0, Y0, X1, Y1
                pastes.append({"char": c, "cut": str(cut), "height_px": th, "width_px": tw, "left": left, "top": top, "dist_m": pp.get("feet_dist_m", pp["dist_m"]),
                               "occ": str(d / f"{name}.occ_{c}.png") if (d / f"{name}.occ_{c}.png").exists() else None})
        mode = ("master front" if toward < 50 else "master back") if x0 is not None else "grey dummy"
        if x0 is None:
            base[:] = base * (1 - m) + grey * m; ys, xs = np.where(m[..., 0] > 0.5); x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            ref = None; rg = b.body(c, cos, back=toward > 130) if cos else None
            if rg is not None:      # the person alone on flat grey: the studio picture itself has a lit floor, which an edit painted into the room as a white disc under the feet
                cu = cv2.imread(str(rg), cv2.IMREAD_UNCHANGED); al_ = cu[..., 3:4].astype(np.float32) / 255.0
                ref = d / f"{name}.ref_{c}.png"; cv2.imwrite(str(ref), (cu[..., :3].astype(np.float32) * al_ + 118.0 * (1 - al_)).astype(np.uint8))
            if ref is None: ref = (b.M / c / f"costume_{cos}.png") if cos and (b.M / c / f"costume_{cos}.png").exists() else b.seed(c)
            refs.append(ref); drawn.append((pp.get("feet_dist_m", pp["dist_m"]), str(d / f"{name}.mask_{c}.png")))
        people.append({"char": c, "mode": mode, "posture": posture, "toward_deg": toward, "costume": cos, "eye": pp["eye"], "eye_distance_px": pp["ipd_px"], "box": [x0, y0, x1, y1], "dist_m": pp["dist_m"],
                       "ref": len(refs) + 1 if mode == "grey dummy" else None})
        big = pp["ipd_px"] >= 20; front = toward < 70 and posture != "lying"
        chars[c] = {"face": bool(big and front), "posture": posture, **({} if big and front else {"why": "lying down" if posture == "lying" else "turned away from the camera" if not front else f"too small in this frame (about {pp['ipd_px']:.0f} px between the eyes)"})}
        if pp.get("lies"):      # a lying body: where its head end is in the picture
            dx = (pp["lies"]["head"][0] - pp["lies"]["feet"][0]) * W; dy = (pp["lies"]["head"][1] - pp["lies"]["feet"][1]) * H
            people[-1]["head_side"] = ("left" if dx < 0 else "right") if abs(dx) > abs(dy) else ("far" if dy < 0 else "near")
    for q in pastes: q["behind"] = [mp for dist, mp in drawn if dist < q["dist_m"]]      # people the edit draws who stand nearer than this pasted one
    edit_base = np.clip(base, 0, 255).astype(np.uint8); out = d / f"{name}.base.png"; ep = d / f"{name}.edit.png"
    cv2.imwrite(str(ep), edit_base); cv2.imwrite(str(out), lay_people(edit_base, pastes))      # .edit.png is what an edit sees (no pasted people); .base.png has everyone
    # the one edit: what each grey thing is, and that everything else stays
    seen = sorted([q for q in people if q["mode"] != "not in view"], key=lambda q: q["box"][0]); parts = []; POSE = {"standing": "standing", "sitting": "sitting on the edge with the feet down", "sitting_up": "sitting up with the legs stretched out", "lying": "lying flat on the back"}
    def turned(t): return "facing the camera" if t < 35 else "turned three-quarters toward the camera" if t < 70 else "seen from the side" if t < 110 else "turned three-quarters away from the camera" if t < 145 else "seen from behind, back to the camera"
    dummies = [q for q in seen if q["mode"] == "grey dummy"]; pasted = []      # pasted people are not in the picture the edit sees: they are laid on afterwards, so the edit can say nothing about them
    if dummies:
        parts.append(f"The picture is a real room with {len(dummies)} grey mannequin{'s' if len(dummies) != 1 else ''} in it. Replace each grey mannequin with the real person described, exactly where the mannequin is, exactly as large, in the same pose, turned the same way, feet and body touching the same things. From left to right:")
        for k, q in enumerate(dummies):
            ch = b.chars[q["char"]]; cs = (ch.get("costumes", {}).get(q["costume"], {}) if q["costume"] else {}); wear = ", ".join(x for x in (cs.get("desc"), cs.get("legs")) if x)
            how = ("lying flat on the back, " + {"far": "head away from the camera and feet toward it", "near": "head toward the camera and feet away from it", "left": "head at the left, feet at the right", "right": "head at the right, feet at the left"}[q.get("head_side", "far")]) if q["posture"] == "lying" else f"{POSE.get(q['posture'], q['posture'])}, {turned(q['toward_deg'])}"
            parts.append(f"mannequin {k + 1} is {ch['who']} ({ch.get('look', '')}), {how}" + (f", wearing {wear}" if wear else "") + f"; this is the person in picture {q['ref']}.")
        parts.append("No grey mannequin part may remain. The reference pictures show only who each person is and what they wear: bring nothing else from them into the room, no grey backdrop, no studio floor, no disc or patch of light under the feet; each person stands on the room's own floor in the room's own light.")
    if pasted:
        parts.append(f"{'The other ' if dummies else 'The '}{len(pasted)} {'person is' if len(pasted) == 1 else 'people are'} already in place and at the right size: keep {'them' if len(pasted) != 1 else 'that person'} exactly where they are, the same size, the same face, the same clothes; "
                     "only make them belong in the room: the room's light and colour on them, a soft contact shadow at the feet, no cut-out edge.")
    for q in doors:
        parts.append(f"The grey door is {q['look']}, standing open by about {abs(q['open_deg']):.0f} degrees exactly as the grey shape shows; through the doorway only a dark corridor is seen." if abs(q["open_deg"]) > 1 else f"The grey door is {q['look']}, closed.")
    parts.append("Change nothing else: the room, the furniture, the doors and the camera stay exactly as they are; add no other person and no other object.")
    rep = {"name": name, "scene": scene_id, "shot": shot_id, "frame": fi, "room": room, "view": vw, "plate": str(plate_p), "plate_turned_deg": round(ang, 2), "plate_cover": round(cover, 3), "base": str(out),
           "edit_base": str(ep), "pastes": pastes, "sidecar": str(d / f"{name}.scale.json"), "people": people, "doors": doors, "chars": chars, "refs": [str(x) for x in refs], "edit": bool(dummies or doors),
           "prompt": " ".join(parts) if (dummies or doors) else "", "next": "put a still with recipe \"blocking\" on the scene (\"shot\", \"frame\"), build it, and use it as the shot's still or end_still"}
    (d / f"{name}.still.json").write_text(json.dumps(rep, indent=1)); log("JSON:" + json.dumps(rep)); return rep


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
    pos = [x for i, x in enumerate(a[2:], 2) if not x.startswith("--") and a[i - 1] not in ("--variant", "--tries", "--frames", "--open", "--look", "--style-from", "--seed", "--attempt", "--frame")]
    try:
        if a[1] == "build": r = build(a[0]); sys.exit(0 if r["ok"] else 1)
        elif a[1] == "plate": plate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", "--dry" in a, doors={k: float(v) for k, v in (x.split("=") for x in opt("--open", "").split(",") if "=" in x)})
        elif a[1] == "shot": shot(a[0], pos[0], pos[1], "--dry" in a)
        elif a[1] == "layout": layout(a[0], pos[0], pos[1], opt("--frames", 121), "--dry" in a)
        elif a[1] == "still": still(a[0], pos[0], pos[1], opt("--frame", "0"), opt("--variant"))
        elif a[1] == "replate": replate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), int(opt("--tries", 2)), look=opt("--look", "text"), style_from=opt("--style-from"), seed=opt("--seed"))
        elif a[1] == "restore": print("JSON:" + json.dumps(restore(a[0], pos[0])))
        elif a[1] == "adopt": adopt(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), force="--force" in a, variants="--no-variants" not in a, attempt=opt("--attempt"), edit_variants="--edit-variants" in a)
        elif a[1] == "status": print("JSON:" + json.dumps(status(a[0])))
        else: print(__doc__); sys.exit(2)
    except ValueError as e:
        print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
