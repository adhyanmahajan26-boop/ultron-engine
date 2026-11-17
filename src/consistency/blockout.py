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
       python -m consistency.blockout <film> replate <ROOM> [view] [--variant night] [--tries 2]
       python -m consistency.blockout <film> adopt <ROOM> [view] [--variant night]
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
    log(f"[blockout] {room}/{view}: {'projection only' if dry else p}"); return p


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


def in_view(film, room, view):
    """What the blockout really shows in a room view, in words, from the projection it wrote: the plate prompt names
    exactly these things, so that nothing else (a door from the old plate, a second handle, a bench) gets drawn in."""
    sp = _dir(film) / f"{room}__{view}.scale.json"
    if not sp.exists():
        return ""
    refs = json.loads(sp.read_text()).get("frame", {}).get("refs", {}); parts = []; doors = 0
    for rid, r in sorted(refs.items(), key=lambda kv: kv[1]["box"][0]):
        x = (r["box"][0] + r["box"][2]) / 2; where = "far left" if x < 0.15 else "left" if x < 0.4 else "centre" if x < 0.6 else "right" if x < 0.85 else "far right"
        parts.append(f"{WORDS.get(r.get('kind', ''), 'a ' + rid.lower().replace('_', ' '))} ({where})"); doors += r.get("kind") == "door"
    if not parts:
        return "The view shows bare walls and floor only: no doors, no windows, no furniture."
    handles = (f" There {'is' if doors == 1 else 'are'} exactly {doors} door{'s' if doors != 1 else ''} in view, closed, each with one lever handle where the first picture has it; no other handles, knobs or hinges anywhere." if doors
               else " There is no door in this view: draw no door, no door frame and no door handle.")
    return "The view holds exactly these things, from left to right: " + ", ".join(parts) + "." + handles + " Nothing else: no other doors or windows, no extra furniture, no bench, no curtains over a wall."


def overlay(clay, photo, out):
    """The blockout's edges drawn over the remade plate, for the eye, and a rough 0-1 score of how well they agree."""
    a = cv2.resize(cv2.imread(str(clay)), (cfg.W, cfg.H)); b = cv2.resize(cv2.imread(str(photo)), (cfg.W, cfg.H))
    ea = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.5), 20, 60)
    eb = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 2.0), 30, 90)
    near = cv2.dilate(eb, np.ones((13, 13), np.uint8)); score = float((near[ea > 0] > 0).mean()) if (ea > 0).any() else 0.0      # share of blockout edges with a plate edge within 6 px
    vis = b.copy(); vis[ea > 0] = (62, 255, 215); cv2.imwrite(str(out), np.hstack([a, vis]), [cv2.IMWRITE_JPEG_QUALITY, 88]); return round(score, 3)


def replate(film, room, view="front", variant="master", tries=2, log=print):
    """Remake a room's photo plate from the scaled blockout. -> report with the candidate path and the overlay."""
    from . import imagegen
    from .bible import Bible
    b = Bible(film); d = _dir(film); lid = _loc_of(film, room, view); clay = d / f"{room}__{view}.png"
    if not clay.exists(): plate(film, room, view, log=log)
    old = b.location(lid, variant); style = b.spec.get("style", ""); desc = b.spec["locations"].get(lid, {}).get("desc", ""); seen = in_view(film, room, view)
    wording = [f"Turn the grey 3D room in the first picture into a photorealistic film still of {desc}. Keep every wall, door, door frame, window and piece of furniture exactly where it is in the first picture, at exactly the same size and shape, seen from the same camera. {seen} Take only the materials, colours, furniture style, light and mood from the second picture, never its doors, windows or layout. No people. {style}",
               f"Photorealistic version of the grey blockout in the first picture: the same room geometry, the same door and furniture sizes and positions, the same camera. {seen} Materials, colours, light and time of day as in the second picture ({desc}), but none of its doors, windows or layout. No people. {style}"]
    best = None
    for t in range(max(1, min(tries, len(wording)))):
        cand = d / f"{lid}__{variant}.cand{t}.png"; imagegen.edit([clay, old], wording[t].strip(), cand, log=lambda *_: None)
        sc_ = overlay(clay, cand, d / f"{lid}__{variant}.cand{t}.overlay.jpg")
        if best is None or sc_ > best[0]: best = (sc_, cand, t)
    out = d / f"{lid}__{variant}.png"; shutil.copy(best[1], out); shutil.copy(d / f"{lid}__{variant}.cand{best[2]}.overlay.jpg", d / f"{lid}__{variant}.overlay.jpg")
    for c in d.glob(f"{lid}__{variant}.cand*"): c.unlink()
    probs = [f"the plate follows only {best[0] * 100:.0f}% of the blockout's lines (0.70 is a fair match): do not adopt it; run replate again"] if best[0] < 0.7 else []
    rep = {"room": room, "view": view, "location": lid, "variant": variant, "candidate": str(out), "overlay": str(d / f"{lid}__{variant}.overlay.jpg"), "geometry_match": best[0], "ok": not probs, "problems": probs,
           "in_view": seen, "old_plate": str(old), "look_for": "count the doors and the handles against the grey picture; a door, handle, bench or window the grey picture does not have is a reject",
           "next": f"look at the overlay; if the room is right: python -m consistency.blockout {film} adopt {room} {view} --variant {variant}"}
    (d / f"{lid}__{variant}.replate.json").write_text(json.dumps(rep, indent=1))
    log("JSON:" + json.dumps(rep)); return rep


def adopt(film, room, view="front", variant="master", log=print, force=False):
    """Make an approved candidate the location master. The old plate is kept in blockouts/scaled/replaced/. The bible
    lock must then be renewed (`bible lock --by NAME`) and every still built on the old plate rebuilt."""
    from .bible import Bible
    b = Bible(film); d = _dir(film); lid = _loc_of(film, room, view); cand = d / f"{lid}__{variant}.png"
    if not cand.exists():
        raise ValueError(f"no candidate {cand.name}: run replate first")
    rp = d / f"{lid}__{variant}.replate.json"; gm = json.loads(rp.read_text()).get("geometry_match", 1.0) if rp.exists() else 1.0
    if gm < 0.6 and not force:
        raise ValueError(f"this candidate follows only {gm * 100:.0f}% of the blockout's lines: replate again (or adopt with --force if a person has decided it is right)")
    old = b.location(lid, variant); keep = d / "replaced"; keep.mkdir(exist_ok=True)
    kept = keep / f"{lid}__{variant}.png"
    if kept.exists(): kept = keep / f"{lid}__{variant}.{int(os.path.getmtime(old))}.png"      # never write over an earlier original
    shutil.copy(old, kept); shutil.copy(cand, old)
    from .bible import sha
    import time
    ad = scale.adopted(film); ad[f"{lid}/{variant}"] = {"room": room, "view": view, "sha": sha(old), "at": time.time()}; (d / "adopted.json").write_text(json.dumps(ad, indent=1))
    rep = {"location": lid, "variant": variant, "master": str(old), "old_kept": str(kept),
           "next": ["python -m consistency.bible <film> lock --by NAME   (the master changed, so the lock must be renewed)", "rebuild the scene stills that use this plate (stills --force) and re-shoot their shots"]}
    log("JSON:" + json.dumps(rep)); return rep


def status(film):
    plan = scale.load_plan(film); d = _dir(film)
    if plan is None:
        return {"ok": False, "summary": "no measured plan for this film", "problems": [f"{scale.plan_path(film)} is missing"], "next_actions": ["write bible/plan.json (docs/SCALE.md), then: blockout build"]}
    rooms = {r: {"size_m": v.get("size"), "views": list(v.get("views", {"front": {}})), "grey_plates": sorted(p.name for p in d.glob(f"{r}__*.png"))} for sv in plan["sets"].values() for r, v in sv["rooms"].items() if v.get("size")}
    return {"ok": True, "camera": plan["camera"], "people_m": {c: (v["height_m"] if isinstance(v, dict) else v) for c, v in plan.get("people", {}).items()}, "rooms": rooms,
            "built": [p.name for p in d.glob("*.blend")], "adopted_plates": sorted(scale.adopted(film)), "layout_clips": sorted(p.name for p in d.glob("*.mp4")), "plate_candidates": sorted(p.name for p in d.glob("*__*.png") if not any(p.name.startswith(r + "__") for r in rooms)),
            "summary": f"film camera {plan['camera']['lens_mm']:.0f} mm at {plan['camera']['height_m']} m; {len(rooms)} rooms in the plan"}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    pos = [x for i, x in enumerate(a[2:], 2) if not x.startswith("--") and a[i - 1] not in ("--variant", "--tries", "--frames", "--open")]
    try:
        if a[1] == "build": r = build(a[0]); sys.exit(0 if r["ok"] else 1)
        elif a[1] == "plate": plate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", "--dry" in a, doors={k: float(v) for k, v in (x.split("=") for x in opt("--open", "").split(",") if "=" in x)})
        elif a[1] == "shot": shot(a[0], pos[0], pos[1], "--dry" in a)
        elif a[1] == "layout": layout(a[0], pos[0], pos[1], opt("--frames", 121), "--dry" in a)
        elif a[1] == "replate": replate(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), int(opt("--tries", 2)))
        elif a[1] == "adopt": adopt(a[0], pos[0], pos[1] if len(pos) > 1 else "front", opt("--variant", "master"), force="--force" in a)
        elif a[1] == "status": print("JSON:" + json.dumps(status(a[0])))
        else: print(__doc__); sys.exit(2)
    except ValueError as e:
        print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
