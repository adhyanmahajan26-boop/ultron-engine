"""Consistency watchers: machine-readable reports so an AI can see what is and is not consistent without being told.

Every watcher returns plain JSON with the same shape: {"what", "ok", "summary", "problems": [...], "next_actions": [...],
"look_at": [image paths worth opening], ...details}. Numbers are ArcFace similarities against the MASTER gallery
(1.0 = identical, cast look-alike ceiling about 0.34), not opinions.

usage: python -m consistency.watch bible  <film>
       python -m consistency.watch scene  <film> <SCENE>
       python -m consistency.watch shot   <film> <SCENE> <SHOT>
       python -m consistency.watch joins  <film> <SCENE>
       python -m consistency.watch frame  <film> <image-or-clip> [CHAR ...]     who is in this picture, by the bible
       python -m consistency.watch films  <videos-folder>
       python -m consistency.watch sets   <film>                                the house: rooms, IDs, map, items per room
       python -m consistency.watch room   <film> <image-or-clip> <SET/ROOM> [view] [variant]   is this that room, is everything in place
       python -m consistency.watch final  <film> <SCENE> <tag>                  every join of a finished edit, measured on the file
       python -m consistency.watch scale  <film>                                true sizes: plan, film camera, blockout, which shots depart from the camera
"""
import json, pathlib, sys
import numpy as np
from .bible import Bible, BibleError


def _j(o):
    print("JSON:" + json.dumps(o, ensure_ascii=False, default=str))
    return o


def bible(film):
    b = Bible(film); probs, acts = [], []
    try:
        lock = b.verify(); locked = True
    except BibleError as e:
        lock = None; locked = False; probs.append(str(e)); acts.append("python -m consistency.bible <film> build, look at bible/sheets/*.jpg, then lock")
    chars = {}
    for cid, c in b.chars.items():
        st = b.state["chars"].get(cid, {})
        failed = [f"{g}:{k}" for g in ("views", "costumes") for k, v in st.get(g, {}).items() if v.get("failed")]
        chars[cid] = {"name": c.get("name"), "look": c.get("look"), "views": {k: v.get("score") for k, v in st.get("views", {}).items()},
                      "costumes": {k: {"score": v.get("score"), "cutout": bool(v.get("key")) and not v["key"].get("failed"), "desc": c["costumes"][k]["desc"]} for k, v in st.get("costumes", {}).items() if k in c.get("costumes", {})},
                      "failed_masters": failed, "sheet": str(b.D / "sheets" / f"{cid}.jpg")}
        if [f for f in failed if f.startswith("costumes")]:
            probs.append(f"{cid}: costume master failed identity: {failed}")
    return {"what": "bible", "ok": locked and not probs, "film": str(b.P), "locked": locked, "approved_by": (lock or {}).get("approved_by"),
            "summary": f"{len(chars)} characters, {len(b.spec.get('locations', {}))} locations, " + ("locked" if locked else "NOT locked") + (", approved by " + str(lock.get("approved_by")) if lock and lock.get("approved_by") else ", not yet approved by a person"),
            "characters": chars, "locations": {k: sorted(v) for k, v in b.state.get("locs", {}).items()}, "look_alikes": b.state.get("impostor_max", {}),
            "thresholds": {k: b.T[k] for k in ("still_id", "id_close", "id_medium", "id_action", "id_floor", "id_margin", "takes")},
            "problems": probs, "next_actions": acts, "look_at": [str(b.D / "sheets" / f"{c}.jpg") for c in b.chars]}


def shot(film, scene_id, shot_id, scene=None):
    from .scene import Scene
    sc = scene or Scene(film, scene_id); sh = sc.shot(shot_id); take, rec = sc.accepted(shot_id); probs, acts = [], []
    stills = {}
    for key in ("still", "end_still"):
        if sh.get(key):
            ok, why = sc.still_ok(sh[key]); m = sc.still_meta(sh[key]) or {}
            stills[key] = {"name": sh[key], "ok": ok, "why": why, "identity": m.get("ids"), "flags": m.get("flags"), "file": str(sc.still_path(sh[key]))}
            if not ok:
                probs.append(f"{key} {sh[key]}: {why or 'not built'}; " + "; ".join(m.get("fails", [])))
                acts.append(f"python -m consistency.stills <film> {sc.id} {sh[key]}  (if it keeps failing, change the recipe: compose for a close-up of one face, stage for whole people in a room, or lower the ask)")
    status = (rec or {}).get("status", "not rendered"); qc = (rec or {}).get("qc", {})
    if status == "blocked":
        probs.append(f"blocked: {rec.get('why')}"); fails = sorted({f for t in rec.get("takes", []) for f in (t.get("fails") or [])})
        acts.append("no take passed. Read the fails, then change the DIRECTION (prompt, expression, move), not the bar: " + " | ".join(fails[:4]))
    elif status == "rejected":
        probs.append(rec.get("why", "rejected in review")); acts.append(f"python -m consistency.takes <film> {sc.id} {shot_id}")
    elif status in ("not rendered", "stale"):
        acts.append(f"python -m consistency.takes <film> {sc.id} {shot_id}")
    if qc.get("flags"):
        probs.append("flags to clear in review: " + "; ".join(qc["flags"]))
    return {"what": "shot", "ok": status == "accepted" and not qc.get("flags"), "shot": shot_id, "kind": sh.get("kind", "beat"), "status": status,
            "summary": f"{shot_id} {status}" + (f", identity {', '.join(c + ' ' + str(v.get('p20')) + '/' + str(v.get('need')) for c, v in qc.get('ids', {}).items() if 'p20' in v)}" if qc else ""),
            "take": str(take) if take else None, "cast": {c: dict(v, costume=sc.cast.get(c)) for c, v in sc.shot_chars(sh).items()}, "stills": stills,
            "identity": qc.get("ids"), "motion": qc.get("motion"), "hands": {k: v for k, v in (qc.get("hands") or {}).items() if k != "unexplained_skin"},
            "words": {"expected": sh.get("line"), "heard": qc.get("heard"), "match": qc.get("words")} if sh.get("line") else None,
            "takes_tried": [{"clip": t.get("clip"), "ok": t.get("ok"), "fails": t.get("fails"), "flags": t.get("flags")} for t in (rec or {}).get("takes", [])],
            "must_see": sh.get("must_see", []), "problems": probs, "next_actions": acts,
            "look_at": [str(sc.D / "sheets" / f"{shot_id}_take.jpg")] if take else [v["file"] for v in stills.values()]}


def joins(film, scene_id, scene=None):
    from .scene import Scene
    from . import cuts
    sc = scene or Scene(film, scene_id); cp = sc.D / "qc" / "cuts.json"; meas = json.loads(cp.read_text()) if cp.exists() else None
    js = cuts.judge(sc, meas); bad = [j for j in js if j["verdict"] == "bad"]; chk = [j for j in js if j["verdict"] == "check"]
    acts = []
    for j in bad:
        for f in j.get("fix", []):
            if isinstance(f, dict) and f.get("op") == "bridge": acts.append(f"add_bridge(after={j['a']}, before={j['b']}, prompt=<the action between them>)")
            elif isinstance(f, dict) and f.get("op") == "chain": acts.append(f"chain_shot(shot={j['b']}, after={j['a']})")
            else: acts.append(f"{j['a']}>{j['b']}: {f if isinstance(f, str) else f.get('note')}")
    for j in chk:
        acts.append(f"{j['a']}>{j['b']}: declare state_out/state_in, shot_size and angle on both shots, or open the scene sheet and look at the join strip")
    return {"what": "joins", "ok": not bad and not chk, "edits": cuts.all_orders(sc),
            "summary": f"{len(js)} joins: {sum(1 for j in js if j['verdict'] == 'ok')} ok, {len(bad)} bad, {len(chk)} to check",
            "policy": cuts.POLICY, "joins": js, "measured": meas, "problems": [f"{j['a']}>{j['b']}: {j['type']}: {j['why']}" for j in bad], "next_actions": acts,
            "look_at": [str(sc.D / "sheets" / f"{sc.id}_scene.jpg")]}


def scene(film, scene_id):
    from .scene import Scene
    from .review import gate
    sc = Scene(film, scene_id); shots = [shot(film, scene_id, s["id"], sc) for s in sc.shots]; jn = joins(film, scene_id, sc)
    ok, gp = gate(sc); probs = [f"{s['shot']}: {p}" for s in shots for p in s["problems"]] + jn["problems"]
    acts = []
    for s in shots: acts += s["next_actions"]
    acts += jn["next_actions"]
    if not acts and not ok: acts.append(f"python -m consistency.review <film> {sc.id} sheet, look at it, then record verdicts (all seven checks per shot)")
    if ok: acts.append(f"python -m consistency.assemble <film> {sc.id}")
    return {"what": "scene", "ok": ok, "scene": sc.id, "title": sc.spec.get("title"), "cast": sc.cast, "location": sc.spec.get("location"),
            "summary": f"{sum(1 for s in shots if s['status'] == 'accepted')}/{len(shots)} shots accepted; {jn['summary']}; gate {'OPEN' if ok else 'closed'}",
            "gate": {"open": ok, "problems": gp}, "shots": [{k: s[k] for k in ("shot", "kind", "status", "summary", "identity", "problems")} for s in shots], "joins": jn["joins"], "edits": jn["edits"],
            "problems": probs, "next_actions": list(dict.fromkeys(acts)), "look_at": [str(sc.D / "sheets" / f"{sc.id}_scene.jpg")],
            "final": sorted(str(p) for p in (sc.D / "final").glob("*.mp4"))}


def frame(film, path, expect=()):
    """Ad-hoc check of any image or clip: which bible characters are in it and how well they match."""
    from . import faces, hands
    from .shotqc import read_frames
    b = Bible(film); g = b.gallery(); p = pathlib.Path(path)
    frs = read_frames(p)[::12] if p.suffix.lower() in (".mp4", ".mov") else [faces.read(p)]
    seen = {}
    for fr in frs:
        for f in faces.detect(fr):
            cid, sim, allsc = g.best(f["emb"])
            if sim >= 0.3: seen.setdefault(cid, []).append(sim)
            else: seen.setdefault("unknown", []).append(sim)
    chars = {c: {"frames": len(v), "identity_min": round(float(np.min(v)), 3), "identity_mean": round(float(np.mean(v)), 3)} for c, v in seen.items()}
    probs = [f"{c} expected but not recognised" for c in expect if c not in chars] + [f"{c}: identity {v['identity_min']} is under the still bar {b.T['still_id']}" for c, v in chars.items() if c != "unknown" and v["identity_min"] < b.T["still_id"]]
    if "unknown" in chars: probs.append(f"{chars['unknown']['frames']} face(s) match no bible character (best similarity {chars['unknown']['identity_mean']})")
    return {"what": "frame", "ok": not probs, "file": str(p), "frames_checked": len(frs), "characters": chars, "summary": ", ".join(f"{c} {v['identity_mean']}" for c, v in chars.items()) or "no faces found",
            "problems": probs, "next_actions": ["rebuild with recipe compose from the character's master" ] if probs else [], "look_at": [str(p)]}


def films(root):
    out = []
    for d in sorted(pathlib.Path(root).expanduser().iterdir()):
        if (d / "bible" / "bible.json").exists():
            out.append({"film": str(d), "name": d.name, "scenes": sorted(p.stem for p in (d / "scenes").glob("*.json")) if (d / "scenes").exists() else [], "bible_locked": (d / "bible" / "bible.lock.json").exists()})
        elif (d / "shots.json").exists():
            out.append({"film": str(d), "name": d.name, "old_format": True, "note": "no bible yet: write bible/bible.json, then scenes"})
    return {"what": "films", "ok": True, "films": out, "summary": f"{len(out)} film folders", "problems": [], "next_actions": []}


def sets(film):
    """The house as the bible has it: rooms with IDs, the map (exits), locked views and what stands where."""
    from .sets import Sets
    S = Sets(film); st = S.status(); probs = []; nxt = []
    if not st["sets"]:
        return {"what": "sets", "ok": False, "summary": "this film has no sets yet", "problems": ["no bible/sets.json: places are single pictures, nothing says which room is which or what is in it"],
                "next_actions": ["write bible/sets.json (see docs/SETS.md): one set per building, rooms with exits, views, items with boxes"], "sets": {}}
    for sid, sv in st["sets"].items():
        for r, rv in sv["rooms"].items():
            if rv["planned"]: nxt.append(f"{rv['id']} is planned only: give it a location master before a scene is shot there")
            elif not (rv["fixtures"] or rv["props"]): probs.append(f"{rv['id']} has no items listed: nothing can be checked there")
    if st.get("lock") is None or (st.get("lock") or {}).get("problem"): probs.append(f"sets are not locked: {(st.get('lock') or {}).get('problem', 'run sets lock')}")
    elif not st["lock"].get("approved_by"): nxt.append("sets are locked provisionally; a person has not approved the set sheet yet")
    return {"what": "sets", "ok": not probs, "summary": "; ".join(f"{sid}: {sum(1 for r in sv['rooms'].values() if not r['planned'])} room(s) locked, {sum(1 for r in sv['rooms'].values() if r['planned'])} planned" for sid, sv in st["sets"].items()),
            "problems": probs, "next_actions": nxt, "look_at": [str(p) for p in (Bible(film).D / "sheets").glob("SET_*.jpg")], **st}


def scale(film):
    """True proportions: the measured plan, the film's one camera, what the blockout has made, and every shot that
    departs from the film camera or still runs without a scaled layout or a plate from the blockout."""
    from . import blockout, scale as sc_
    from .scene import Scene
    st = blockout.status(film)
    if not st["ok"]:
        return {"what": "scale", **st}
    plan = sc_.load_plan(film); probs = []; nxt = []; shots = {}; ad = sc_.adopted(film)
    if not st["built"]: nxt.append(f"python -m consistency.blockout {film} build   (the set at true size; seconds)")
    for r, rv in st["rooms"].items():
        missing = [v for v in rv["views"] if f"{r}__{v}.png" not in rv["grey_plates"]]
        if missing: nxt.append(f"{r}: no grey plate yet for view(s) {', '.join(missing)}: python -m consistency.blockout {film} plate {r} <view>")
        for vw, t in rv.get("tilted_views", {}).items(): probs.append(f"{r}/{vw} tilts {abs(t)} degrees: walls lean and the plate model will straighten them, moving the furniture. Keep room views under 5 degrees (raise the look height in the plan)")
    for sp in sorted((pathlib.Path(film) / "scenes").glob("*.json")):
        try: scn = Scene(film, sp.stem)
        except Exception: continue
        for sh in scn.shots:
            cam = sc_.camera_for(plan, sh); sd_ = sc_.sidecar(scn, sh, make=False); how = ("scaled layout (made from an OLDER blocking: render it again)" if sd_.get("_stale") else "staged still on a calibrated photo plate" if sd_.get("source") == "stage" else "blocking only, no layout clip" if sd_.get("_no_control") else "scaled layout") if sd_ else ("plate from the blockout" if sc_.plate_view(scn, sh) else None)
            if cam["overridden"]:
                shots[f"{scn.id}/{sh['id']}"] = {"camera": {k: cam[k] for k in ("lens_mm", "height_m")}, "why": cam["why"]}
                if not cam["why"]: probs.append(f"{scn.id}/{sh['id']} sets its own camera without a \"why\": the film camera is {plan['camera']['lens_mm']:.0f} mm at {plan['camera']['height_m']} m")
            if how is None: shots.setdefault(f"{scn.id}/{sh['id']}", {})["unscaled"] = True
            else: shots.setdefault(f"{scn.id}/{sh['id']}", {})["scaled_by"] = how
    un = [k for k, v in shots.items() if v.get("unscaled")]
    if un: nxt.append(f"{len(un)} shot(s) are not tied to the scaled set yet (only the people-against-each-other check can run on them): make their start still with recipe \"stage\" on a calibrated photo plate (docs/STAGE.md: the way for people who stay where they are), or give them a \"blocking\" and a \"control\" (a layout clip, for shots where the camera or the people travel)")
    return {"what": "scale", "ok": not probs, "summary": st["summary"] + f"; {len(ad)} plate(s) adopted from the blockout; {len(shots) - len(un)}/{len(shots)} shots tied to the scaled set",
            "camera": st["camera"], "people_m": st["people_m"], "rooms": st["rooms"], "adopted_plates": sorted(ad), "layout_clips": st["layout_clips"], "plate_candidates": st["plate_candidates"],
            "shots_own_camera": {k: v for k, v in shots.items() if "camera" in v}, "shots_unscaled": un, "problems": probs, "next_actions": nxt,
            "look_at": [str(p) for p in sorted((pathlib.Path(film) / "blockouts" / "scaled").glob("*.overlay.jpg"))]}


def room(film, path, rid, view="front", variant=None):
    """Is this picture (or clip) the room it should be, and is everything where the room master has it?"""
    import cv2
    from . import faces
    from .sets import Sets, people_boxes
    from .shotqc import read_frames
    S = Sets(film); p = pathlib.Path(path); variant = variant or (S.variants(rid, view) or ["master"])[-1]
    frs = read_frames(p) if p.suffix.lower() in (".mp4", ".mov") else [cv2.imread(str(p))]
    pick = sorted({int(x) for x in np.linspace(1, len(frs) - 2, 6)}) if len(frs) > 8 else [0]
    rows = []; worst = {}; probs = []; flags = []
    for i in pick:
        f = frs[i]; c = S.check_frame(f, rid, view, variant, people_boxes([x["box"] for x in faces.detect(f) if x["det"] >= 0.5], f.shape))
        rows.append({"frame": i, "room_ok": c["room_ok"], "matching_points": c["inventory"]["inliers"], "items": {k: v["status"] for k, v in c["inventory"]["items"].items()}})
        probs += [f"frame {i}: {x}" for x in c["problems"]]; flags += [f"frame {i}: {x}" for x in c["flags"]]
        for k, v in c["inventory"]["items"].items():
            order = ["present", "out_of_frame", "hidden", "unknown", "unclear", "changed"]; worst[k] = max(worst.get(k, "present"), v["status"], key=order.index)
    seen = sum(1 for r in rows if r["room_ok"])
    return {"what": "room", "ok": not probs and seen > 0, "file": str(p), "room": rid, "view": view, "variant": variant, "summary": f"{rid}: recognised in {seen}/{len(rows)} checked frame(s); " + (", ".join(f"{k} {v}" for k, v in worst.items() if v in ("changed", "unclear")) or "nothing out of place"),
            "items": worst, "frames": rows, "problems": probs, "notes": flags[:12],
            "next_actions": (["rebuild the still on the room's locked plate (recipe edit with the plate first, or compose)"] if seen == 0 else []) + (["re-shoot with the missing item named in the prompt as staying where it is"] if probs else []),
            "look_at": [str(p)] + [str(x) for x in (Bible(film).D / "sheets").glob("SET_*.jpg")]}


def final(film, scene_id, tag):
    """Every join of a finished edit, measured on the file itself (repeated frames, jumps, detail, brightness, sound)."""
    from .scene import Scene
    from . import cuts
    sc = Scene(film, scene_id); w = sc.D / "final" / f"work_{tag}"; v = sc.D / "final" / f"{sc.id}_{tag}_1080p.mp4"
    if not v.exists() or not (w / "edl.json").exists():
        return {"what": "final", "ok": False, "summary": f"no finished edit with tag '{tag}'", "problems": [f"{v.name} not found"], "next_actions": ["assemble(film, scene, tag=...)"]}
    edl = json.loads((w / "edl.json").read_text()); r = cuts.audit_final(v, edl, log=lambda *_: None); (w / "joins.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    from . import sound      # the finished sound as well: clipping, dead air, overall level
    snd = sound.audit(v, allow_silence=[(e["t"], e["t"] + e["d"]) for e in edl if e["k"] != "clip"]); r["problems"] = list(r["problems"]) + [f"sound: {x}" for x in snd["problems"]]; r["ok"] = r["ok"] and snd["ok"]
    return {"what": "final", "ok": r["ok"], "file": str(v), "summary": f"{len(r['joins'])} joins, {len(r['problems'])} problem(s), {len(r['repeats'])} repeated frame(s); sound {snd['lufs']} LUFS, true peak {snd['true_peak_db']} dBTP", "problems": r["problems"],
            "sound": {k: snd[k] for k in ("lufs", "true_peak_db", "clipped", "silences")},
            "joins": [{k: j.get(k) for k in ("a", "b", "kind", "time", "ratio", "sharp", "luma", "sound_db", "problems", "notes")} for j in r["joins"]],
            "next_actions": ["a jump or a detail step on a continuous join: re-run takes for the second shot (its start frame is re-tuned automatically), then assemble again"] if r["problems"] else [], "look_at": [str(v)]}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    try:
        r = {"bible": lambda: bible(a[1]), "scene": lambda: scene(a[1], a[2]), "shot": lambda: shot(a[1], a[2], a[3]), "joins": lambda: joins(a[1], a[2]),
             "frame": lambda: frame(a[1], a[2], a[3:]), "films": lambda: films(a[1]), "sets": lambda: sets(a[1]), "room": lambda: room(a[1], a[2], *a[3:6]),
             "final": lambda: final(a[1], a[2], a[3]), "scale": lambda: scale(a[1])}[a[0]]()
    except Exception as e:
        r = {"what": a[0], "ok": False, "summary": f"{type(e).__name__}: {e}", "problems": [str(e)], "next_actions": []}
    _j(r)
