"""Scene stills: every first frame is an EDIT of locked masters, checked against the masters before any video is made.

usage: python -m consistency.stills <project> <SCENE> [NAME ...] [--force]
A still that cannot pass after all candidates is NOT written; it is recorded as failed and the shots that need it are
blocked and flagged for a person. Nothing downstream may use a failed still.
"""
import json, pathlib, sys, time
import numpy as np, cv2
from . import cfg, faces, hands, imagegen, continuity, compose, handoff
from .bible import BibleError, sha
from .scene import Scene, drawn_by_edit

SIZES = ["1024x576", "1280x720", "1088x608", "1216x688", "960x544"]
TWEAKS = ["", " Same person, same face.", " Natural unretouched skin, sharp focus."]


def resolve(scene, ref):
    """-> (path, provenance dict). Refs may only point at bible masters, checked stills, or accepted takes."""
    kind, _, rest = ref.partition(":")
    extra = {}
    if kind == "still":
        ok, why = scene.still_ok(rest)
        if not ok:
            raise BibleError(f"ref still:{rest} unusable: {why}")
        p = scene.still_path(rest)
    elif kind == "frame":
        shot_id, _, which = rest.partition(":")
        take, rec = scene.accepted(shot_id)
        if take is None:
            raise BibleError(f"ref frame:{rest} unusable: shot {shot_id} has no accepted take")
        p = scene.D / "stills" / f"_frame_{shot_id}_{which or 'last'}.png"
        cap = cv2.VideoCapture(str(take)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        use = scene.shot(shot_id).get("use")
        last = min(n - 2, int(use[1] * cfg.FPS) - 1) if use and use[1] else n - 2
        idx = max(0, last) if (which or "last") == "last" else int(which)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); okf, fr = cap.read(); cap.release()
        if not okf:
            raise BibleError(f"could not read frame {idx} of {take}")
        cv2.imwrite(str(p), cv2.resize(fr, (cfg.W, cfg.H), interpolation=cv2.INTER_LANCZOS4))
        extra = {"shot": shot_id, "take": rec["take"], "take_sha": rec["sha"]}
    else:
        p = scene.bible.resolve(ref)
    return p, dict({"ref": ref, "file": str(p), "sha": sha(p)}, **extra)


def check_still(scene, img_path, spec, log=None):
    """Identity vs the master gallery, face count, hands, location. -> result dict (ok, score, fails, flags, ...)."""
    T = scene.T; g = scene.bible.gallery()
    im = faces.read(img_path); fs = [f for f in faces.detect(im) if f["det"] >= 0.55]
    fails, flags, ids = [], [], {}
    chars = scene.faces_of(spec.get("chars", {})); spec = dict(spec, chars=chars)      # no readable face in the bible: face false, why "no face" (18 Nov 2026)
    facing = [c for c, v in chars.items() if v.get("face", True)]
    got, extras = faces.assign(fs, g, facing)
    need = spec.get("id_min", T["still_id"])
    for c in facing:
        f = got[c]
        if f is None:
            fails.append(f"{c}: face not found"); ids[c] = None; continue
        others = max([v for k, v in f["others"].items() if k != c and v is not None] or [0])
        ids[c] = {"sim": round(f["sim"], 3), "w": round(f["w"]), "next_best": round(others, 3)}
        if f["w"] < T["id_px"]:
            flags.append(f"{c}: face only {f['w']:.0f}px wide, identity is checked by eye on the scene sheet")
        elif round(f["sim"], 2) < round(need, 2):      # compared as printed
            fails.append(f"{c}: identity {f['sim']:.2f} < {need:.2f} against the master")
        elif f["sim"] - others < T["id_margin"]:
            fails.append(f"{c}: looks as much like another cast member ({others:.2f}) as like the master ({f['sim']:.2f})")
    for c, v in chars.items():
        if not v.get("face", True):
            flags.append(f"{c}: {v.get('why', 'seen from behind')}, identity is checked by eye on the scene sheet")
    # A person whose face is hidden in this costume (18 Nov 2026, round 3: HALL_GHOST passed with her face uncovered): a
    # face found on that person's figure (detection 0.6, at least 12 px wide) fails the still, and such a person no longer
    # allows "one extra face" as a back view does. Where the figure is comes from the still's layout record (a staged
    # still); without one, a face anywhere counts against the extra faces.
    hidden_p = [c for c, v in chars.items() if v.get("why") == "no face" and c in scene.bible.chars and scene.bible.kind(c) != "animal"]
    if hidden_p:
        figs = {}
        try:
            sn_ = json.loads(pathlib.Path(spec["_sidecar"]).read_text())["frames"]["0"]["people"] if spec.get("_sidecar") and pathlib.Path(spec["_sidecar"]).exists() else {}
            figs = {c: sn_[c]["drawn"]["figure"] for c in hidden_p if (sn_.get(c) or {}).get("drawn", {}).get("figure")}
        except Exception: figs = {}
        for c in hidden_p:
            bx = figs.get(c)
            if not bx: continue
            on = [f for f in extras if f["det"] >= 0.6 and f["box"][2] - f["box"][0] >= 12 and bx[0] <= (f["box"][0] + f["box"][2]) / 2 <= bx[2] and bx[1] <= (f["box"][1] + f["box"][3]) / 2 <= bx[3]]
            if on: fails.append(f"{c}: {scene.bible.chars[c]['pos']} face is showing: it is hidden in this costume"); extras = [f for f in extras if all(f is not o for o in on)]
    big_extras = [f for f in extras if f["w"] >= T["small_px"]]
    allowed = sum(1 for c, v in chars.items() if not v.get("face", True) and c not in hidden_p)   # a back-view character may show a sliver of face (a hidden face may not)
    allowed += scene.bible.prop_faces(spec["props"] if spec.get("props") is not None else scene.spec.get("props"))      # a doll's face is not an extra person (18 Nov 2026)
    if len(big_extras) > allowed and not spec.get("crowd"):
        fails.append(f"{len(big_extras)} extra face(s) in frame that are not in the shot's cast")
    hs = spec.get("hands", {})
    hmax = hs.get("max", 2 * max(1, scene.hands_of(chars)) + 2 * scene.bible.prop_faces(spec["props"] if spec.get("props") is not None else scene.spec.get("props")))      # a doll has two hands of its own
    hres = hands.detect([img_path]).get(str(img_path)) or []
    hf, hfl, hstat = hands.judge([hres], hmax, hs.get("expected", False), hs.get("count"))
    fails += hf; flags += hfl
    loc = None
    if spec.get("wide") and spec.get("location"):
        lid, _, var = spec["location"].partition("/")
        ref_sig = scene.bible.state["locs"].get(lid, {}).get(var or "master", {}).get("sig")
        loc = continuity.background_dist(continuity.background_sig(im, [f["box"] for f in fs]), ref_sig)
        if loc is not None and loc > T["location_dist"]:
            flags.append(f"location differs from the {spec['location']} master (distance {loc:.2f})")
    if spec.get("_report") and not spec.get("allow_grey"):      # a blocking still: nothing grey may be left (a mannequin nobody painted, a grey door)
        try:
            from . import presence
            fails += [f"{x}: the still would start a take with it in the picture" for x in presence.grey_left(im, spec["_report"])]
        except Exception as e:
            flags.append(f"grey check could not run ({type(e).__name__}: {e})")
    scale_rep = None      # proportions between the people in the picture (only when the film has a measured plan)
    try:
        from . import scale
        scale_rep = scale.check_still(scene, spec, im)
        if scale_rep: fails += scale_rep["problems"]; flags += scale_rep["flags"]
    except Exception as e:
        flags.append(f"scale check could not run ({type(e).__name__}: {e})")
    sims = [v["sim"] for v in ids.values() if v]
    score = (min(sims) if sims else 0.6) - 0.05 * len(flags) - 0.5 * len(fails) - (0.5 * loc if loc is not None else 0)
    torso = {c: continuity.torso_sig(im, got[c]["box"]) for c in facing if got.get(c)}
    return {"ok": not fails, "score": round(float(score), 3), "fails": fails, "flags": flags, "ids": ids,
            "hands": hstat, "location_dist": loc, "torso": torso, "faces": len(fs), "scale": ({k: scale_rep[k] for k in ("pairs", "layout", "room", "bodies") if scale_rep.get(k)} if scale_rep else None)}


def _candidates(scene, name, refs, prompt, spec, tries, log, tag, post=None):
    """One edit step. The edit model has no seed, so candidates vary size and wording. -> (result, path, prompt, size, rows)
    post(path): done to every candidate before it is checked (a blocking still lays its pasted people on here)."""
    out = scene.still_path(name); best = None; rows = []; n = 0
    need = spec.get("id_min", scene.T["still_id"])
    def good(r):
        return r["ok"] and not [f for f in r["flags"] if "seen from behind" not in f and ": no face," not in f] and r["score"] >= need + 0.06      # a face nobody can read is no reason to try another candidate (18 Nov 2026)
    for size in SIZES:
        for tw in TWEAKS:
            if n >= tries or (best and good(best[0])):
                break
            cand = out.with_name(f"{name}.{tag}.cand{n}.png")
            try:
                imagegen.edit(refs, prompt + tw, cand, size=size, log=lambda *_: None, model=scene.bible.edit_model)
                if post: post(cand)
            except Exception as e:
                log(f"[still] {name}: edit failed: {e}"); n += 1; continue
            res = check_still(scene, cand, spec)
            rows.append({"step": tag, "n": n, "size": size, "tweak": tw, **{k: res[k] for k in ("ok", "score", "fails", "flags", "ids")}})
            log(f"[still] {name} {tag} cand{n} {size}: {'PASS' if res['ok'] else 'FAIL'} score {res['score']:.2f} ids {res['ids']} {res['fails'] or ''} {res['flags'] or ''}")
            if best is None or (res["ok"], -len(res["flags"]), res["score"]) > (best[0]["ok"], -len(best[0]["flags"]), best[0]["score"]):
                if best and best[1].exists():
                    best[1].unlink()
                best = (res, cand, prompt + tw, size)
            else:
                cand.unlink()
            n += 1
    return best, rows


def build_still(scene, name, force=False, log=print):
    """Recipes:
      edit     (default) refs -> one edit. Put the location plate FIRST for wide or back-view shots (the room stays
               pixel-true); identity cannot be measured there anyway.
      compose  the character's locked cut-out is placed on the locked location plate, then a small relight edit and
               optional "then" steps (one small change each). Use this whenever a face must be recognisable.
      as-is    use_ref_as_is: a frame of an accepted take becomes the next start frame.
      dim      the first ref made darker or brighter by plain image maths ("gain": 0.12): the start of a light reveal.
      stage    people drawn IN PLACE on a calibrated photo plate, each at the size the plate's camera demands where they
               stand, measured and corrected, face locked ("plate", "people": [{"char", "at", "posture", ...}]). The
               way to put whole people into a room. See consistency/stage.py and docs/STAGE.md.
      blocking the still IS a frame of a shot's blocking ("shot": "D01", "frame": "0" | "last" | N): the room's adopted
               plate for that camera with every person laid on at the dummy's place and height (pasted from the
               full-length master when one exists, otherwise a grey dummy), then one edit that makes them real. No
               hand placing; the scale block is checked against the dummies. See docs/SCALE.md.
    Every step is checked against the master gallery; a failing step ends the chain and the still is not written."""
    spec = scene.spec["stills"][name]; out = scene.still_path(name); meta_p = out.with_suffix(".json")
    if not force and scene.still_ok(name)[0]:
        log(f"[still] {name}: already checked, skipping"); return scene.still_meta(name)
    recipe = spec.get("recipe", "as-is" if spec.get("use_ref_as_is") else "edit")
    style = scene.bible.spec.get("style", ""); keep = " ".join(scene.bible.chars[c]["keep"] for c in spec.get("chars", {}))
    tries = spec.get("candidates", scene.T["still_candidates"]); prov, rows, best = [], [], None; extra_meta = {}
    mid = dict(spec, hands=dict(spec.get("hands", {}), expected=False)) if spec.get("then") else spec
    blk = None
    if recipe == "blocking":
        from . import blockout
        blk = blockout.still(scene.P, scene.id, spec["shot"], spec.get("frame", "0"), spec.get("variant"), log=lambda *a_: None)
        spec = dict(spec, chars=spec.get("chars") or blk["chars"], hands=spec.get("hands") or {"max": 99, "expected": False}, _sidecar=blk["sidecar"], _report=blk,
                    prompt=(blk["prompt"] + " " + spec.get("prompt", "")).strip()); mid = spec
        keep = " ".join(scene.bible.chars[c]["keep"] for c, v in spec["chars"].items() if v.get("face", True))
        prov.append({"ref": f"blocking:{spec['shot']}:{blk['frame']}", "file": blk["base"], "sha": sha(blk["base"]), "plate": blk["plate"], "view": f"{blk['room']}/{blk['view']}"})
        extra_meta["blocking"] = {k: blk[k] for k in ("frame", "room", "view", "plate", "people", "doors", "sidecar", "name", "edit_base")}; extra_meta["chars_auto"] = blk["chars"]
        log(f"[still] {name}: from the blocking of {spec['shot']} frame {blk['frame']} on {blk['room']}/{blk['view']}: " + ", ".join(f"{q['char']} {q['mode']}" for q in blk["people"]) + (f"; doors {[q['id'] for q in blk['doors']]}" if blk["doors"] else ""))
    stg = None
    if recipe == "stage":
        from . import stage
        tmp = out.with_name(f"{name}.stage.cand0.png"); stg = stage.build(scene, name, spec, tmp, log=log)
        spec = dict(spec, chars=spec.get("chars") or stg["chars"], hands=spec.get("hands") or {"max": 99, "expected": False}, _sidecar=stg.get("sidecar"),
                    props=spec["props"] if spec.get("props") is not None else sorted(set(scene.spec.get("props") or []) | {p["holds"] for p in spec.get("people", []) if p.get("holds")}))
        prov.append(stg["plate_ref"]); extra_meta["stage"] = {k: stg[k] for k in ("calib", "people", "guide", "sidecar") if k in stg}; extra_meta["chars_auto"] = stg["chars"]
        res = check_still(scene, tmp, spec) if tmp.exists() else {"ok": False, "score": -9, "fails": [], "flags": [], "ids": {}}
        res["fails"] = list(stg["problems"]) + res["fails"]; res["flags"] = list(stg.get("flags", [])) + res["flags"]; res["ok"] = not res["fails"]
        best = (res, tmp, None, "stage"); rows.append({"step": "stage", "n": 0, **{k: res[k] for k in ("ok", "score", "fails", "flags", "ids")}})
        log(f"[still] {name} staged on {spec['plate']}: " + ", ".join(f"{q['char']} x{q.get('size_x', '?')}" for q in stg["people"]) + f": {'PASS' if res['ok'] else 'FAIL'} {res['fails'] or ''}")
    post = None
    if blk is not None and blk.get("pastes"):      # pasted people go on after the edit, so no edit can re-scale them
        def post(pth, _p=blk["pastes"]):
            from . import blockout as _b
            cv2.imwrite(str(pth), _b.lay_people(cv2.resize(cv2.imread(str(pth)), (cfg.W, cfg.H), interpolation=cv2.INTER_AREA), _p))
    if stg is not None:
        pass
    elif blk is not None and (not blk["edit"] or spec.get("paste_only")):
        # Nothing grey in the picture (nobody to draw, no door moved): the still is the plate with its pasted people, no
        # edit at all. "paste_only" (Opus thread, 17 Nov) forces that even when something grey is left: it is then flagged.
        tmp = out.with_name(f"{name}.asis.cand0.png"); import shutil as _sh; _sh.copy(blk["base"], tmp)
        res = check_still(scene, tmp, spec)      # with paste_only and something grey left, the grey check inside fails it: say so, or "allow_grey": true
        best = (res, tmp, None, "plate"); rows.append({"step": "plate", "n": 0, **{k: res[k] for k in ("ok", "score", "fails", "flags", "ids")}})
        log(f"[still] {name} plate and pasted people as they are: {'PASS' if res['ok'] else 'FAIL'} {res['fails'] or ''}")
    elif recipe in ("as-is", "dim"):
        p, pv = resolve(scene, spec["refs"][0]); prov.append(pv)
        tmp = out.with_name(f"{name}.asis.cand0.png"); imagegen.fit(p, tmp)
        if recipe == "as-is" and spec["refs"][0].startswith("frame:") and spec.get("handoff", True) is not False:
            # a chained start frame comes back out of the model softer and darker than it went in: pre-compensate it
            old_meta = scene.still_meta(name) or {}
            # starting point: this still's own tuned values, else the values tuned for the hand-off just before it in
            # the chain (same framing and light, so they are close), else the defaults
            src_shot = spec["refs"][0].split(":")[1]; prior = {}
            try:
                prior = (scene.still_meta(scene.shot(src_shot).get("still", "")) or {}).get("handoff") or {}
            except StopIteration:
                pass
            tuned = spec["handoff"] if isinstance(spec.get("handoff"), dict) else {"sharp": (old_meta.get("handoff") or prior or handoff.DEFAULT).get("sharp", handoff.DEFAULT["sharp"])}
            comp = dict(handoff.DEFAULT, **tuned)      # only the detail value is carried over; brightness is never pre-lifted
            cv2.imwrite(str(tmp), handoff.compensate(cv2.imread(str(tmp)), comp)); extra_meta["handoff"] = comp
        if recipe == "dim":      # the same picture darker or brighter: nothing is generated, so nothing can drift
            im = cv2.imread(str(tmp)).astype(np.float32) * float(spec.get("gain", 0.15)) + float(spec.get("lift", 0.0))
            cv2.imwrite(str(tmp), np.clip(im, 0, 255).astype(np.uint8))
        res = check_still(scene, tmp, spec); best = (res, tmp, None, "as-is")
        rows.append({"step": "as-is", "n": 0, **{k: res[k] for k in ("ok", "score", "fails", "flags", "ids")}})
        log(f"[still] {name} as-is: {'PASS' if res['ok'] else 'FAIL'} score {res['score']:.2f} ids {res['ids']} {res['fails'] or ''}")
    else:
        if recipe == "compose":
            cid = spec["char"]; cos = spec.get("costume") or scene.cast[cid]
            plate, pv = resolve(scene, spec["plate"]); prov.append(pv)
            key = scene.bible.key(cid, cos); prov.append({"ref": f"key:{cid}/{cos}", "file": str(key), "sha": sha(key)})
            base = out.with_name(f"{name}.base.png")
            compose.place(plate, key, base, crop=tuple(spec.get("crop", (0, 0, 1, 1))), blur=spec.get("blur", 2.0), scale=spec.get("scale", 1.0),
                          x=spec.get("x", 0.5), y=spec.get("y", 1.0), gain=spec.get("gain", 0.6), tint=spec.get("tint", 0.3), flip=spec.get("flip", False))
            anchor = check_still(scene, base, dict(spec, hands={"max": 9}, id_min=scene.T["still_id"]))
            log(f"[still] {name}: master cut-out on the plate, identity {anchor['ids']}")
            rows.append({"step": "composite", "ids": anchor["ids"]}); refs = [base]
        elif blk is not None:
            refs = [pathlib.Path(blk["edit_base"])] + [pathlib.Path(x) for x in blk["refs"]]      # the edit sees the room and the grey things only
        else:
            if not spec.get("refs"):
                raise BibleError(f"still {name} has no refs: every still must be an edit of locked masters (no text-to-image)")
            refs = []
            for r in spec["refs"]:
                p, pv = resolve(scene, r); refs.append(p); prov.append(pv)
        steps = [spec["prompt"]] + list(spec.get("then", []))
        for k, step in enumerate(steps):
            last = k == len(steps) - 1
            best, r_ = _candidates(scene, name, refs, f"{keep} {step} {style}".strip(), spec if last else mid, tries, log, f"s{k}", post=post if (blk is not None and k == 0) else None)
            rows += r_
            if not best or not best[0]["ok"]:
                break
            wd = out.parent / "_work"; wd.mkdir(exist_ok=True)
            import shutil; shutil.copy(best[1], wd / f"{name}.s{k}.png")
            refs = [best[1]]
    meta = {"name": name, "recipe": recipe, "refs": prov, "prompt": best[2] if best else None, "size": best[3] if best else None,
            "candidates": rows, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra_meta}
    if scene.bible.edit_model != cfg.DEFAULT_MODELS["edit"] and drawn_by_edit(meta):
        meta["edit_model"] = scene.bible.edit_model      # only when not the default: a record without it was drawn by mage, as every still before 18 Nov 2026 was
    rej = out.with_name(f"{name}.rejected.png")
    if best and best[0]["ok"]:
        best[1].replace(out); rej.unlink(missing_ok=True)
        meta.update(best[0], sha=sha(out))
        log(f"[still] {name}: LOCKED score {best[0]['score']:.2f} ids {best[0]['ids']} flags {best[0]['flags']}")
    else:
        if best and best[1].exists():
            best[1].replace(rej)          # kept only so a person can see why it failed; never used downstream
        out.unlink(missing_ok=True)
        meta.update(best[0] if best else {"fails": ["no candidate could be made"], "flags": []}, ok=False, sha=None)
        log(f"[still] {name}: FAILED -> shots using it are blocked and flagged")
    for c in out.parent.glob(f"{name}.*.cand*.png"):
        c.unlink()
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def retune_handoff(scene, name, measured, log=print):
    """A take that started on this chained frame came out with a detail / brightness step: correct the frame's
    compensation by the measured error and rebuild it. -> the new compensation."""
    m = scene.still_meta(name) or {}; comp = handoff.retune(m.get("handoff") or handoff.DEFAULT, measured)
    m["handoff"] = comp; scene.still_path(name).with_suffix(".json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    log(f"[still] {name}: hand-off retuned to detail x{comp['sharp']} brightness x{comp['luma']} (take measured {measured})")
    build_still(scene, name, force=True, log=log)
    return comp


def order(scene, names):
    """Stills that reference other stills are built after them."""
    done, out = set(), []
    def visit(n):
        if n in done:
            return
        for r in scene.spec["stills"][n].get("refs", []):
            if r.startswith("still:") and r[6:] in scene.spec["stills"]:
                visit(r[6:])
        done.add(n); out.append(n)
    for n in names:
        visit(n)
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    scene = Scene(argv[0], argv[1]); force = "--force" in argv
    names = [a for a in argv[2:] if not a.startswith("--")] or [n for n, s in scene.spec["stills"].items() if not any(r.startswith("frame:") for r in s.get("refs", []))]
    bad = 0
    for n in order(scene, names):
        try:
            m = build_still(scene, n, force)
            bad += 0 if m.get("ok") else 1
        except BibleError as e:
            print(f"[still] {n}: BLOCKED: {e}"); bad += 1
    print(f"[stills] done, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
