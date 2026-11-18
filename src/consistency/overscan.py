"""Overscan: a held shot on a closer framing is rendered on a WIDER cut of its staged picture, held there, and cut back
to its frame (19 Nov 2026, docs/STAGE.md "Overscan").

Why. The video model pushes in or drifts on talk shots even when told the camera is locked (B03 s1155 x1.268, A01
s1134 x1.15 with a slide). The hold (consistency.hold) takes the camera back, but that uncovers a border the take never
rendered, and where a person's body reaches it nothing can fill it: the take had to be framed tighter, and over
hold.MAX_VIEW it failed. Re-feeding the start still as a conditioning frame (takes.anchor_of) stopped the camera and
froze the people with it (head motion 9.6 -> 4.3, listeners 5-8 -> 0.1-0.5).

How. A still with a "frame" is staged on the WHOLE plate, enlarged so that the frame is film size (stage.canvas()), and
stage.build keeps that whole staged picture (stills/_overscan/<STILL>.canvas.png). A still staged before that is
rebuilt from the edits its staging kept (stage.build(replay=...): no image model; the rebuilt frame must equal the
still pixel for pixel). Here:
1. A render still is cut from it: the largest box up to `factor` x the frame on each axis, in multiples of GRID px (the
   LTX two-stage pipeline needs width and height in multiples of 64), the frame inside it, centred as far as the
   picture allows (the margins may differ). Nothing is resized: the canvas is at film scale, so the frame inside the
   render is exactly cfg.W x cfg.H pixels of it (1280x704 around a 1024x576 frame for 1.25: x1.25 across, x1.22 down).
2. LTX renders on it at that size, with no anchor (the people act freely).
3. The hold runs on the wide take against the wide still, its wide room, people and living parts, and cuts the held
   frames to the frame (hold.hold_frames(keep=...)): a push-in up to about the margin has rendered pixels over the
   whole frame, so no uncovered border reaches anyone in it.
4. Everything after (the face lock, QC, the layout and scale records) reads the cut take, in the frame's pixels, as
   before.

On by default for a held shot (takes.hold_applies) rendered with LTX whose still has a "frame" leaving room for at
least MIN_DEFAULT on both axes; then the default anchor is off (an explicit "anchor" on the shot still wins). The shot
switch: "overscan": true (DEFAULT factor) | false | a number (the factor, e.g. 1.2).

A still WITHOUT a "frame" (the whole plate) has nothing outside it: no overscan (that would be outpainting, which this
does not do). Such shots keep the hold and the anchor as they were.
"""
import json, pathlib, shutil
import numpy as np, cv2
from . import cfg

DEFAULT = 1.25      # the render still is up to this much wider than the frame on each axis
MIN_DEFAULT = 1.12      # on by default only where the cut can be at least this much wider on both axes (hold.MAX_VIEW: a take that drifted that far was failed before)
GRID = 64      # ltx-2-mlx generate --distilled is two-stage: half resolution first, so width and height are snapped down to multiples of 64 (ltx_core_mlx patchifiers)


def factor_of(shot):
    """The shot's "overscan": None (not said), False, or a factor over 1. -> value; ValueError for anything else"""
    v = shot.get("overscan")
    if v is None or v is False: return v
    if v is True: return DEFAULT
    if isinstance(v, (int, float)) and 1.0 < float(v) <= 2.0: return float(v)
    raise ValueError(f"shot {shot.get('id')}: \"overscan\" is {v!r}; it is true, false or a factor over 1 and at most 2 (the render still that much wider than the frame)")


def geometry(spec, factor, name="still"):
    """The render still's box in the staged picture (stage.canvas()) for a still's spec. -> {"box": [x, y, w, h],
    "keep": [x, y, cfg.W, cfg.H] (the frame inside the render), "zoom": [w / cfg.W, h / cfg.H], "canvas": [Wc, Hc]},
    or None when the still has no frame or no box wider than the frame fits"""
    from .stage import frame_geom
    Wc, Hc, fr, (ox, oy) = frame_geom(spec, name)
    if fr is None: return None
    w = min(int(factor * cfg.W) // GRID * GRID, Wc // GRID * GRID); h = min(int(factor * cfg.H) // GRID * GRID, Hc // GRID * GRID)
    if w < cfg.W or h < cfg.H or (w, h) == (cfg.W, cfg.H): return None
    bx = int(min(max(0, round(ox + cfg.W / 2 - w / 2)), Wc - w)); by = int(min(max(0, round(oy + cfg.H / 2 - h / 2)), Hc - h))
    return {"box": [bx, by, w, h], "keep": [ox - bx, oy - by, cfg.W, cfg.H], "zoom": [round(w / cfg.W, 4), round(h / cfg.H, 4)], "canvas": [Wc, Hc]}


def plan(scene, shot):
    """The overscan of a shot, or None. -> {"factor", "still", "box", "keep", "zoom", "canvas", "default"}"""
    from . import takes
    f = factor_of(shot)
    if f is False or not shot.get("still") or not takes.hold_applies(scene, shot) or takes.video_model(scene, shot) != "ltx": return None
    if shot.get("control"): return None      # a layout clip is made at the film size
    spec = scene.spec.get("stills", {}).get(shot["still"], {})
    g = geometry(spec, f or DEFAULT, shot["still"])
    if g is None: return None
    if f is None and min(g["zoom"]) < MIN_DEFAULT: return None
    return dict(g, factor=f or DEFAULT, still=shot["still"], default=f is None)


def _dir(scene, still):
    d = scene.still_path(still).parent / "_overscan"; d.mkdir(exist_ok=True); return d


def canvas(scene, still, log=print):
    """The whole staged picture of a still with a frame, and where its people are on it. Kept by stage.build; for a still
    staged before that, rebuilt from the edits its staging kept (stage.build(replay=)), and only used when its frame
    is the still pixel for pixel. -> (BGR, uint8 people 0/255); ValueError when it cannot be had"""
    from .bible import sha
    from . import stage
    from .heavy import heavy
    sp = scene.still_path(still); d = _dir(scene, still); cp, pp, jp = d / f"{still}.canvas.png", d / f"{still}.canvas_people.png", d / f"{still}.canvas.json"
    spec = scene.spec["stills"][still]; Wc, Hc, fr, (ox, oy) = stage.frame_geom(spec, still); now = sha(sp)
    meta = json.loads(jp.read_text()) if jp.exists() else {}
    if cp.exists() and pp.exists() and meta.get("still_sha") == now:
        return cv2.imread(str(cp)), cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)

    def frame_diff(big):      # the frame cut from the staged picture against the still: (max grey levels, share of pixels that differ)
        st = cv2.imread(str(sp))
        if big is None or big.shape[:2] != (Hc, Wc): return 255, 1.0
        dif = np.abs(big[oy:oy + cfg.H, ox:ox + cfg.W].astype(np.int16) - st.astype(np.int16)); return int(dif.max()), float((dif.max(2) > 0).mean())

    why = "no staged picture was kept"
    if cp.exists() and pp.exists() and meta.get("frame") == fr:      # kept by stage.build: used when its frame is this still
        dm, ds = frame_diff(cv2.imread(str(cp)))
        if dm == 0:
            jp.write_text(json.dumps(dict(meta, still_sha=now), indent=1)); return cv2.imread(str(cp)), cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        why = f"the staged picture kept is not the one this still was cut from (its frame differs by up to {dm} grey levels on {ds * 100:.2f}% of it)"
    work = sp.parent / "_work" / still      # rebuilt from the staging's own edits
    if not work.exists(): raise ValueError(f"still {still}: {why}, and there is no staging work folder ({work}) to rebuild it from: stage the still again, or put \"overscan\": false on the shot")
    tmp = d / "_replay"; tmp.mkdir(exist_ok=True)
    log(f"[overscan] {still}: {why}: rebuilding the whole staged picture from the edits its staging kept (no image model)")
    try:
        with heavy("cpu", lambda *_: None): rep = stage.build(scene, still, spec, tmp / f"{still}.png", log=lambda *_: None, replay=work)
        big = cv2.imread(str(tmp / "_overscan" / cp.name)); dm, ds = frame_diff(big)
        bad = None if (rep.get("ok") and dm == 0) else (f"its staging did not pass ({rep.get('problems')})" if not rep.get("ok") else f"its frame differs from the still by up to {dm} grey levels on {ds * 100:.1f}% of it (the staging code changed since)")
    except stage.ReplayError as e: bad = str(e)
    if bad is None:
        for n_ in (cp.name, pp.name): shutil.copyfile(tmp / "_overscan" / n_, d / n_)
        jp.write_text(json.dumps(dict(json.loads((tmp / "_overscan" / jp.name).read_text()), still_sha=now), indent=1))
        log(f"[overscan] {still}: the rebuilt staged picture's frame is the still, pixel for pixel")
        return big, cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
    log(f"[overscan] {still}: the rebuilt staging is not this still ({bad}): the still is extended instead, its people continued from their own edits")
    with heavy("cpu", lambda *_: None): big, ppl, info = extend(scene, still, work)
    cv2.imwrite(str(cp), big); cv2.imwrite(str(pp), ppl)
    jp.write_text(json.dumps({"frame": fr, "frame_px": [ox, oy, cfg.W, cfg.H], "size": [Wc, Hc], "extended": info, "still_sha": now}, indent=1))
    log(f"[overscan] {still}: extended; along the frame's edge the continued people differ from the still by {', '.join(f'{c} {v}' for c, v in info['seam'].items()) or 'nothing (nobody crosses it)'} grey levels (mean)")
    return big, ppl


SEAM_MAX = 12.0      # extend(): where a person crosses the frame's edge, their continuation (the staging's own edit, toned to the still) may differ from the still by at most this many grey levels on average over the 24 px inside the edge; more is a visible step at the frame's edge


def extend(scene, still, work):
    """The whole staged picture of a still staged before it was kept, when its staging cannot be replayed (the staging
    code changed since): the still itself inside the frame (pixel for pixel), the room (the enlarged plate) outside
    it, and every person the frame cuts off continued there from the edit their staging used (<who>.try<n>.out.png of
    the try the record says was used, laid on its recorded cut as the staging laid it), its colour matched to the
    still on the person's own pixels near the frame's edge. Shadows outside the frame are not drawn.
    -> (BGR, uint8 people 0/255, {"seam": {person: mean grey levels}, "gain": {...}}); ValueError when a person's edit
    is missing, the figure was moved by a fit (not recorded well enough to lay again), or the seam is over SEAM_MAX"""
    from . import stage, compose
    sp = scene.still_path(still); spec = scene.spec["stills"][still]; Wc, Hc, fr, (ox, oy) = stage.frame_geom(spec, still); W, H = cfg.W, cfg.H
    rp = pathlib.Path(work) / "stage.json"
    if not rp.exists(): raise ValueError(f"still {still}: its staging record {rp} is missing")
    rec = json.loads(rp.read_text()); st = cv2.imread(str(sp)); big = stage.canvas(scene, spec, still)[0].astype(np.float32)
    pf = np.zeros((Hc, Wc), np.uint8); pf[oy:oy + H, ox:ox + W] = cv2.imread(str(sp.with_name(f"{still}.people.png")), cv2.IMREAD_GRAYSCALE) > 127
    ppl = np.zeros((Hc, Wc), np.float32); seam, gains = {}, {}; inf = np.zeros((Hc, Wc), bool); inf[oy:oy + H, ox:ox + W] = True
    stc = np.zeros((Hc, Wc, 3), np.float32); stc[oy:oy + H, ox:ox + W] = st
    for r in rec.get("people", []):
        cid = r["char"]; n = r.get("used_try"); tr = next((t for t in r.get("tries", []) if t.get("n") == n), None)
        if not r.get("ok") or tr is None: raise ValueError(f"still {still}: {cid} has no used try in the staging record")
        if r.get("fit") or tr.get("fit"): raise ValueError(f"still {still}: {cid} was fitted (moved and scaled) after the edit: the continuation cannot be laid where the still has the figure")
        ap, bp = pathlib.Path(work) / f"{cid}.try{n}.out.png", pathlib.Path(work) / f"{cid}.try{n}.in.png"
        if not (ap.exists() and bp.exists()): raise ValueError(f"still {still}: {cid}'s edit ({ap.name}) was not kept")
        before = cv2.imread(str(bp)); eh, ew = before.shape[:2]; after = cv2.resize(cv2.imread(str(ap)), (ew, eh))
        X0, Y0, X1, Y1 = [int(round(v)) for v in tr["crop"]]; X0, Y0, X1, Y1 = X0 + ox, Y0 + oy, X1 + ox, Y1 + oy; cw, ch = X1 - X0, Y1 - Y0
        m = compose.matte(after)
        if m is None: raise ValueError("no matte network installed")
        chg = (np.abs(cv2.GaussianBlur(after, (0, 0), 2).astype(np.float32) - cv2.GaussianBlur(before, (0, 0), 2).astype(np.float32)).max(2) > 18).astype(np.uint8)
        fx0, fy0, fx1, fy1 = [int(round(v)) for v in (r.get("figure") or tr["figure"])]; fx0, fy0, fx1, fy1 = fx0 + ox, fy0 + oy, fx1 + ox, fy1 + oy
        g_ = 0.03 * (fy1 - fy0); fb = np.zeros((eh, ew), np.uint8); kx, ky = ew / cw, eh / ch
        fb[max(0, int((fy0 - g_ - Y0) * ky)):int((fy1 + g_ - Y0) * ky), max(0, int((fx0 - g_ - X0) * kx)):int((fx1 + g_ - X0) * kx)] = 1
        solid = ((m > 0.4) & (cv2.dilate(chg, np.ones((15, 15), np.uint8)) > 0) & (fb > 0)).astype(np.uint8)
        al = np.clip(m * cv2.dilate(solid, np.ones((7, 7), np.uint8)), 0, 1)
        small = cv2.resize(after, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32); al = cv2.resize(al, (cw, ch), interpolation=cv2.INTER_AREA)
        ax0, ay0, ax1, ay1 = max(0, X0), max(0, Y0), min(Wc, X1), min(Hc, Y1); sub = (slice(ay0 - Y0, ay1 - Y0), slice(ax0 - X0, ax1 - X0)); dst = (slice(ay0, ay1), slice(ax0, ax1))
        A = np.zeros((Hc, Wc), np.float32); A[dst] = al[sub]; E = np.zeros((Hc, Wc, 3), np.float32); E[dst] = small[sub]
        # the colour: matched to the still on this person's own solid pixels inside the frame, the lowest third of what the frame shows of them (what goes on past its edge)
        on = (A > 0.95) & (pf > 0) & inf; ys = np.nonzero(on)[0]
        if len(ys) >= 400:
            low = on & (np.arange(Hc)[:, None] >= ys.min() + 2 * (ys.max() - ys.min()) / 3); low = low if low.sum() >= 400 else on
            g = np.array([float(np.median((stc[..., c][low] + 6) / (E[..., c][low] + 6))) for c in range(3)], np.float32); how = "matched on the still"
        else:      # nobody of this person inside the frame: the staging's own tone (the room around the figure in what was sent against what came back)
            bg = (cv2.dilate(solid, np.ones((41, 41), np.uint8)) == 0)
            g = np.array([float(np.median((before[..., c][bg].astype(np.float32) + 6) / (after[..., c][bg].astype(np.float32) + 6))) for c in range(3)], np.float32); how = "the staging's tone"
        g = np.clip(g, 0.5, 2.0); gains[cid] = {"gain": [round(float(v), 3) for v in g], "from": how}
        big = big * (1 - A[..., None]) + np.clip(E * g, 0, 255) * A[..., None]; ppl = np.maximum(ppl, A)
        crosses = (pf > 0) & inf & (A > 0.5)
        band = np.zeros((Hc, Wc), bool); band[oy:oy + H, ox:ox + W] = True; band[oy + 24:oy + H - 24, ox + 24:ox + W - 24] = False; sm = band & crosses
        if sm.sum() >= 50: seam[cid] = round(float(np.abs(cv2.cvtColor(np.clip(big, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(stc.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))[sm].mean()), 2)
    bad = {c: v for c, v in seam.items() if v > SEAM_MAX}
    if bad: raise ValueError(f"still {still}: continued past the frame, {', '.join(bad)} differ from the still along its edge by {', '.join(str(v) for v in bad.values())} grey levels (more than {SEAM_MAX}): stage the still again, or put \"overscan\": false on the shot")
    out = np.clip(big, 0, 255).astype(np.uint8); out[oy:oy + H, ox:ox + W] = st      # the still itself inside the frame, pixel for pixel
    pm = ((ppl > 0.4).astype(np.uint8) * 255); pm[oy:oy + H, ox:ox + W] = pf[oy:oy + H, ox:ox + W] * 255
    return out, pm, {"seam": seam, "gain": gains, "from": str(rp)}


def prepare(scene, shot, log=print):
    """The pictures an overscan take is rendered on and held to: the render still, its room with nobody in it, its
    people, at the render size (stills/_overscan/<STILL>.<w>x<h>+<x>+<y>[.room|.people].png). -> plan with "files",
    or None when the shot has no overscan; ValueError when it should and cannot"""
    from . import stage
    p = plan(scene, shot)
    if p is None: return None
    st = p["still"]; spec = scene.spec["stills"][st]; bx, by, w, h = p["box"]; d = _dir(scene, st); tag = f"{w}x{h}+{bx}+{by}"
    files = {k: d / f"{st}.{tag}{'' if k == 'still' else '.' + k}.png" for k in ("still", "room", "people")}
    big, ppl = canvas(scene, st, log)
    pics = {"still": big[by:by + h, bx:bx + w], "room": stage.canvas(scene, spec, st)[0][by:by + h, bx:bx + w], "people": ppl[by:by + h, bx:bx + w]}
    for k, im in pics.items():
        old = cv2.imread(str(files[k]), cv2.IMREAD_UNCHANGED) if files[k].exists() else None
        if old is None or old.shape != im.shape or (old != im).any(): cv2.imwrite(str(files[k]), im)
    return dict(p, files={k: str(v) for k, v in files.items()})


def horizon(scene, p):
    """The still's horizon (stage.horizon_of, a share of the frame's height) as a share of the render still's height.
    -> (row or None, where it came from)"""
    from . import stage
    hz, why = stage.horizon_of(scene, scene.spec["stills"][p["still"]], p["still"])
    if hz is None: return None, why
    return (hz * cfg.H + p["keep"][1]) / p["box"][3], why + ", on the overscan render"


def alive(scene, p, shot):
    """The living parts on the render still (stage.alive, cut to the render box instead of the frame): uint8 or None."""
    from . import stage
    spec = scene.spec["stills"][p["still"]]; decl = stage.alive_of(scene, spec, shot)
    if decl is None: return None
    Wc, Hc = p["canvas"]; bx, by, w, h = p["box"]; m = stage._alive_canvas(decl, Wc, Hc)[by:by + h, bx:bx + w].copy()
    return m if m.any() else None


def signature(p):
    """What names the overscan in a take's tag (takes.take_tag): the render box. -> str"""
    return "overscan=" + ",".join(str(v) for v in p["box"])
