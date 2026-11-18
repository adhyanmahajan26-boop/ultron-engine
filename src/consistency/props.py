"""Props: a held prop (laid on from its master when the still was staged) must stay that prop through the take.

The video model is given the prop only in the start still, and as the take goes on it redraws it: in V1_ARRIVAL A03
(19 Nov 2026) the doll in the boy's hand changed shape and a second doll-like blob grew in the wardrobe corner, on all
three takes, and they passed. This follows the prop through a (held) take and says how like the start it stays.

Where the prop is at the start: the still's stage record (stills/<NAME>.props.png, written by the stage since 19 Nov
2026), else found again by matching its master picture, matted, at the size the calibration gives it (size_m against
the person's height in the still's layout record), inside the person's drawn figure grown by the prop's size.

How it is followed: by colour, which survives turning and the soft redraw. The prop's own pixels in the still give one
colour histogram (hue, saturation, a little brightness), the person's own pixels and the room give two more; each pixel
of a frame is "prop" where the prop's histogram explains it better than both together (PROP_ODDS). That picture of the
still itself must find the prop (SELF_MIN of its own pixels), or the prop cannot be told apart by colour and the check
says so instead of judging. On every third frame the prop is the prop-coloured piece nearest where it was (within
TRACK_REACH of its size), and four numbers are read against the start: its area, its shape (IoU of the two masks laid
centre on centre), its colours (Bhattacharyya distance of the two histograms) and whether another prop-coloured piece
of at least SECOND_MIN of its size is in the picture away from it ("second").

    python -m consistency.props <film> <SCENE> <SHOT> <take.mp4>
"""
import json, pathlib, sys
import numpy as np, cv2

BINS = (18, 16, 6)      # hue, saturation, brightness bins of the colour model
PROP_ODDS = 0.6      # a pixel is the prop's when the prop's histogram gives it 60 percent of the three together (prop, person, room)
SELF_MIN = 0.6      # the colour model must find the prop on the take's first frame with an IoU of at least 0.6, or nothing is judged (B02 at night: 0.50 to 0.52, its green spread over the floor's shadows; A03 by day 0.74 to 0.75)
TRACK_REACH = 1.5      # the prop is looked for within 1.5 of its size of where it was on the last frame it was found
SECOND_MIN = 0.3      # another prop-coloured piece at least 0.3 of the prop's start area, more than one prop size from it, is "a second one"
STEP = 3
# The bars (19 Nov 2026, read off V1_ARRIVAL A03 x3 (redrawn while picked up: area 0.20 to 0.36, outline 0.19 to 0.28, colour 0.37 to 0.42) and the anchored A03 take (doll untouched: 1.00, 0.92, 0.22); B02 at night is not judged. See docs/STAGE.md "Props that change"):
AREA_BAND = (0.55, 1.7)      # the median area over the last third against the start (the hold has taken the camera back, so the prop's size is its own)
SHAPE_MIN = 0.40      # the median shape IoU over the last third
COLOUR_MAX = 0.55      # the median colour distance over the last third
SECOND_SHARE = 0.25      # a second prop-coloured piece on more than a quarter of the frames after the first tenth
LOST_SHARE = 0.4      # the prop not found on more than 40 percent of the frames: flagged, not judged


def _hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def _hist(hsv, mask, smooth=True):
    h = cv2.calcHist([hsv], [0, 1, 2], (mask > 0).astype(np.uint8), list(BINS), [0, 180, 0, 256, 0, 256]).astype(np.float32)
    if smooth:      # a colour one bin away is the same colour rendered a little differently: spread each bin to its neighbours
        from scipy.ndimage import gaussian_filter
        h = gaussian_filter(h, 0.7, mode=("wrap", "nearest", "nearest"))
    return h / max(1.0, float(h.sum()))


def _lookup(hsv, h):
    idx = [np.clip((hsv[..., c].astype(np.int32) * BINS[c]) // r, 0, BINS[c] - 1) for c, r in enumerate((180, 256, 256))]
    return h[idx[0], idx[1], idx[2]]


def held_props(scene, still):
    """The props people hold in a staged still: [(char, prop id)]."""
    spec = scene.spec.get("stills", {}).get(still, {})
    return [(p["char"], p["holds"]) for p in spec.get("people", []) if p.get("holds")] if spec.get("recipe") == "stage" else []


def start_mask(scene, still, char, pid):
    """Where the prop is in the still. -> (uint8 mask, "record" | "found again (match 0.NN)") or (None, why)"""
    sp = scene.still_path(still); rec_p = sp.with_name(f"{still}.props.png")
    if rec_p.exists():
        m = cv2.imread(str(rec_p), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.any(): return (m > 127).astype(np.uint8), "record"
    from . import compose
    img = cv2.imread(str(sp)); H, W = img.shape[:2]
    side = json.loads(sp.with_name(f"{still}.scale.json").read_text()) if sp.with_name(f"{still}.scale.json").exists() else None
    q = ((side or {}).get("frames", {}).get("0", {}).get("people", {}) or {}).get(char)
    hm = ((side or {}).get("people", {}).get(char) or {}).get("height_m")
    if not q or not hm: return None, f"no layout record of {char} in {still}"
    ppm = (q["feet_y"] - q["top_y"]) * H / hm; size_m = float(scene.bible.spec["props"][pid].get("size_m") or 0.26 * hm)
    pm = cv2.imread(str(scene.bible.prop(pid))); pa = compose.matte(pm)
    if pa is None or not (pa > 0.5).any(): return None, f"the {pid.lower()} could not be cut out of its master picture"
    ys, xs = np.nonzero(pa > 0.5); pm, pa = pm[ys.min():ys.max() + 1, xs.min():xs.max() + 1], pa[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    want = size_m * ppm; fx0, fy0, fx1, fy1 = (q.get("drawn") or {}).get("figure") or [0, 0, W, H]
    pad = int(want); x0, y0, x1, y1 = max(0, fx0 - pad), max(0, fy0 - pad), min(W, fx1 + pad), min(H, fy1 + pad)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); best = (-1, None)
    for k in np.linspace(0.8, 1.2, 9):
        s = k * want / max(pm.shape[:2]); t = cv2.resize(pm, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); a = (cv2.resize(pa, (t.shape[1], t.shape[0])) > 0.5).astype(np.uint8)
        if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1] or a.sum() < 30: continue
        r = cv2.matchTemplate(g, cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED, mask=a * 255); r[~np.isfinite(r)] = -1
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[0]: best = (v, (loc, a))
    if best[1] is None or best[0] < 0.4: return None, f"the {pid.lower()} could not be found in {still} (best match {best[0]:.2f})"
    (lx, ly), a = best[1]; m = np.zeros((H, W), np.uint8); m[y0 + ly:y0 + ly + a.shape[0], x0 + lx:x0 + lx + a.shape[1]] = a
    return m, f"found again (match {best[0]:.2f})"


def _pieces(mask, min_area):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    return [(lab == k, int(st[k][4]), cen[k]) for k in range(1, n) if st[k][4] >= min_area]


def _shape_iou(a, b):
    """IoU of two masks laid centre on centre."""
    ya, xa = np.nonzero(a); yb, xb = np.nonzero(b)
    if not len(ya) or not len(yb): return 0.0
    dy, dx = int(round(ya.mean() - yb.mean())), int(round(xa.mean() - xb.mean()))
    bb = np.roll(np.roll(b, dy, 0), dx, 1)
    return float((a & bb).sum()) / max(1, float((a | bb).sum()))


def follow(frames, still, room, people, prop, debug=None):
    """The prop followed through `frames` (the held take, in the still's view). still, room: BGR at the frames' size;
    people: uint8, where the still has people (the prop included); prop: uint8, the prop in the still. -> report"""
    # The colour model and the start it is compared with are read off the take's own first frame (the still's prop
    # mask on it: a held take is in the still's view, and its first frame is the still as the video model renders
    # it). Read off the still, the model lost B02's doll on every frame from the first (night colours shift a little).
    H, W = frames[0].shape[:2]; still = frames[0]; hs = _hsv(still); body = (people > 0) & (cv2.dilate(prop, np.ones((7, 7), np.uint8)) == 0)
    hp, hb, hr = _hist(hs, prop), _hist(hs, body.astype(np.uint8)), _hist(hs, ((people == 0) & (cv2.dilate(prop, np.ones((7, 7), np.uint8)) == 0)).astype(np.uint8))
    odds = hp / (hp + hb + hr + 1e-9); odds[hp < 1e-5] = 0

    def propness(img):
        p = cv2.GaussianBlur(_lookup(_hsv(img), odds).astype(np.float32), (0, 0), 1.5) >= PROP_ODDS
        return cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    p0 = propness(still); a_start = int(prop.sum()); size = np.sqrt(a_start)
    near = cv2.dilate(prop, np.ones((int(size) | 1,) * 2, np.uint8)) > 0
    own = [(m, a, c) for m, a, c in _pieces(p0, max(12, 0.05 * a_start)) if (m & near).any()]
    m0 = np.zeros((H, W), bool)
    for m, _, _ in own: m0 |= m
    self_iou = float((m0 & (prop > 0)).sum()) / max(1, float((m0 | (prop > 0)).sum()))
    rep = {"start_px": a_start, "self_iou": round(self_iou, 3)}
    if self_iou < SELF_MIN:
        return dict(rep, judged=False, why=f"its colours cannot be told apart from the person's and the room's (the colour model finds {self_iou:.2f} of it in the still)")
    a0 = int(m0.sum()); h0 = _hist(hs, m0.astype(np.uint8)); ys, xs = np.nonzero(m0); at = np.array([xs.mean(), ys.mean()]); rows = []
    there = cv2.dilate((p0 > 0).astype(np.uint8), np.ones((int(size / 2) | 1,) * 2, np.uint8)) > 0      # prop-coloured things already in the first frame (a red cushion) are not a second prop
    for i in range(0, len(frames), STEP):
        # Pieces of one prop (a hand across it, its hair and its frock lit apart) are one group: prop-coloured pixels
        # within a quarter of its size of each other. The group nearest where it was is the prop.
        pm = propness(frames[i]); grp = cv2.dilate(pm, np.ones((int(size / 4) | 1,) * 2, np.uint8)); pcs = []
        for gm, _, _ in _pieces(grp, 1):
            mm = gm & (pm > 0); a_ = int(mm.sum())
            if a_ >= max(12, 0.08 * a0): yy, xx = np.nonzero(mm); pcs.append((mm, a_, np.array([xx.mean(), yy.mean()])))
        if not pcs: rows.append([i, None, None, None, None, 0]); continue
        dist = [np.hypot(*(c - at)) for _, _, c in pcs]; k = int(np.argmin(dist))
        if dist[k] > TRACK_REACH * size + 0.5 * size: rows.append([i, None, None, None, None, 0]); continue
        m = pcs[k][0].copy()
        ys, xs = np.nonzero(m); at = np.array([xs.mean(), ys.mean()])
        second = [a for mm, a, c in pcs if not (mm & m).any() and np.hypot(*(c - at)) > size and (mm & ~there).sum() >= SECOND_MIN * a0]
        if debug is not None and i % (STEP * 5) == 0:      # a picture of what was followed: the prop green, other prop-coloured pieces red
            v = frames[i].copy(); v[pm > 0] = (0.5 * v[pm > 0] + (0, 0, 127)).astype(np.uint8); v[m] = (0.4 * v[m] + (0, 150, 0)).astype(np.uint8); debug.append(v)
        hc = _hist(_hsv(frames[i]), cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)))
        rows.append([i, round(m.sum() / a0, 3), round(_shape_iou(m, m0), 3), round(float(cv2.compareHist(h0, hc, cv2.HISTCMP_BHATTACHARYYA)), 3), [round(float(at[0])), round(float(at[1]))], len(second)])
    got = [r for r in rows if r[1] is not None]; n = len(rows); last = [r for r in got if r[0] >= len(frames) - len(frames) // 3]; late = [r for r in rows if r[0] >= len(frames) // 10]
    med = lambda k, rr: round(float(np.median([r[k] for r in rr])), 3) if rr else None
    rep.update(judged=True, frames=n, found=len(got), lost_share=round(1 - len(got) / max(1, n), 3), area_last=med(1, last), shape_last=med(2, last), colour_last=med(3, last),
               area_min=round(min(r[1] for r in got), 3) if got else None, area_max=round(max(r[1] for r in got), 3) if got else None,
               second_share=round(sum(1 for r in late if r[5]) / max(1, len(late)), 3), moved_px=round(float(np.hypot(*(np.array(got[-1][4]) - np.array(got[0][4])))), 1) if len(got) >= 2 else None,
               per_frame=rows)
    return rep


def judge(rep, pid, who):
    """-> (fails, flags) for one prop's report (follow)."""
    name = pid.lower(); fails, flags = [], []
    if not rep.get("judged"):
        flags.append(f"{who}'s {name}: not followed through the take: {rep.get('why')}: checked by eye"); return fails, flags
    if rep["lost_share"] > LOST_SHARE:
        flags.append(f"{who}'s {name}: lost on {rep['lost_share'] * 100:.0f}% of the frames (hidden, or it became something else): checked by eye")
    if rep["second_share"] > SECOND_SHARE:
        fails.append(f"a second {name}-like thing appears beside {who}'s {name} on {rep['second_share'] * 100:.0f}% of the frames: render again (another seed)")
    if rep.get("area_last") is not None and not AREA_BAND[0] <= rep["area_last"] <= AREA_BAND[1]:
        fails.append(f"{who}'s {name} changed size: x{rep['area_last']:.2f} of its area in the start still over the last third: render again (another seed)")
    if rep.get("shape_last") is not None and rep["shape_last"] < SHAPE_MIN:
        fails.append(f"{who}'s {name} changed shape: it matches its start outline {rep['shape_last']:.2f} over the last third (under {SHAPE_MIN}): render again (another seed)")
    if rep.get("colour_last") is not None and rep["colour_last"] > COLOUR_MAX:
        fails.append(f"{who}'s {name} changed colour: distance {rep['colour_last']:.2f} from its start over the last third (over {COLOUR_MAX}): render again (another seed)")
    return fails, flags


def check(scene, shot, frames, view=None):
    """Every held prop of the shot's start still, followed through `frames` (the take as judged). -> (reports by
    "CHAR:PROP", fails, flags), or None when the still holds no prop."""
    from . import hold
    hp = held_props(scene, shot.get("still") or "")
    if not hp: return None
    sp = scene.still_path(shot["still"]); H, W = frames[0].shape[:2]
    rd = lambda p, flag=cv2.IMREAD_COLOR: cv2.imread(str(p), flag) if pathlib.Path(p).exists() else None
    still, room, ppl = rd(sp), rd(sp.with_name(f"{shot['still']}.room.png")), rd(sp.with_name(f"{shot['still']}.people.png"), cv2.IMREAD_GRAYSCALE)
    if room is None: room = still
    if ppl is None: ppl = np.zeros(still.shape[:2], np.uint8)
    out, fails, flags = {}, [], []
    for char, pid in hp:
        m, src = start_mask(scene, shot["still"], char, pid)
        if m is None:
            flags.append(f"{char}'s {pid.lower()}: not followed through the take: {src}: checked by eye"); out[f"{char}:{pid}"] = {"judged": False, "why": src}; continue
        fit = lambda im, interp: cv2.resize(hold.apply_view(im, view) if view else im, (W, H), interpolation=interp)
        r = follow(frames, fit(still, cv2.INTER_AREA), fit(room, cv2.INTER_AREA), (fit(ppl, cv2.INTER_NEAREST) > 127).astype(np.uint8) | (fit(m * 255, cv2.INTER_NEAREST) > 127).astype(np.uint8), (fit(m * 255, cv2.INTER_NEAREST) > 127).astype(np.uint8))
        r["start_from"] = src; out[f"{char}:{pid}"] = r; f_, g_ = judge(r, pid, char); fails += f_; flags += g_
    return out, fails, flags


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 4:
        print(__doc__); sys.exit(2)
    from .scene import Scene
    from . import hold
    from .shotqc import read_frames
    sc = Scene(a[0], a[1]); sh = sc.shot(a[2]); fr = read_frames(a[3])
    res = check(sc, sh, fr, hold.view_of(a[3]))
    if res is None: print("JSON:" + json.dumps({"props": None})); sys.exit(0)
    r, f, g = res
    print("JSON:" + json.dumps({"props": {k: {kk: vv for kk, vv in v.items() if kk != "per_frame"} for k, v in r.items()}, "fails": f, "flags": g, "per_frame": {k: v.get("per_frame") for k, v in r.items()}}))
