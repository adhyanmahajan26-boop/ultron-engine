"""Calibration: the camera of a room picture, so that true size needs no model of the room.

A photo plate looks like a real place and a room painted from grey boxes does not (Flat 1104, 18 Nov 2026: the plates
remade from the blockout read as beige showrooms). What a plate lacked was only its camera. Two numbers are enough:

  horizon_y       where the horizon is in the picture (0 = top, 1 = bottom): the row of everything at camera height
  cam_height_m    how high the camera stood

because for anything standing on the floor of a level-ish camera

  (floor row - top row) / (floor row - horizon row) = its height / camera height

So a person of height h whose feet are at floor row y has their head at  y - h * (y - horizon) / cam_height , whatever
the room looks like. Both numbers come from things of known height that stand on the floor in the picture (a door
2.1 m, a bed 0.5 m, a bedside table 0.55 m, a kitchen counter 0.9 m): each gives one equation, two or more give both
numbers (or one, with the horizon read off the picture). A plate that came from the blockout is calibrated from the
blockout's own camera.

Stored in <film>/bible/calib.json per location (all variants of a location share one camera):
  {"BEDROOM": {"horizon_y": 0.404, "cam_height_m": 1.05, "refs": [...], "fit_cm": 1.2, "by": "who", "at": "..."}}
usage: python -m consistency.calib <film> solve <LOC> --ref bed:0.5:0.865:0.645 --ref table:0.55:0.785:0.585 [--horizon 0.41] [--by NAME]
           a reference is  what:height_m:floor_y:top_y   (rows as a share of the picture's height, at the SAME upright edge)
       python -m consistency.calib <film> sheet <LOC> [variant]      the plate with the horizon, the references and people-height poles
       python -m consistency.calib <film> from-blockout <LOC>        for a plate adopted from the blockout
       python -m consistency.calib <film> show
"""
import json, pathlib, sys, time
import numpy as np, cv2


class Calib:
    def __init__(self, horizon_y, cam_height_m, **kw):
        self.yh = float(horizon_y); self.hc = float(cam_height_m); self.info = kw

    def ppm(self, y):
        """Picture heights per metre for something upright on the floor at row y (rows and result as shares of the height)."""
        return max(1e-6, (y - self.yh)) / self.hc

    def top(self, height_m, floor_y, raise_m=0.0):
        """Row of the top of something height_m tall standing at floor row floor_y (raise_m: its base is that far above the floor)."""
        return floor_y - (raise_m + height_m) * self.ppm(floor_y)

    def row(self, floor_y, up_m):
        """Row of a point up_m above the floor point at floor_y."""
        return floor_y - up_m * self.ppm(floor_y)

    def height_m(self, floor_y, top_y):
        """How tall something is whose base is at floor row floor_y and whose top is at row top_y."""
        return self.hc * (floor_y - top_y) / max(1e-6, floor_y - self.yh)

    def as_dict(self):
        return {"horizon_y": round(self.yh, 4), "cam_height_m": round(self.hc, 3), **self.info}


def solve(refs, horizon=None):
    """refs: [{"what", "height_m", "floor_y", "top_y"}]. Each says (floor - top) * cam_height + height * horizon =
    height * floor. -> (Calib, worst misfit of a reference in cm). With one reference the horizon must be given."""
    if not refs: raise ValueError("at least one reference of known height is needed")
    A = np.array([[r["floor_y"] - r["top_y"], r["height_m"]] for r in refs], float); b = np.array([r["height_m"] * r["floor_y"] for r in refs], float)
    if horizon is not None:
        hc = float(np.mean([(r["height_m"] * (r["floor_y"] - horizon)) / max(1e-6, r["floor_y"] - r["top_y"]) for r in refs])); yh = float(horizon)
    elif len(refs) < 2:
        raise ValueError("one reference gives one equation: give a second reference at another depth, or --horizon")
    elif round(max(r["floor_y"] for r in refs) - min(r["floor_y"] for r in refs), 6) < 0.03:      # all at one depth: every equation is the same line (door 2.05 and counter 1.05 both at 0.80 gave a camera 0.15 m high, refused only by the range check below; 18 Nov 2026)
        raise ValueError(f"all {len(refs)} references stand at the same depth (floor rows {min(r['floor_y'] for r in refs):.3f} to {max(r['floor_y'] for r in refs):.3f}): together they say no more than one. Give --horizon, or add a reference that stands clearly nearer or further (its floor row at least 0.03 away)")
    else:
        (hc, yh), *_ = np.linalg.lstsq(A, b, rcond=None); hc, yh = float(hc), float(yh)
    if not 0.3 <= hc <= 3.5 or not -0.5 <= yh <= 1.5:
        raise ValueError(f"these references give a camera {hc:.2f} m high with the horizon at {yh:.2f}: check the rows (floor_y must be where the thing touches the floor, top_y its top at the same edge)")
    c = Calib(yh, hc); fit = max(abs(c.height_m(r["floor_y"], r["top_y"]) - r["height_m"]) for r in refs) * 100
    return c, fit


def path(film):
    return pathlib.Path(film) / "bible" / "calib.json"


def horizon(plate, tries=4000, seed=7):
    """The horizon of a room photo, read from the picture itself: the edges that run away from the camera (floor meets
    wall, ceiling meets wall, the long sides of a bed or a corridor) all aim at one point, and that point lies on the
    horizon. Line segments are found, the level and the upright ones dropped, and the point most of the rest aim at is
    searched (random pairs, then a least-squares fit on those that agree). With the horizon known, ONE thing of known
    height calibrates the plate. -> {"horizon_y", "x", "support" (segments that agree), "of" (segments tried),
    "sure" (True when at least 8 agree and they are a third of all)} or None when no such edges are found."""
    im = cv2.imread(str(plate)) if not isinstance(plate, np.ndarray) else plate; H, W = im.shape[:2]; k = 1024.0 / W
    g = cv2.cvtColor(cv2.resize(im, (1024, int(round(H * k)))), cv2.COLOR_BGR2GRAY); g = cv2.createCLAHE(2.0, (8, 8)).apply(g); h = g.shape[0]
    segs = cv2.createLineSegmentDetector(0).detect(g)[0]
    if segs is None: return None
    L = []
    for x0, y0, x1, y1 in np.asarray(segs).reshape(-1, 4):
        ln = float(np.hypot(x1 - x0, y1 - y0)); ang = abs(np.degrees(np.arctan2(y1 - y0, x1 - x0))) % 180; ang = min(ang, 180 - ang)
        if ln < 45 or ang < 9 or ang > 80: continue      # level edges and uprights say nothing about depth
        a, b_ = y1 - y0, x0 - x1; n = np.hypot(a, b_); L.append((a / n, b_ / n, -(a * x0 + b_ * y0) / n, ln))
    if len(L) < 6: return None
    A = np.array(L); rng = np.random.default_rng(seed); best = (0.0, None); wts = A[:, 3] / A[:, 3].sum()
    for _ in range(tries):
        i, j = rng.choice(len(A), 2, replace=False, p=wts); d = A[i, 0] * A[j, 1] - A[j, 0] * A[i, 1]
        if abs(d) < 0.08: continue      # nearly parallel in the picture: their meeting point is anywhere
        x = (A[i, 1] * A[j, 2] - A[j, 1] * A[i, 2]) / d; y = (A[j, 0] * A[i, 2] - A[i, 0] * A[j, 2]) / d
        if not (-0.5 * 1024 <= x <= 1.5 * 1024 and -0.2 * h <= y <= 1.2 * h): continue
        ok = np.abs(A[:, 0] * x + A[:, 1] * y + A[:, 2]) < 5.0; score = float(A[ok, 3].sum())
        if score > best[0]: best = (score, ok)
    if best[1] is None: return None
    ok = best[1]; sol, *_ = np.linalg.lstsq(A[ok, :2] * A[ok, 3:4], -A[ok, 2] * A[ok, 3], rcond=None)
    return {"horizon_y": round(float(sol[1]) / h, 4), "x": round(float(sol[0]) / 1024, 4), "support": int(ok.sum()), "of": len(A), "sure": bool(ok.sum() >= 8 and ok.sum() >= 0.33 * len(A))}


def load(film, loc):
    """-> Calib of a location (any variant), or None. A plate adopted from the blockout is calibrated on the spot."""
    p = path(film); d = json.loads(p.read_text()) if p.exists() else {}
    lid = loc.partition("/")[0].replace("loc:", "")
    if lid in d: return Calib(**{k: v for k, v in d[lid].items()})
    c = from_blockout(film, lid)
    return c


def from_blockout(film, lid, size=None):
    """The calibration of a plate that was adopted from the blockout: its camera is known exactly."""
    from . import scale, cfg
    rec = scale.adopted(film).get(f"{lid}/master"); cam = (rec or {}).get("cam")
    if not cam and rec:
        sp = pathlib.Path(film) / "blockouts" / "scaled" / f"{rec['room']}__{rec['view']}.scale.json"
        cam = json.loads(sp.read_text()).get("frame", {}).get("cam") if sp.exists() else None
    if not cam: return None
    W, H = size or (cfg.W, cfg.H)
    return Calib(0.5 - cam["f"] * W * np.tan(np.radians(cam["pitch_deg"])) / H, cam["height_m"], source="blockout", f=cam["f"])


def save(film, lid, calib, refs=None, fit=None, by="unknown"):
    p = path(film); d = json.loads(p.read_text()) if p.exists() else {}
    d[lid] = dict(calib.as_dict(), refs=refs or [], fit_cm=None if fit is None else round(fit, 1), by=by, at=time.strftime("%Y-%m-%d %H:%M:%S")); p.write_text(json.dumps(d, indent=1)); return d[lid]


def sheet(plate, calib, out, refs=(), people=(("1.78 m", 1.78), ("1.65 m", 1.65), ("1.22 m", 1.22))):
    """The plate with the horizon, the references as measured back, and poles of people's heights at several depths:
    what a person looks at to see whether the calibration is right (does a pole reach where a person's head would be)."""
    im = cv2.imread(str(plate)); H, W = im.shape[:2]
    if im.mean() < 60: im = np.clip(im.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)      # a night plate, lifted so it can be read
    yh = int(calib.yh * H); cv2.line(im, (0, yh), (W, yh), (0, 255, 255), 1); cv2.putText(im, f"horizon = camera height {calib.hc:.2f} m", (8, max(14, yh - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for k, r in enumerate(refs):
        x = int(W * (0.3 + 0.1 * k)); a, b = int(r["floor_y"] * H), int(r["top_y"] * H); cv2.line(im, (x, a), (x, b), (255, 160, 0), 2)
        cv2.putText(im, f"{r['what']} {calib.height_m(r['floor_y'], r['top_y']):.2f} m (said {r['height_m']})", (x + 4, (a + b) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 200, 80), 1, cv2.LINE_AA)
    rows = [y for y in (0.98, 0.9, 0.82, 0.76) if y > calib.yh + 0.08]
    for j, fy in enumerate(rows):
        for k, (label, h) in enumerate(people):
            x = int(W * (0.12 + 0.07 * k + 0.2 * j)); a, b = int(fy * H), int(calib.top(h, fy) * H); cv2.line(im, (x, a), (x, b), (80, 255, 80), 2); cv2.circle(im, (x, a), 3, (80, 255, 80), -1)
            if j == 0: cv2.putText(im, label, (x - 16, max(12, b - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 255, 80), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    film, cmd = a[0], a[1]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == "show":
        print("JSON:" + json.dumps(json.loads(path(film).read_text()) if path(film).exists() else {})); sys.exit(0)
    from .bible import Bible
    b = Bible(film); lid = a[2]
    if cmd == "solve":
        refs = []
        for i, x in enumerate(a):
            if x == "--ref":
                w, h, f, t = a[i + 1].split(":"); refs.append({"what": w, "height_m": float(h), "floor_y": float(f), "top_y": float(t)})
        hz = opt("--horizon"); seen = None
        if hz == "auto" or (hz is None and len(refs) == 1):      # one reference: the horizon is read from the picture
            seen = horizon(b.location(lid, "master")); hz = seen["horizon_y"] if (seen and seen["sure"]) else None
            if hz is None:      # most room photos have too few long receding edges for this to be trusted: it then only suggests
                hint = f" The picture suggests {seen['horizon_y']:.2f}, but only {seen['support']} of {seen['of']} edges agree: pass --horizon {seen['horizon_y']:.2f} yourself only if the check sheet then looks right." if seen else ""
                print("JSON:" + json.dumps({"ok": False, "problems": ["the horizon could not be read from this picture with confidence: give a second reference at another depth, or --horizon 0.xx." + hint]})); sys.exit(1)
        try: c, fit = solve(refs, float(hz) if hz is not None else None)
        except ValueError as e:
            print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
        rec = save(film, lid, c, refs, fit, opt("--by", "unknown")); out = b.D / "sheets" / f"CALIB_{lid}.jpg"; out.parent.mkdir(exist_ok=True); sheet(b.location(lid, "master"), c, out, refs)
        print("JSON:" + json.dumps({"ok": fit < 8, "location": lid, **rec, "look_at": str(out), "problems": [f"the references disagree by {fit:.0f} cm: re-read their rows"] if fit >= 8 else []}))
    elif cmd == "horizon":      # what the picture itself says about the horizon (no references needed)
        print("JSON:" + json.dumps(horizon(b.location(lid, a[3] if len(a) > 3 and not a[3].startswith("--") else "master")) or {"ok": False, "problems": ["no receding edges found"]}))
    elif cmd == "from-blockout":
        c = from_blockout(film, lid)
        if c is None: print("JSON:" + json.dumps({"ok": False, "problems": [f"{lid} was not adopted from the blockout"]})); sys.exit(1)
        rec = save(film, lid, c, by="blockout"); print("JSON:" + json.dumps({"ok": True, "location": lid, **rec}))
    elif cmd == "sheet":
        c = load(film, lid)
        if c is None: print("JSON:" + json.dumps({"ok": False, "problems": [f"{lid} is not calibrated"]})); sys.exit(1)
        out = b.D / "sheets" / f"CALIB_{lid}.jpg"; sheet(b.location(lid, a[3] if len(a) > 3 and not a[3].startswith("--") else "master"), c, out, c.info.get("refs", [])); print("JSON:" + json.dumps({"ok": True, "look_at": str(out)}))
