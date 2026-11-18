"""Sets: a house (or any place) as a locked structure, the way a character is a locked face.

A character bible stops a face from changing between shots. Nothing did the same for places: a location was ONE picture
of ONE room from ONE camera position, and props were only words. A film set in a house needs more than that:

  set     the house.                                   id  HAVELI
  room    a room in it, with its own ID.               id  HAVELI/KITCHEN
  exits   which room each door leads to: the map of the house, so a walk from room to room goes the same way every time
  views   locked pictures of the room. "front" is the room's location master; a new view (the reverse angle, the left
          wall) is made ONCE as an angle reshoot of a locked view, then it is locked too. The first time the film
          looks in a direction decides what is there; every later shot must use that picture.
  items   what stands where: fixtures (window, stove, shelves: never move) and props (kettle, plate of meat: belong to
          the room, may only move when the story moves them). Each has an ID, a description and a box in a view.
          An item may exist only in some variants (the meat is there at night_blood, not in the day).

bible/sets.json holds this. Checks that use it, with no extra model (SIFT feature matching from OpenCV):
  locate(frame)                which room / view / variant is this frame? -> a room must be the room the scene says
  inventory(frame, room, ...)  for every item of the room: present, hidden behind a person, out of frame, or CHANGED
Stills and takes are checked against the room they declare; the watchers and the director MCP report it in JSON.

usage: python -m consistency.sets <film> status | sheet | lock [--by NAME] | verify
       python -m consistency.sets <film> locate <image>
       python -m consistency.sets <film> inventory <image> <SET/ROOM> [view] [variant]
       python -m consistency.sets <film> view <SET/ROOM> <name> --yaw DEG [--pitch DEG] [--from front] [--variant V]
"""
import json, pathlib, sys, time
import numpy as np, cv2
from .bible import Bible, BibleError, sha

MIN_INLIERS = 14      # feature matches that agree on one camera position before a frame counts as "this view"


class Sets:
    def __init__(self, project, bible=None):
        self.P = pathlib.Path(project).resolve(); self.bible = bible or Bible(self.P)
        self.D = self.bible.D; self.file = self.D / "sets.json"; self.dir = self.D / "sets"
        self.spec = json.loads(self.file.read_text()) if self.file.exists() else {}
        self._feat = {}

    # ---------------------------------------------------------------- structure
    def rooms(self):
        """-> {"HAVELI/KITCHEN": room dict, ...}"""
        return {f"{s}/{r}": dict(v, set=s, name=r) for s, sv in self.spec.items() for r, v in sv.get("rooms", {}).items()}

    def room(self, rid):
        r = self.rooms().get(rid)
        if r is None:
            raise BibleError(f"no room '{rid}' in bible/sets.json (rooms: {sorted(self.rooms())})")
        return r

    def room_of_location(self, loc):
        """'KITCHEN/night_blood' -> ('HAVELI/KITCHEN', 'night_blood') or (None, variant)."""
        lid, _, var = (loc or "").partition("/")
        for rid, r in self.rooms().items():
            if r.get("location") == lid:
                return rid, var or "master"
        return None, var or "master"

    def plate(self, rid, view="front", variant="master"):
        """The locked picture of a room from one view in one variant (lighting / state)."""
        r = self.room(rid); v = r.get("views", {}).get(view)
        if v is None:
            raise BibleError(f"room {rid} has no view '{view}' (views: {sorted(r.get('views', {}))})")
        if v.get("from", "").startswith("loc:"):
            return self.bible.location(v["from"][4:], variant)
        p = self.dir / r["set"] / r["name"] / f"{view}__{variant}.png"
        if not p.exists():
            raise BibleError(f"view {rid}/{view} has no '{variant}' picture yet: build it with `sets view`")
        return p

    def variants(self, rid, view="front"):
        r = self.room(rid); v = r["views"][view]
        if v.get("from", "").startswith("loc:"):
            lid = v["from"][4:]
            return ["master"] + list(self.bible.spec["locations"][lid].get("variants", {}))
        return sorted(p.stem.split("__")[1] for p in (self.dir / r["set"] / r["name"]).glob(f"{view}__*.png"))

    def items(self, rid, view="front", variant=None):
        return [i for i in self.room(rid).get("items", []) if i.get("view", "front") == view and (variant is None or not i.get("variants") or variant in i["variants"])]

    def path_between(self, a, b):
        """Rooms walked through from room a to room b by the exits map (ids without the set name) -> list or None."""
        sa, ra = a.split("/"); sb, rb = b.split("/")
        if sa != sb: return None
        rooms = self.spec[sa]["rooms"]; seen = {ra: None}; q = [ra]
        while q:
            x = q.pop(0)
            if x == rb:
                out = []
                while x is not None: out.append(x); x = seen[x]
                return out[::-1]
            for y in rooms.get(x, {}).get("exits", {}).values():
                if y in rooms and y not in seen: seen[y] = x; q.append(y)
        return None

    # ---------------------------------------------------------------- matching a frame to a locked view
    @staticmethod
    def _prep(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX))
        return g

    def _features(self, img, key=None):
        if key and key in self._feat:
            return self._feat[key]
        k, d = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02).detectAndCompute(self._prep(img), None)
        out = (np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32), d)
        if key: self._feat[key] = out
        return out

    def register(self, frame, plate_img, key=None):
        """Where is the locked view inside this frame? -> {"M": 2x3 plate->frame (scale, turn, shift), inliers, scale}
        or inliers 0 when the frame does not show that view. A crop, a push-in or a pan of the same view all register."""
        # everything is measured at the PLATE's own size (stills can be 1280x720, takes 1024x576): the frame is brought
        # to that size first, so cached plate features and item boxes always mean the same pixels
        ph, pw = plate_img.shape[:2]
        if frame.shape[:2] != (ph, pw): frame = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        pa, da = self._features(plate_img, key); pb, db_ = self._features(frame)
        if da is None or db_ is None or len(pa) < 8 or len(pb) < 8:
            return {"M": None, "inliers": 0, "scale": None}
        m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db_, k=2)
        good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(good) < 6:
            return {"M": None, "inliers": 0, "scale": None}
        src = np.float32([pa[g.queryIdx] for g in good]); dst = np.float32([pb[g.trainIdx] for g in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000)
        n = int(inl.sum()) if inl is not None else 0
        sc = float(np.hypot(M[0, 0], M[1, 0])) if M is not None else None
        if M is None or not 0.4 <= sc <= 6.0:
            return {"M": None, "inliers": 0, "scale": sc}
        return {"M": M, "inliers": n, "scale": round(sc, 3)}

    def locate(self, frame, only=None):
        """Which locked view is this frame? Tries every room / view / variant (or only the room ids given).
        -> {"room", "view", "variant", "inliers", "scale", "ok", "runner_up": {...}}"""
        rows = []
        for rid, r in self.rooms().items():
            if only and rid not in only: continue
            for view in r.get("views", {}):
                for var in self.variants(rid, view):
                    try:
                        p = self.plate(rid, view, var)
                    except BibleError:
                        continue
                    reg = self.register(frame, cv2.imread(str(p)), key=str(p))
                    rows.append({"room": rid, "view": view, "variant": var, "inliers": reg["inliers"], "scale": reg["scale"]})
        rows.sort(key=lambda x: -x["inliers"])
        if not rows:
            return {"room": None, "ok": False, "inliers": 0}
        best = dict(rows[0]); best["ok"] = best["inliers"] >= MIN_INLIERS
        other = next((x for x in rows[1:] if x["room"] != best["room"]), None)
        if other: best["runner_up"] = other
        return best

    def inventory(self, frame, rid, view="front", variant="master", people=()):
        """Every item of the room against this frame. -> {"registered", "inliers", "items": {id: {status, score, box}}}
        status: present | hidden (a person or other large foreground is in front of it) | out_of_frame | changed | unknown.
        `people`: boxes (x0, y0, x1, y1 in frame pixels) of known people, e.g. face boxes grown to bodies."""
        plate = cv2.imread(str(self.plate(rid, view, variant))); fh, fw = plate.shape[:2]
        if frame.shape[:2] != (fh, fw):
            sx, sy = fw / frame.shape[1], fh / frame.shape[0]; people = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in people]
            frame = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA)
        reg = self.register(frame, plate, key=str(self.plate(rid, view, variant)))
        out = {"room": rid, "view": view, "variant": variant, "registered": reg["M"] is not None and reg["inliers"] >= MIN_INLIERS, "inliers": reg["inliers"], "scale": reg["scale"], "items": {}}
        if not out["registered"]:
            for it in self.items(rid, view, variant):
                out["items"][it["id"]] = {"status": "unknown", "why": "the frame could not be lined up with the room's locked view"}
            return out
        M = reg["M"]; warped = cv2.warpAffine(plate, M, (fw, fh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        valid = cv2.warpAffine(np.full((fh, fw), 255, np.uint8), M, (fw, fh)) > 0
        # structure maps that ignore lighting: local-contrast-normalised grey
        def norm(img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); mu = cv2.GaussianBlur(g, (0, 0), 9); sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), 9)) + 2.0
            return (g - mu) / sd
        a, b = norm(warped), norm(frame)
        # large foreground = where the frame's structure disagrees with the room over a big connected area (a person)
        la, lb = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32), cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        col = cv2.GaussianBlur(np.abs(la[..., 1:] - lb[..., 1:]).sum(axis=2), (0, 0), 6)      # chroma difference ignores relighting
        dis = ((cv2.GaussianBlur(np.abs(a - b), (0, 0), 6) > 0.8) | (col > 14)).astype(np.uint8) & valid.astype(np.uint8)
        dis = cv2.morphologyEx(dis, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(dis, 8)
        fg = np.zeros((fh, fw), bool)
        for k in range(1, nlab):
            if stats[k, cv2.CC_STAT_AREA] > 0.03 * fh * fw: fg |= lab == k
        for (x0, y0, x1, y1) in people:
            fg[int(max(0, y0)):int(min(fh, y1)), int(max(0, x0)):int(min(fw, x1))] = True
        for it in self.items(rid, view, variant):
            x0, y0, x1, y1 = it["box"]; pts = np.float32([[x0 * fw, y0 * fh], [x1 * fw, y0 * fh], [x1 * fw, y1 * fh], [x0 * fw, y1 * fh]])
            q = (M[:, :2] @ pts.T).T + M[:, 2]; X0, Y0 = q.min(axis=0); X1, Y1 = q.max(axis=0)
            cx0, cy0, cx1, cy1 = int(max(0, X0)), int(max(0, Y0)), int(min(fw, X1)), int(min(fh, Y1))
            area = max(1.0, (X1 - X0) * (Y1 - Y0)); vis = max(0, cx1 - cx0) * max(0, cy1 - cy0) / area
            rec = {"box": [round(float(v), 1) for v in (X0, Y0, X1, Y1)], "desc": it.get("desc", ""), "kind": it.get("kind", "prop")}
            if vis < 0.5:
                rec["status"] = "out_of_frame"
            else:
                hid = float(fg[cy0:cy1, cx0:cx1].mean())
                pa, pb = a[cy0:cy1, cx0:cx1], b[cy0:cy1, cx0:cx1]; ok = valid[cy0:cy1, cx0:cx1] & ~fg[cy0:cy1, cx0:cx1]
                if ok.sum() > 60:
                    u, v = pa[ok] - pa[ok].mean(), pb[ok] - pb[ok].mean(); ncc = float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6))
                else:
                    ncc = None
                rec["score"] = None if ncc is None else round(ncc, 3); rec["hidden_share"] = round(hid, 2)
                tex = float(np.abs(pa[ok]).mean()) if ok.sum() > 60 else 0.0; rec["texture"] = round(tex, 2)      # how much there is to recognise
                sharp_view = reg["inliers"] >= 40 and 0.85 <= (reg["scale"] or 1) <= 1.2      # a wide, sharp view of the room; in a close-up the room is soft
                if it.get("lit"):      # a fire or lamp: it must still be burning (bright pixels where the room master has them)
                    gp, gf = cv2.cvtColor(warped[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY), cv2.cvtColor(frame[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2GRAY)
                    want, got = float(np.percentile(gp, 99.5)), float(np.percentile(gf, 99.5)); rec["light"] = [round(got), round(want)]
                    rec["status"] = "hidden" if hid > 0.45 else "present" if got >= 0.45 * want else "changed"
                    out["items"][it["id"]] = rec; continue
                if hid > 0.45 or ncc is None: rec["status"] = "hidden"
                elif ncc >= 0.30: rec["status"] = "present"
                elif ncc < 0.10 and hid < 0.15 and tex > 0.45 and sharp_view: rec["status"] = "changed"      # clear view, clear object, no match
                else: rec["status"] = "unclear"
            out["items"][it["id"]] = rec
        return out

    def check_frame(self, frame, rid, view="front", variant="master", people=()):
        """One call for QC and watchers: is this the declared room, and is everything where the room master has it?
        -> {"room_ok", "found": locate(), "inventory": {...}, "problems": [...], "flags": [...]}"""
        probs, flags = [], []
        inv = self.inventory(frame, rid, view, variant, people); found = None
        if not inv["registered"]:
            found = self.locate(frame)
            if found.get("ok") and found["room"] != rid:
                probs.append(f"this frame shows {found['room']} ({found['view']}), not {rid}: wrong room")
            elif found.get("ok") and (found["room"], found["view"]) == (rid, view):
                inv = self.inventory(frame, rid, view, found["variant"], people)      # right room, other lighting / state
                if found["variant"] != variant: flags.append(f"the frame matches {rid} in variant '{found['variant']}', the shot declares '{variant}'")
            else:
                flags.append(f"could not line this frame up with {rid}/{view} ({inv['inliers']} matching points): the room must be checked by eye")
        for iid, r in inv["items"].items():
            if r["status"] == "changed": probs.append(f"{iid} ({r.get('desc', '')}) " + ("has gone out" if "light" in r else "is not where the room master has it, or has changed"))
            elif r["status"] == "unclear": flags.append(f"{iid}: could not be confirmed (match {r.get('score')}), check by eye")
        return {"room": rid, "view": view, "variant": variant, "room_ok": inv["registered"], "found": found, "inventory": inv, "problems": probs, "flags": flags}

    # ---------------------------------------------------------------- new views, lock, sheet
    def build_view(self, rid, name, yaw=0.0, pitch=0.0, src="front", variant="master", note="", log=print):
        """Make a new locked view of a room as an angle reshoot of an existing locked view (one image edit)."""
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        from cinema import angle_prompt
        from . import imagegen
        r = self.room(rid); out = self.dir / r["set"] / r["name"] / f"{name}__{variant}.png"; out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise BibleError(f"view {rid}/{name} ({variant}) already exists and is locked; a view is made once")
        prompt = angle_prompt.prompt(yaw=yaw, pitch=pitch, subject="this exact room", extra="No people.", keep="Keep every object of the room in the same place in the room, the same walls, the same light.")
        imagegen.edit([self.plate(rid, src, variant)], prompt, out, log=lambda *_: None, model=self.bible.edit_model)
        self.spec[r["set"]]["rooms"][r["name"]].setdefault("views", {})[name] = {"from": f"view:{src}", "yaw": yaw, "pitch": pitch, "note": note}
        self.file.write_text(json.dumps(self.spec, ensure_ascii=False, indent=1)); log(f"[sets] {rid}: new view '{name}' ({variant}) made from '{src}' at yaw {yaw}, pitch {pitch}; annotate its items, then lock")
        return out

    def files(self):
        return [self.file] + sorted(self.dir.rglob("*.png")) if self.file.exists() else []

    def lock(self, by):
        lk = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "locked_by": by, "approved_by": None, "files": {str(p.relative_to(self.D)): sha(p) for p in self.files()}}
        (self.D / "sets.lock.json").write_text(json.dumps(lk, indent=1)); return lk

    def verify(self):
        lp = self.D / "sets.lock.json"
        if not self.file.exists(): return None
        if not lp.exists(): raise BibleError("sets are not locked: run `sets lock` after reviewing the set sheet")
        lk = json.loads(lp.read_text())
        for rel, h in lk["files"].items():
            if not (self.D / rel).exists() or sha(self.D / rel) != h: raise BibleError(f"locked set file changed or missing: {rel}")
        new = [str(p.relative_to(self.D)) for p in self.files() if str(p.relative_to(self.D)) not in lk["files"]]
        if new: raise BibleError(f"set files added after the lock (re-lock to accept): {new}")
        return lk

    def status(self):
        out = {"sets": {}}
        for s, sv in self.spec.items():
            rooms = {}
            for r, rv in sv.get("rooms", {}).items():
                rid = f"{s}/{r}"; views = {}
                for v in rv.get("views", {}):
                    views[v] = {"variants": self.variants(rid, v), "items": [i["id"] for i in self.items(rid, v)]}
                rooms[r] = {"id": rid, "desc": rv.get("desc", ""), "exits": rv.get("exits", {}), "views": views,
                            "fixtures": [i["id"] for i in rv.get("items", []) if i.get("kind") == "fixture"], "props": [i["id"] for i in rv.get("items", []) if i.get("kind", "prop") == "prop"],
                            "planned": bool(rv.get("planned")) or not rv.get("views")}
            out["sets"][s] = {"desc": sv.get("desc", ""), "rooms": rooms}
        try:
            lk = self.verify(); out["lock"] = None if lk is None else {"by": lk["locked_by"], "at": lk["locked_at"], "approved_by": lk.get("approved_by")}
        except BibleError as e:
            out["lock"] = {"problem": str(e)}
        return out

    def sheet(self, log=print):
        """One picture per set: the map of the house, then every room view with its items boxed and named."""
        from PIL import Image, ImageDraw, ImageFont
        def font(n):
            for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
                try: return ImageFont.truetype(f, n)
                except Exception: pass
            return ImageFont.load_default()
        outs = []
        for s, sv in self.spec.items():
            tiles = []
            # ---- the map: rooms as boxes on a ring, exits as lines
            rooms = list(sv.get("rooms", {})); W, Hh = 1600, 520; mp = Image.new("RGB", (W, Hh), (18, 18, 20)); d = ImageDraw.Draw(mp)
            d.text((24, 16), f"SET {s}: {sv.get('desc', '')}"[:120], font=font(26), fill=(235, 235, 235)); pos = {}
            for k, r in enumerate(rooms):      # rooms on a ring, so a line between two rooms does not run through a third
                ang = -np.pi / 2 + 2 * np.pi * k / max(1, len(rooms)) + (np.pi / 4 if len(rooms) == 4 else 0)
                pos[r] = (W / 2 + (W / 2 - 220) * np.cos(ang), 300 + 170 * np.sin(ang)) if len(rooms) > 1 else (W / 2, 290)
            drawn = set()
            for r in rooms:
                for label, to in sv["rooms"][r].get("exits", {}).items():
                    if to in pos and frozenset((r, to)) not in drawn:
                        drawn.add(frozenset((r, to))); d.line([pos[r], pos[to]], fill=(215, 255, 62), width=3)
                        mx, my = (pos[r][0] + pos[to][0]) / 2, (pos[r][1] + pos[to][1]) / 2; d.text((mx - 70, my - 22), label[:30], font=font(15), fill=(190, 190, 190))
            for r in rooms:
                x, y = pos[r]; built = bool(sv["rooms"][r].get("views")) and not sv["rooms"][r].get("planned")
                d.rounded_rectangle([x - 130, y - 44, x + 130, y + 44], 10, fill=(40, 44, 30) if built else (36, 36, 40), outline=(215, 255, 62) if built else (110, 110, 110), width=2)
                d.text((x - 118, y - 34), f"{s}/{r}", font=font(18), fill=(240, 240, 240))
                d.text((x - 118, y - 6), ("locked views: " + ", ".join(sv["rooms"][r].get("views", {}))) if built else "planned, no picture yet", font=font(14), fill=(170, 170, 170))
                d.text((x - 118, y + 16), f"{len(sv['rooms'][r].get('items', []))} items", font=font(14), fill=(170, 170, 170))
            tiles.append(mp)
            for r, rv in sv.get("rooms", {}).items():
                rid = f"{s}/{r}"
                for view in rv.get("views", {}):
                    for var in self.variants(rid, view):
                        try: im = cv2.imread(str(self.plate(rid, view, var)))
                        except BibleError: continue
                        im = cv2.resize(im, (1600, 900)); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                        if g.mean() < 40: im = np.clip(im.astype(np.float32) * min(4.0, 60.0 / max(g.mean(), 1)), 0, 255).astype(np.uint8)   # lift dark plates so the boxes can be read
                        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
                        for it in self.items(rid, view, var):
                            x0, y0, x1, y1 = it["box"]; col = (90, 200, 255) if it.get("kind") == "fixture" else (255, 170, 60)
                            d.rectangle([x0 * 1600, y0 * 900, x1 * 1600, y1 * 900], outline=col, width=3)
                            tw = d.textlength(it["id"], font=font(17)); d.rectangle([x0 * 1600, y0 * 900 - 22, x0 * 1600 + tw + 10, y0 * 900], fill=col); d.text((x0 * 1600 + 5, y0 * 900 - 21), it["id"], font=font(17), fill=(0, 0, 0))
                        d.rectangle([0, 0, 1600, 40], fill=(0, 0, 0)); d.text((14, 8), f"{rid}   view: {view}   variant: {var}   blue = fixture, orange = prop", font=font(20), fill=(235, 235, 235))
                        tiles.append(pil)
            Wd = 1600; sheet = Image.new("RGB", (Wd, sum(t.size[1] for t in tiles)), (0, 0, 0)); y = 0
            for t in tiles: sheet.paste(t, (0, y)); y += t.size[1]
            (self.D / "sheets").mkdir(exist_ok=True); p = self.D / "sheets" / f"SET_{s}.jpg"; sheet.save(p, quality=88); outs.append(p); log(f"[sets] sheet {p}")
        return outs


def people_boxes(face_boxes, shape):
    """Face boxes grown to rough body boxes (for `inventory(people=...)`)."""
    H, W = shape[:2]; out = []
    for x0, y0, x1, y1 in face_boxes:
        w, h = x1 - x0, y1 - y0; out.append((max(0, x0 - 1.3 * w), max(0, y0 - 0.6 * h), min(W, x1 + 1.3 * w), H))
    return out


def main(a):
    if len(a) < 2:
        print(__doc__); return 2
    S = Sets(a[0]); cmd = a[1]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if cmd == "status": print("JSON:" + json.dumps(S.status(), ensure_ascii=False))
    elif cmd == "sheet": S.sheet()
    elif cmd == "lock": print(json.dumps(S.lock(opt("--by", "unknown")), indent=1))
    elif cmd == "verify": print(S.verify())
    elif cmd == "locate": print("JSON:" + json.dumps(S.locate(cv2.imread(a[2])), ensure_ascii=False))
    elif cmd == "inventory":
        r = S.check_frame(cv2.imread(a[2]), a[3], a[4] if len(a) > 4 and not a[4].startswith("--") else "front", a[5] if len(a) > 5 and not a[5].startswith("--") else "master")
        r["inventory"].pop("M", None); print("JSON:" + json.dumps(r, ensure_ascii=False))
    elif cmd == "view":
        print(S.build_view(a[2], a[3], float(opt("--yaw", 0)), float(opt("--pitch", 0)), opt("--from", "front"), opt("--variant", "master")))
    else:
        print(__doc__); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
