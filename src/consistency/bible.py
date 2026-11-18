"""Character bible: one LOCKED master set per character, costume, prop and location.

Why: the first Munh Dikhai cut made 51 of 91 stills as fresh text-to-image, so every scene got a new face. Here a
character is created once (the seed portrait), expanded into verified views and costumes, and locked. Every scene
still is then an EDIT of these masters and every check compares against them. No model or LoRA training is involved:
identity is carried by reference images plus an ArcFace gallery built from the verified views.

Project layout (inside a film folder):
  bible/bible.json          authored spec: characters, costumes, props, locations
  bible/masters/<CHAR>/     seed.png, view_<name>.png, costume_<id>.png
  bible/masters/_loc/<LOC>/ master.png, <variant>.png
  bible/masters/_prop/      <PROP>.png
  bible/state.json          what was built, with identity scores and signatures
  bible/gallery.npz         ArcFace templates per character
  bible/sheets/             one reference sheet per character + LOCATIONS.jpg
  bible/bible.lock.json     sha256 of every master; scene work refuses to run if anything changed after the lock

usage: python -m consistency.bible <project> build [CHAR ...] | sheets | lock [--by NAME] | approve --by NAME | verify | status
       python -m consistency.bible <project> bodies [CHAR ...] [--costume day] [--view back|front] [--force] [--no-facefix]
           full-length standing pictures, front and back, per costume: what a whole person is placed from in a still.
           Each costume needs "legs" in bible.json. They are made in bible/pending/<CHAR>/ (with every candidate) and do
           not touch the lock; the character sheet shows them as WAITING. --view back --force makes a back master
           again without touching the front (look at every back on the sheet for front details drawn on the back).
           An animal ("kind": "animal") also gets --view side, and needs no "legs". A character or costume with no
           readable face ("face": false) is judged by look; the sheet marks those masters BY LOOK.
       python -m consistency.bible <project> accept-bodies [CHAR ...] [--costume day]
           after a person approved them: they become masters (then renew the lock).
       python -m consistency.bible <project> accept-bodies CHAR --costume day --pick N [--view front|back|side] --by NAME
           candidate N of a build (also of one that failed its score), accepted by eye: the same cut-out, the state says
           who picked it and its scores (then renew the lock). A film may instead set "thresholds": {"body_id": ...}.
       python -m consistency.bible <project> recut-bodies [CHAR ...]
           the cut-outs of the accepted full-length masters made again from their pictures (then renew the lock).
"""
import hashlib, json, pathlib, shutil, sys, time
import numpy as np, cv2
from . import cfg, faces, imagegen, continuity, compose

STUDIO = "plain neutral dark grey studio background, soft even studio light. Photorealistic portrait photograph, 85mm lens, real skin texture, sharp focus on the eyes."
VIEWS = {  # name -> (instruction, goes into the identity gallery?)
    "front": ("front view, facing the camera directly, neutral calm expression, mouth closed, head and shoulders portrait", True),
    "left": ("{pos} head turned slightly to {pos} left, about 25 degrees, both eyes clearly visible, neutral calm expression, mouth closed, head and shoulders portrait", True),
    "right": ("{pos} head turned slightly to {pos} right, about 25 degrees, both eyes clearly visible, neutral calm expression, mouth closed, head and shoulders portrait", True),
    "smile": ("front view, facing the camera, a warm natural smile, head and shoulders portrait", True),
    "intense": ("front view, facing the camera, eyes wide open, eyebrows raised, lips slightly parted, a frightened expression, head and shoulders portrait", True),
    "down": ("front view, chin lowered, looking down, calm, head and shoulders portrait", True),
}
SIZES = ["1280x720", "1088x608", "1216x688", "960x544"]
TWEAKS = ["", " Natural unretouched skin.", " Same person, same age."]


class BibleError(RuntimeError):
    pass


def alive_value(v, where="alive"):
    """A checked "alive" declaration: the living parts of a picture (trees, water, a fire, a screen, a flag, curtains in
    wind) whose own movement a held take keeps (consistency.hold). "all", or a list of boxes [x0, y0, x1, y1] as shares
    of the plate. None, false or [] (nothing alive) -> None. A ValueError says what to write."""
    if v is None or v is False or (isinstance(v, (list, tuple)) and not v): return None
    if v == "all": return "all"
    if isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v): v = [v]      # one box written without the outer list
    bad = f"{where}: \"alive\" is {v!r}; it is \"all\" or a list of boxes [x0, y0, x1, y1] as shares of the plate (0..1, x0 < x1, y0 < y1)"
    if not isinstance(v, (list, tuple)): raise ValueError(bad)
    out = []
    for b in v:
        if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b)): raise ValueError(bad)
        x0, y0, x1, y1 = [float(x) for x in b]
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1): raise ValueError(bad)
        out.append([x0, y0, x1, y1])
    return out


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


class Bible:
    def __init__(self, project):
        self.P = pathlib.Path(project).resolve()
        self.D = self.P / "bible"
        self.M = self.D / "masters"
        if not (self.D / "bible.json").exists():
            raise BibleError(f"no bible/bible.json in {self.P}")
        self.spec = json.loads((self.D / "bible.json").read_text())
        self.state = json.loads((self.D / "state.json").read_text()) if (self.D / "state.json").exists() else {"chars": {}, "locs": {}, "props": {}}
        self.T = dict(cfg.T, **self.spec.get("thresholds", {}))
        self._g = None
        try: self.models = cfg.film_models(self.spec.get("models"))      # the film's model choice, resolved once here: every edit of this film (masters, sets, stills, stage) goes to this one
        except ValueError as e: raise BibleError(f"bible.json: {e}")

    @property
    def edit_model(self):
        """The short name of the edit model this film draws with ("mage" unless bible.json "models" says otherwise)."""
        return self.models["edit"]

    # ------------------------------------------------------------ lookups
    @property
    def chars(self):
        return self.spec["characters"]

    # Characters with no face the face network can read (18 Nov 2026): a ghost with her hair over her face, a bride under
    # a veil, a masked figure, a dog. "face": false on a character (never readable), "face": false on a costume (hidden
    # in that costume only), "kind": "animal" (not a human body; implies no face). Without them every character is a
    # person whose face is read, as before.
    KINDS = ("person", "animal")

    def kind(self, cid):
        """"person" (the default) or "animal" (bible.json "kind"). Anything else is an error that names the two."""
        k = self.chars[cid].get("kind", "person")
        if k not in self.KINDS: raise BibleError(f"{cid}: \"kind\" is {k!r}; it is \"person\" (the default) or \"animal\"")
        return k

    def reads_face(self, cid, costume=None):
        """Does the face network get a face of this character to read (in this costume)? False for "kind": "animal",
        for "face": false on the character, and for "face": false on the costume given. -> bool"""
        c = self.chars[cid]
        for where, v in (("", c), (f"/{costume}", (c.get("costumes", {}).get(costume) or {}) if costume else {})):
            if "face" in v and not isinstance(v["face"], bool): raise BibleError(f"{cid}{where}: \"face\" is {v['face']!r}; it is false (no face the network can read) or left out")
        if self.kind(cid) == "animal" or c.get("face", True) is False: return False
        return not (costume and (c.get("costumes", {}).get(costume) or {}).get("face", True) is False)

    def hides_face(self, cid):
        """Is there any costume of this character in which the face cannot be read? -> bool"""
        return not self.reads_face(cid) or any(not self.reads_face(cid, cos) for cos in self.chars[cid].get("costumes", {}))

    # A hidden face must stay hidden, and be SAID (18 Nov 2026, round 3: the GHOST's seed had her hair over the whole
    # face; her key, every front candidate and her staged still showed the full face, because "Keep the person exactly
    # the same: same face, hair, ..." asked for one and nothing looked). A PERSON with "face": false on the character or
    # on the costume worn says what hides it: "hidden" (on the costume when only that costume hides it).
    HIDDEN_EXAMPLE = "\"hidden\": \"her long wet black hair hangs straight down over her whole face; no part of her face can be seen\""

    def hidden(self, cid, costume=None):
        """The sentence that says what hides the face of a person who has none readable in this costume, or None
        (a face, or an animal). The costume's "hidden", else the character's. Missing: a BibleError saying what to write."""
        if self.kind(cid) == "animal" or self.reads_face(cid, costume): return None
        c = self.chars[cid]; cs = (c.get("costumes", {}).get(costume) or {}) if costume else {}
        h = str(cs.get("hidden") or c.get("hidden") or "").strip()
        if not h:
            where = f"the costume {cid}/{costume}" if cs.get("face", True) is False and c.get("face", True) is not False else f"the character {cid}"
            raise BibleError(f"{cid}: the face is hidden (\"face\": false) but nothing says how: write on {where} what hides it, as a statement, for example {self.HIDDEN_EXAMPLE}")
        h = h[0].upper() + h[1:]
        return h if h.endswith((".", "!")) else h + "."

    def hides_person_face(self, cid, costume=None):
        """A person (not an animal) whose face is hidden in this costume: the one case the face network still looks, for a face showing."""
        return self.kind(cid) != "animal" and not self.reads_face(cid, costume)

    def face_showing(self, path):
        """Does the face network find a face in a master candidate (detection at least 0.6, at least 2 percent of the
        picture's width)? For a person whose face is hidden: the edit uncovered it. -> (True | False | None when the face
        network could not run, why)"""
        try:
            im = faces.read(path); W_ = im.shape[1]
            got = [f for f in faces.detect(im) if f["det"] >= 0.6 and (f["box"][2] - f["box"][0]) >= 0.02 * W_]
        except Exception as e: return None, f"face check not run ({type(e).__name__}: {e}): checked by eye"
        return bool(got), (f"the face is showing (detection {got[0]['det']:.2f}, {got[0]['box'][2] - got[0]['box'][0]:.0f} px wide)" if got else "")

    SEED_VIEWS = ("front", "side")

    def seed_view(self, cid):
        """An animal's "seed_view": "side" when its seed IS its side view (then the side body is the seed cut out), else "front"."""
        v = self.chars[cid].get("seed_view", "front")
        if v not in self.SEED_VIEWS: raise BibleError(f"{cid}: \"seed_view\" is {v!r}; it is \"front\" (the default) or \"side\" (the seed shows the animal side-on)")
        if v == "side" and self.kind(cid) != "animal": raise BibleError(f"{cid}: \"seed_view\": \"side\" is for an animal (\"kind\": \"animal\")")
        return v

    LOOK_K = 2.0      # a master judged by look fails over LOOK_K x T["costume_dist"] (18 Nov 2026: the bar the design asked for, not tuned)

    def look_bar(self):
        return self.LOOK_K * self.T["costume_dist"]

    def look_of(self, path):
        """The clothes signature (stage.clothes_sig, the stage recipe's clothes check) of the figure in a studio picture,
        cut out by colour (compose.cutout_full: no face and no network needed); a BGRA cut-out is read as it is.
        -> sig or None"""
        from . import stage
        path = pathlib.Path(path); im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is not None and im.ndim == 3 and im.shape[2] == 4: return stage.ref_clothes(path)
        tmp = path.with_name(path.stem + ".look.tmp.png")
        try: compose.cutout_full(path, tmp); return stage.ref_clothes(tmp)
        except Exception: return None
        finally: tmp.unlink(missing_ok=True)

    def save_state(self):
        (self.D / "state.json").write_text(json.dumps(self.state, ensure_ascii=False, indent=1))

    def cdir(self, cid):
        d = self.M / cid; d.mkdir(parents=True, exist_ok=True); return d

    def seed(self, cid):
        return self.M / cid / "seed.png"

    def view(self, cid, name):
        return self.M / cid / f"view_{name}.png"

    def costume(self, cid, costume):
        p = self.M / cid / f"costume_{costume}.png"
        if not p.exists():
            raise BibleError(f"no costume master {cid}/{costume}; build the bible first")
        return p

    def location(self, lid, variant="master"):
        p = self.M / "_loc" / lid / f"{variant}.png"
        if not p.exists():
            raise BibleError(f"no location master {lid}/{variant}")
        return p

    def ground(self, lid):
        """What people stand on at a location, for the words of a staged still ("sits on the pavement"): "ground" of the
        location in bible.json ("pavement", "grass", "sand", "the wooden deck"), else "floor" (a room). 18 Nov 2026: the
        stage words said "the floor" and "the edge of the bed" in every place."""
        return (self.spec.get("locations", {}).get(lid) or {}).get("ground") or "floor"

    def place(self, lid):
        """What the setting of a location is ("street", "forest", "café"): "place" in bible.json, else "room"."""
        return (self.spec.get("locations", {}).get(lid) or {}).get("place") or "room"

    def alive(self, lid):
        """The living parts of a location's plate (bible.json "alive": "all" or boxes [x0, y0, x1, y1] as shares of the
        plate), checked (alive_value), or None. A held take keeps their own movement: STREET_LAB and FOREST_LAB, 18 Nov
        2026, had trees whose leaves the hold froze (3.3 and 18 percent of the moving pixels)."""
        return alive_value((self.spec.get("locations", {}).get(lid) or {}).get("alive"), f"location {lid}")

    def prop(self, pid):
        p = self.M / "_prop" / f"{pid}.png"
        if not p.exists():
            raise BibleError(f"no prop master {pid}")
        return p

    FACE_THINGS = ("doll", "puppet", "mask", "portrait", "photograph", "photo of", "statue", "idol", "figurine", "poster", "painting of", "teddy", "mannequin", "toy", " face")

    def prop_has_face(self, pid):
        """A prop with a face of its own (a doll, a portrait, a mask): a face detector can find it in any picture it is
        in, and it is nobody of the cast. "has_face": true / false in bible.json decides. Without that: the words of
        its description (a rag doll's button eyes are no face to the detector in its master picture, and are one in
        half the frames a video model makes of it: Flat 1104), or a face found in its master picture (the answer is
        kept in bible/prop_faces.json, by the master's sha)."""
        spec = self.spec.get("props", {}).get(pid, {})
        if "has_face" in spec: return bool(spec["has_face"])
        words = f" {pid} {spec.get('name', '')} {spec.get('desc', '')} ".lower().replace("_", " ")
        if any(w in words for w in self.FACE_THINGS): return True
        p = self.M / "_prop" / f"{pid}.png"
        if not p.exists(): return False
        cp = self.D / "prop_faces.json"; cache = json.loads(cp.read_text()) if cp.exists() else {}; h = sha(p)
        if cache.get(pid, {}).get("sha") != h:
            from . import faces
            try: n = len([f for f in faces.detect(faces.read(p)) if f["det"] >= 0.5])
            except Exception: return False
            cache[pid] = {"sha": h, "has_face": n > 0}; cp.write_text(json.dumps(cache, indent=1))
        return bool(cache[pid]["has_face"])

    def prop_faces(self, names):
        """How many faces in a picture may belong to things: the props named that have a face."""
        return sum(1 for p in (names or []) if self.prop_has_face(p))

    FACE_RATIO = (0.025, 0.075)      # eye distance as a share of body height that is believed (an adult about 0.04, a big-headed child 0.055)
    MOUTH_RATIO = (0.6, 1.6)         # eye line to mouth line in eye distances that is believed for a front master (measured 0.94 to 1.07)

    def face_shape(self, cid, costume=None):
        """The character's own face as their full-length FRONT master has it (body_<costume>.png: the largest face; the
        body's height is the row extent of alpha > 128 in body_<costume>.rgba.png):
          "eye_share"    eye distance (first two key points) as a share of body height. The textbook 63 mm (56 mm for a
                         child) is not what was approved: NAINA 0.0406 / 0.0413 (day / night), KABIR 0.0386 / 0.0441,
                         ISHAAN 0.0549 / 0.0555, a big-headed boy (0.068 m at 1.22 m) by design (Flat 1104, 18 Nov 2026)
          "mouth_ratio"  eye line midpoint to mouth line midpoint, in eye distances, on a face square to the camera: what
                         "facing us and level" looks like for this face (ISHAAN 0.94: a child's short lower face read as
                         a lowered head against a fixed 0.85 to 1.35)
        costume: that costume's master, else the median over the costumes that have one. Kept in bible/face_ratios.json
        by character and costume with the masters' sha. -> {"eye_share": float or None, "mouth_ratio": float or None}
        (None: no full-length master, no face in it, or a value outside FACE_RATIO / MOUTH_RATIO: the cache says why)"""
        coss = [costume] if costume else list(self.chars.get(cid, {}).get("costumes", {}))
        if cid in self.chars: coss = [cos for cos in coss if self.reads_face(cid, cos)]      # no readable face: nothing to measure, and the face network is not called (18 Nov 2026)
        cp = self.D / "face_ratios.json"; cache = json.loads(cp.read_text()) if cp.exists() else {}; got, mouth = [], []; changed = False
        for cos in coss:
            p, pa = self.M / cid / f"body_{cos}.png", self.M / cid / f"body_{cos}.rgba.png"
            if not (p.exists() and pa.exists()): continue
            h, ha = sha(p), sha(pa); e = cache.get(cid, {}).get(cos)
            if not e or e.get("sha") != h or e.get("rgba_sha") != ha or "mouth_ratio" not in e:      # an entry from before the mouth ratio was kept is measured again
                from . import facefix as ff
                try: dets = ff.detect_kps(cv2.imread(str(p))); al = cv2.imread(str(pa), cv2.IMREAD_UNCHANGED)
                except Exception: continue
                rows = np.nonzero((al[..., 3] > 128).any(1))[0] if (al is not None and al.ndim == 3 and al.shape[2] == 4) else []
                e = {"sha": h, "rgba_sha": ha, "ratio": None, "mouth_ratio": None}
                if not dets: e["why"] = "no face in the full-length master"
                else:
                    f = max(dets, key=lambda d: d["box"][2] - d["box"][0]); k = f["kps"]; eye = float(np.linalg.norm(k[1] - k[0])); mr = float(np.linalg.norm((k[3] + k[4]) / 2 - (k[0] + k[1]) / 2)) / max(1e-6, eye)
                    e["eye_px"] = round(eye, 1)
                    if self.MOUTH_RATIO[0] <= mr <= self.MOUTH_RATIO[1]: e["mouth_ratio"] = round(mr, 4)
                    else: e["why_mouth"] = f"eye line to mouth line {mr:.2f} eye distances is outside {self.MOUTH_RATIO[0]} to {self.MOUTH_RATIO[1]}: not believed"
                    if not len(rows): e["why"] = "no body in the alpha of the cut-out"
                    else:
                        body = int(rows.max() - rows.min() + 1); r = eye / body; e["body_px"] = body
                        if self.FACE_RATIO[0] <= r <= self.FACE_RATIO[1]: e["ratio"] = round(r, 5)
                        else: e["why"] = f"eye distance {r:.4f} of the body height is outside {self.FACE_RATIO[0]} to {self.FACE_RATIO[1]}: not believed"
                cache.setdefault(cid, {})[cos] = e; changed = True
            if e.get("ratio"): got.append(float(e["ratio"]))
            if e.get("mouth_ratio"): mouth.append(float(e["mouth_ratio"]))
        if changed: cp.write_text(json.dumps(cache, indent=1))
        return {"eye_share": float(np.median(got)) if got else None, "mouth_ratio": float(np.median(mouth)) if mouth else None}

    def face_ratio(self, cid, costume=None):
        """The character's own eye distance as a share of their body height (face_shape's "eye_share"). -> float or None"""
        return self.face_shape(cid, costume)["eye_share"]

    def resolve(self, ref):
        """'char:MEERA/night' | 'char:MEERA' (seed) | 'view:MEERA/left' | 'loc:KITCHEN/night' | 'prop:NECKLACE' -> path"""
        kind, _, rest = ref.partition(":")
        a, _, b = rest.partition("/")
        if kind == "char":
            return self.costume(a, b) if b else self.seed(a)
        if kind == "view":
            return self.view(a, b)
        if kind == "loc":
            return self.location(a, b or "master")
        if kind == "prop":
            return self.prop(a)
        raise BibleError(f"unknown bible ref '{ref}'")

    def gallery_images(self, cid):
        if cid in self.chars and not self.reads_face(cid): return []      # no readable face: no gallery entry (18 Nov 2026)
        st = self.state["chars"].get(cid, {})
        imgs = [self.seed(cid)]
        imgs += [self.view(cid, n) for n, v in st.get("views", {}).items() if v.get("gallery")]
        imgs += [self.M / cid / f"costume_{n}.png" for n, v in st.get("costumes", {}).items() if v.get("gallery")]
        return [p for p in imgs if p.exists()]

    def gallery(self, rebuild=False):
        gp = self.D / "gallery.npz"
        if self._g is None or rebuild:
            if gp.exists() and not rebuild:
                self._g = faces.Gallery.load(gp)
            else:
                self._g = faces.Gallery.from_images({c: self.gallery_images(c) for c in self.chars if self.reads_face(c)})      # a character with no readable face is not in it
                self._g.save(gp)
        return self._g

    def fmt(self, cid, text):
        c = self.chars[cid]
        return text.format(who=c["who"], pos=c["pos"], subj=c["subj"], keep=c["keep"])

    # ------------------------------------------------------------ building masters
    def _best_edit(self, refs, prompts, out, score, need, tries, log, sizes=SIZES):
        """Try prompt x size variants (the edit model has no seed), keep the best scoring one that passes `need`."""
        best = None; n = 0
        for size in sizes:
            for pr in prompts:
                if n >= tries:
                    break
                cand = out.with_name(f"{out.stem}.cand{n}.png"); n += 1
                try:
                    imagegen.edit(refs, pr, cand, size=size, log=lambda *_: None, model=self.edit_model)
                except Exception as e:
                    log(f"   edit failed: {e}"); continue
                s, info = score(cand)
                log(f"   cand{n - 1} {size} score {s:.3f} {info}")
                if best is None or s > best[0]:
                    best = (s, cand, info, pr, size)
                if s >= need + 0.08:
                    break
            if n >= tries or (best and best[0] >= need + 0.08):
                break
        for c in out.parent.glob(f"{out.stem}.cand*.png"):
            if best and c == best[1] and best[0] >= need:
                c.replace(out)
            else:
                c.unlink()
        if not best or best[0] < need:
            return None
        return {"score": round(float(best[0]), 3), "info": best[2], "prompt": best[3], "size": best[4]}

    def _best_look(self, refs, prompts, out, ref_sig, tries, log, sizes=SIZES, face_check=False):
        """_best_edit for a master with no readable face (18 Nov 2026): every candidate is judged by LOOK, the clothes
        signature of its cut-out (look_of) against ref_sig (the picture it was edited from); the nearest is kept. It
        stops early once a candidate is within T["costume_dist"] (what the engine calls the same clothes); with no
        ref_sig nothing can be compared and the first candidate made is kept. -> record {"score": 1 - distance or None,
        "judged": "by look", "look_dist", "bar", "info", "prompt", "size", "failed"?, "candidates"} or None (no edit)"""
        best = None; n = 0; rows = []; bar = self.look_bar()
        for size in sizes:
            for pr in prompts:
                if n >= tries: break
                cand = out.with_name(f"{out.stem}.cand{n}.png"); n += 1
                try: imagegen.edit(refs, pr, cand, size=size, log=lambda *_: None, model=self.edit_model)
                except Exception as e:
                    log(f"   edit failed: {e}"); continue
                d = _look_dist(self.look_of(cand), ref_sig); rows.append({"n": n - 1, "size": size, "look_dist": None if d is None else round(d, 3)})
                if face_check:      # a hidden face (18 Nov 2026): a candidate that shows one is never kept
                    shows, why = self.face_showing(cand)
                    if shows: rows[-1]["why"] = why; log(f"   cand{n - 1} {size}: {why}"); continue
                    if shows is None: rows[-1]["face_check"] = why
                log(f"   cand{n - 1} {size} look distance {'not measured' if d is None else f'{d:.3f}'}")
                if best is None or (d if d is not None else 9.0) < best[0]: best = (d if d is not None else 9.0, cand, d, pr, size)
                if ref_sig is None or (d is not None and d <= self.T["costume_dist"]): break
            if n >= tries or (best and (ref_sig is None or (best[2] is not None and best[2] <= self.T["costume_dist"]))): break
        failed = best is None or (ref_sig is not None and (best[2] is None or best[2] > bar))
        for c_ in out.parent.glob(f"{out.stem}.cand*.png"):
            if best and c_ == best[1] and not failed: c_.replace(out)
            else: c_.unlink()
        if best is None: return {"score": None, "judged": "by look", "failed": True, "info": "the face is showing in every candidate", "candidates": rows} if any(r_.get("why") for r_ in rows) else None
        return {"score": None if best[2] is None else round(1.0 - best[2], 3), "judged": "by look", "look_dist": None if best[2] is None else round(best[2], 3), "bar": round(bar, 3),
                "info": "look not measured: the reference has no figure to cut out" if ref_sig is None else f"look distance {best[2]:.3f}" if best[2] is not None else "no figure in the candidates",
                "prompt": best[3], "size": best[4], "candidates": rows, **({"failed": True} if failed else {})}

    BY_EYE_N = 3      # a master no number can judge is made this many times (the first three prompt variants), and the first whole one is kept

    def _first_whole(self, refs, prompts, out, ref_sig, log, size=SIZES[0], face_check=False):
        """The costume master of a character or costume with no readable face (18 Nov 2026): a costume change is a
        change by design, so no look distance can fail it. The first BY_EYE_N prompt variants are made at `size`; the
        first one that is whole (a figure the colour cut-out finds against the backdrop, not cut off at the top of the
        picture) becomes the master; every candidate stays on disk as <out>.cand<N>.png. Judged "by eye"; the look
        distance to the picture it was edited from is kept for information only. -> record, "failed" when none is whole"""
        rows = []; pick = None
        for n, pr in enumerate(prompts[:self.BY_EYE_N]):
            cand = out.with_name(f"{out.stem}.cand{n}.png"); row = {"n": n, "size": size, "file": cand.name}
            try: imagegen.edit(refs, pr, cand, size=size, log=lambda *_: None, model=self.edit_model)
            except Exception as e:
                row["why"] = f"edit failed: {e}"; rows.append(row); log(f"   edit failed: {e}"); continue
            tmp = cand.with_name(cand.stem + ".rgba.tmp.png")
            try:
                cut = compose.cutout_full(cand, tmp); sig = _ref_clothes(tmp)
                if cut["touches"][0]: row["why"] = "the figure is cut off at the top of the picture"
            except Exception as e: sig = None; row["why"] = f"no figure found ({e})"
            finally: tmp.unlink(missing_ok=True)
            if face_check and not row.get("why"):      # a hidden face (18 Nov 2026): a candidate that shows one is not whole
                shows, why = self.face_showing(cand)
                if shows: row["why"] = why
                elif shows is None: row["face_check"] = why
            d_ = _look_dist(sig, ref_sig); row["look_dist"] = None if d_ is None else round(d_, 3); row["whole"] = not row.get("why"); rows.append(row)
            log(f"   {cand.name} {size}: " + (row.get("why") or "whole") + (f" (look distance {d_:.2f}, for information)" if d_ is not None else ""))
            if pick is None and row["whole"]: pick = (n, cand, pr, d_)
        if pick is None:
            return {"score": None, "judged": "by eye", "failed": True, "info": f"none of the {len(rows)} candidates is whole", "candidates": rows}
        shutil.copy(pick[1], out)
        return {"score": None, "judged": "by eye", "look_dist": None if pick[3] is None else round(pick[3], 3), "picked": pick[0], "info": f"candidate {pick[0]}, the first whole one of {len(rows)}: look at it",
                "prompt": pick[2], "size": size, "candidates": rows}

    def build_character(self, cid, log=print, force=False):
        c = self.chars[cid]; d = self.cdir(cid); st = self.state["chars"].setdefault(cid, {"views": {}, "costumes": {}})
        if not self.seed(cid).exists() or force:
            src = self.P / c["seed"]
            if not src.exists():
                raise BibleError(f"{cid}: seed portrait {src} missing")
            shutil.copy(src, self.seed(cid))
        face = self.reads_face(cid); seed_emb = None
        if face:
            f = faces.detect(faces.read(self.seed(cid)))
            if not f:
                raise BibleError(f"{cid}: no face in the seed portrait")
            seed_emb = f[0]["emb"]; st["seed_face_px"] = round(f[0]["w"])
            log(f"[bible] {cid}: seed ok (face {f[0]['w']:.0f}px)")
        else:      # no readable face: the seed needs none, no head-and-shoulders views (they feed the face gallery), no gallery entry (18 Nov 2026)
            log(f"[bible] {cid}: seed ok ({'an animal' if self.kind(cid) == 'animal' else 'no readable face'}: no face views, no gallery entry; masters are judged by eye or by look)")

        def idscore(p):
            fs = faces.detect(faces.read(p))
            if not fs:
                return 0.0, "no face"
            s = float(fs[0]["emb"] @ seed_emb)   # every master is verified against the seed portrait itself
            return s, f"faces={len(fs)} w={fs[0]['w']:.0f}"

        for name, (instr, in_gallery) in (VIEWS.items() if face else ()):
            out = self.view(cid, name)
            if out.exists() and name in st["views"] and not force:
                continue
            base = f"{c['keep']} Same person, {self.fmt(cid, instr)}, {STUDIO}"
            r = self._best_edit([self.seed(cid)], [base + t for t in TWEAKS], out, idscore, self.T["view_id"] if "view_id" in self.T else 0.55, 6, log)
            if r:
                st["views"][name] = dict(r, gallery=in_gallery)
                log(f"[bible] {cid}: view {name} locked at {r['score']:.2f}")
            else:
                st["views"][name] = {"score": 0, "gallery": False, "failed": True}
                log(f"[bible] {cid}: view {name} FAILED identity; left out of the gallery")
            self.save_state()

        for cos, cs in c.get("costumes", {}).items():
            out = d / f"costume_{cos}.png"
            if out.exists() and cos in st["costumes"] and not force:
                continue
            by_look = not self.reads_face(cid, cos)
            if by_look and self.kind(cid) == "animal" and not cs.get("seed"):      # the costume edit below is a portrait of a person ("Same person, now wearing ..."): an animal's look is its seed picture
                raise BibleError(f"{cid}/{cos}: an animal's look is its seed picture: write this costume with \"seed\": true (its \"desc\" says what its coat looks like). A costume made by an edit is a person's portrait prompt")
            if cs.get("seed"):   # the seed portrait already wears it
                imagegen.fit(self.seed(cid), out, 1280, 720)
                r = {"score": 1.0, "info": "seed", "prompt": None, "size": "1280x720"}
                if by_look: r = dict(r, score=None, judged="by eye", info="seed (no readable face: the seed itself)")
            elif by_look:      # 18 Nov 2026: a costume change is a change by design, no look distance can fail it: three candidates, the first whole one, by eye
                log(f"[bible] {cid}/{cos}: no readable face and not \"seed\": true: allowed, built by the edit from the seed, judged BY EYE (the first whole one of {self.BY_EYE_N} candidates; the others stay as costume_{cos}.cand<N>.png). "
                    "Give the costume \"seed\": true when the seed already shows it")
                hid = self.hidden(cid, cos); hs = f" {hid}" if hid else ""      # what hides the face, as a sentence of its own (a person; 18 Nov 2026)
                base = (f"{c['keep']} Same person, now wearing {cs['desc']}.{hs} {cs.get('pose', 'Waist-up portrait, standing, facing the camera, arms relaxed')}, {STUDIO}")      # a hidden face: no "neutral calm expression, mouth closed", those words ask the edit for a face (18 Nov 2026)
                r = self._first_whole([self.seed(cid)], [base + t for t in TWEAKS], out, self.look_of(self.seed(cid)), log, face_check=self.hides_person_face(cid, cos))
            else:
                base = (f"{c['keep']} Same person, now wearing {cs['desc']}. {cs.get('pose', 'Waist-up portrait, standing, facing the camera, arms relaxed, neutral calm expression, mouth closed')}, {STUDIO}")
                r = self._best_edit([self.seed(cid)], [base + t for t in TWEAKS], out, idscore, self.T["still_id"], 8, log)
            if by_look:
                st["costumes"][cos] = dict(r or {"score": None, "judged": "by eye", "failed": True}, gallery=False, torso=None, desc=cs["desc"])
                log(f"[bible] {cid}: costume {cos} " + ("FAILED identity: " + (r or {}).get("info", "no edit came back") if st["costumes"][cos].get("failed") else f"made, judged by eye ({r['info']}): look at it on the sheet"))
            elif not r:
                st["costumes"][cos] = {"score": 0, "failed": True}
                log(f"[bible] {cid}: costume {cos} FAILED identity")
            else:
                im = faces.read(out); fs = faces.detect(im)
                st["costumes"][cos] = dict(r, gallery=True, torso=continuity.torso_sig(im, fs[0]["box"]) if fs else None, desc=cs["desc"])
                log(f"[bible] {cid}: costume {cos} locked at {r['score']:.2f}")
            self.save_state()

    KEY = ("Keep the person exactly the same: same face, hair, clothes, jewellery, pose and framing. Replace the entire background "
           "with a plain flat medium grey studio backdrop, completely empty, evenly lit, nothing else in the image. Soft even frontal light on the person.")

    def key(self, cid, costume):
        """Cut-out (BGRA) of the character in a costume, used to composite onto location plates."""
        p = self.M / cid / f"key_{costume}.rgba.png"
        if not p.exists():
            raise BibleError(f"no key cut-out for {cid}/{costume}; build the bible first")
        return p

    # ------------------------------------------------------------ full-length masters
    BODY = {"front": "standing upright and relaxed, facing the camera, arms hanging loosely at the sides, feet a little apart, neutral calm expression, mouth closed",
            # The back is an edit of the front, and the costume words describe the front (a buttoned shirt): the edit drew a placket
            # and a chest pocket down the back (18 Nov 2026: ISHAAN night, NAINA day and night). Said positively, naming nothing
            # that is not wanted (in this model naming a thing draws it).
            "back": "standing upright and relaxed, seen from directly behind with the back to the camera, the face not visible at all, arms hanging loosely at the sides, feet a little apart. "
                    "From behind only the back of the clothes shows: one smooth, unbroken panel of the same cloth and the same pattern from the neck down to the hem, with nothing fastened or stitched onto it"}
    BODY_SIZES = ["768x1344", "720x1280", "832x1472"]
    # An animal (18 Nov 2026): no human words. Three views, the third side-on (how an animal is mostly seen), file
    # body_<costume>_side.png; the side is drawn on a landscape picture.
    ANIMAL_BODY = {"front": "standing on all four legs, seen from the front, facing the camera, calm and still",
                   "back": "standing on all four legs, seen from directly behind, its back and tail toward the camera",
                   "side": "standing on all four legs, seen side-on, facing the left of the picture, the whole body from nose to tail"}
    SIDE_SIZES = ["1344x768", "1280x720", "1472x832"]
    SFX = {"front": "", "back": "_back", "side": "_side"}      # file name of a full-length view: body_<costume><SFX>.png

    def body_views(self, cid):
        """The full-length views a character has: front and back; an animal also side."""
        return ("front", "back", "side") if self.kind(cid) == "animal" else ("front", "back")

    def body(self, cid, costume, back=False, side=False):
        """Full-length cut-out (BGRA) of the character in a costume, front or back (or side, an animal's), or None when it has not been made."""
        p = self.M / cid / f"body_{costume}{'_side' if side else '_back' if back else ''}.rgba.png"
        return p if p.exists() else None

    def build_bodies(self, cid, log=print, force=False, costumes=None, facefix=True, views=None):
        """Full-length standing masters, front and back, for every costume: what a whole person is placed from when a
        shot shows more than head and shoulders. The front is an edit of the costume's key master; the back is an edit
        of that front (so the clothes stay the same). Extending a head-and-shoulders master to full length makes the
        edit model redraw the face (measured 17 Nov 2026: 0.04 to 0.35 against the seed), so the master face is put
        back onto every front candidate (face swap from the gallery, detail carried over) before it is judged, and it
        is judged by two networks: the gallery's own and an independent one. Every candidate is kept on disk as
        body_<costume>[_back].cand<N>.png so a person can see what was rejected. They do not go into the identity
        gallery. Each costume must say what is worn below the waist: "legs" in bible.json.
        views: None for both, or some of ("front", "back"). With force and views=("back",) only the back is made again,
        from the same front as always (the pending one if one is waiting, else the master); the front master, its
        cut-out, its pending files and its records are not touched, so the lock's front stays as it is.
        No readable face (18 Nov 2026: "face": false on the character or the costume, or "kind": "animal"): the same
        edits; the FRONT is judged BY EYE (18 Nov 2026: the first BY_EYE_N candidates, the first whole one kept, the
        look distance to the key for information only, "neutral calm expression, mouth closed" left out of its words),
        the back and side BY LOOK against the front (look_of: the clothes signature of the cut-outs; the nearest is
        kept, over look_bar() it failed); no face swap, no face score, the back view's face rejection does not apply. An animal has no human words in
        its prompts (ANIMAL_BODY, "It looks like this: ..."), needs no "legs", and gets a third view, "side"
        (body_<costume>_side.png, an edit of the front, facing the left of the picture)."""
        allowed = self.body_views(cid); animal = self.kind(cid) == "animal"
        views = allowed if views is None else tuple(views)
        if not views or any(v_ not in allowed for v_ in views):
            raise BibleError(f"views must be some of {' and '.join(allowed) if len(allowed) == 2 else ', '.join(allowed[:-1]) + ' and ' + allowed[-1]}, not {list(views)}")
        c = self.chars[cid]; st = self.state["chars"].setdefault(cid, {"views": {}, "costumes": {}}); bodies = st.setdefault("bodies_pending", {})
        face_any = any(self.reads_face(cid, cos) for cos in c.get("costumes", {}) if not costumes or cos in costumes)      # nothing here needs the face network unless a costume being built shows a face
        seed_emb = faces.detect(faces.read(self.seed(cid)))[0]["emb"] if face_any else None; style = self.spec.get("style", ""); need = self.T.get("body_id", 0.42)
        pend = self.D / "pending" / cid; pend.mkdir(parents=True, exist_ok=True)      # NOT under masters/: an unapproved picture must never touch the lock
        ff = gal = gmean = None
        if facefix and face_any:
            try:
                from . import facefix as ff
                gal = self.gallery(); gmean = ff.glint_gallery(self.gallery_images(cid)) if (cfg.FACEFIX / "glintr100.onnx").exists() else None
            except Exception as e:
                log(f"[bible] {cid}: the face swap is not available ({type(e).__name__}: {e}); candidates are judged as the edit made them"); ff = None
        for cos, cs in c.get("costumes", {}).items():
            if costumes and cos not in costumes: continue
            if st.get("costumes", {}).get(cos, {}).get("failed"): continue
            kp = self.M / cid / f"key_{cos}.png"; by_look = not self.reads_face(cid, cos)
            if not kp.exists():
                raise BibleError(f"{cid}/{cos}: no key master yet (bible build first)")
            if not cs.get("legs") and not animal:
                raise BibleError(f"{cid}/{cos}: the costume says nothing below the waist. Add \"legs\" to it in bible/bible.json, for example \"legs\": \"dark blue jeans and brown leather sandals\" (what is worn on the legs and the feet)")
            worn = cs["desc"] if animal else f"{cs['desc']}, {cs['legs']}"
            neck = "" if animal or any(w_ in worn.lower() for w_ in ("necklace", "chain", "pendant", "mangalsutra", "scarf", "dupatta", "tie")) else " Nothing is worn at the neck: no necklace, no chain, no pendant, bare neck."
            never = " ".join(x for x in (self.spec.get("never"), c.get("never"), cs.get("never")) if x)      # film, character or costume wide "never" text
            rec = bodies.setdefault(cos, {})
            seed_side = animal and self.seed_view(cid) == "side"; hidp = self.hides_person_face(cid, cos)
            for view in (("side", "front", "back") if seed_side else allowed):      # "seed_view": "side": the side first, it is the seed (18 Nov 2026)
                if view not in views: continue
                out = pend / f"body_{cos}{self.SFX[view]}.png"; rgba = out.with_suffix(".rgba.png"); live = self.M / cid / out.name
                if not force and (live.exists() or (out.exists() and rgba.exists() and rec.get(view) and not rec[view].get("failed"))):
                    continue      # already accepted, or already waiting for a person
                if seed_side and view == "side":      # the seed IS the side view: cut out, no edit (round 3: six side edits from the front all came back as chest close-ups)
                    try:
                        shutil.copy(self.seed(cid), out); cut = compose.cutout_full(out, rgba)
                        rec[view] = {"score": None, "judged": "seed", "from": "seed.png", "box": cut["box"], "frame": cut["size"], "size": f"{cut['size'][0]}x{cut['size'][1]}", "candidates": []}
                        log(f"[bible] {cid}: full-length side for {cos} is the seed, cut out (no edit) in bible/pending/{cid}/ : look at it, then bible accept-bodies {cid} --costume {cos}")
                    except Exception as e:
                        rec[view] = {"failed": True, "judged": "seed", "why": f"the seed could not be cut out ({e})"}; out.unlink(missing_ok=True); rgba.unlink(missing_ok=True)
                        log(f"[bible] {cid}: full-length side for {cos} FAILED: the seed could not be cut out ({e})")
                    self.save_state(); continue
                sidep = out.with_name(f"body_{cos}_side.png"); sidep = sidep if sidep.exists() else self.M / cid / f"body_{cos}_side.png"
                src = (sidep if seed_side else kp) if view == "front" else (out.with_name(f"body_{cos}.png") if out.with_name(f"body_{cos}.png").exists() else self.M / cid / f"body_{cos}.png")
                if not src.exists():
                    rec[view] = {"failed": True, "why": "the side body (the seed) failed, so there is nothing to turn round" if view == "front" else "the front body failed, so there is nothing to turn round"}; continue
                for old in out.parent.glob(f"{out.stem}.cand*.png"): old.unlink()
                if animal:      # no human words (18 Nov 2026)
                    keep = c["keep"] if view == "front" else f"Keep {c['pos']} exact same coat, markings, build and size."
                    base = (f"{keep} The same {c['who'].replace('the ', '')}, the same look. Show {c['pos']} whole body, {self.ANIMAL_BODY[view]}. {c['subj'].capitalize()} looks like this: {worn}.{(' ' + never) if never else ''} "
                            f"The whole animal is inside the picture, with empty space all round it. "
                            f"Plain flat medium grey studio backdrop, completely empty, evenly lit, soft even light, no furniture, no horizon line. Photorealistic photograph. {style}")
                else:
                    keep = c["keep"] if view == "front" else f"Keep {c['pos']} exact same hair, build, skin tone and clothes."
                    phrase = self.BODY[view].replace(", neutral calm expression, mouth closed", "") if (by_look and view == "front") else self.BODY[view]      # 18 Nov 2026: those words ask the edit for a face
                    hs = f" {self.hidden(cid, cos)}" if (hidp and view == "front") else ""      # what hides the face, a sentence of its own (the back needs none; 18 Nov 2026)
                    base = (f"{keep} The same {c['who'].replace('the ', '')}, the same clothes. Show {c['pos']} whole body, full length, {phrase}. Wearing {worn}.{hs}{neck} {never} "
                            f"The whole figure from the top of the hair to the soles of the feet is inside the picture, with empty space above the head and below the feet. "
                            f"Plain flat medium grey studio backdrop, completely empty, evenly lit, soft even light, no furniture, no horizon line. Photorealistic full-length photograph. {style}")
                # by look: the cut-out of the picture this view is edited from (the key's for the front, the front body's for the back and the side)
                # By eye (18 Nov 2026): the FRONT of someone with no readable face is edited from the waist-up key, and the key against its own
                # front reads 0.54 to 0.88, against someone else's 0.73 to 0.97: no number can judge it. The first BY_EYE_N candidates are made, the
                # first whole one is kept (the structural checks below), the look distance is information only. Back and side are judged by look
                # against the front: full length against full length (a right one 0.05 to 0.40).
                by_eye = by_look and view == "front"; lim = self.BY_EYE_N if by_eye else 6
                ref_sig = (self.look_of(self.M / cid / f"key_{cos}.rgba.png") if (view == "front" and not seed_side) else self.look_of(src.with_suffix(".rgba.png"))) if by_look else None
                need_v = 1.0 if by_eye else (1.0 - self.look_bar()) if by_look else need if view == "front" else 0.9; best = None; rows = []; n = 0
                stop_v = 9.0 if by_eye else (1.0 - self.T["costume_dist"]) if by_look else need_v + 0.08      # by look: stop once a candidate wears the same clothes by the engine's own costume bar; by eye: all of them are made
                for size in (self.SIDE_SIZES if view == "side" else self.BODY_SIZES):
                    for tw in TWEAKS[:2]:
                        if n >= lim or (best and best[0] >= stop_v): break
                        cand = out.with_name(f"{out.stem}.cand{n}.png"); n += 1
                        try: imagegen.edit([src], base + tw, cand, size=size, log=lambda *_: None, model=self.edit_model)
                        except Exception as e:
                            log(f"   edit failed: {e}"); continue
                        row = {"n": n - 1, "size": size, "file": cand.name}; im = faces.read(cand); sig = None
                        try:
                            cut = compose.cutout_full(cand, cand.with_suffix(".rgba.tmp.png"))
                            if by_look: from .stage import ref_clothes; sig = ref_clothes(cand.with_suffix(".rgba.tmp.png"))
                        except Exception as e: cut = None; row["why"] = f"no figure found ({e})"
                        finally: cand.with_suffix(".rgba.tmp.png").unlink(missing_ok=True)
                        s_ = 0.0
                        if cut and animal:      # any shape: only that nothing is cut off (the side view from nose to tail as well)
                            x0, y0, x1, y1 = cut["box"]; W_, H_ = cut["size"]; row["fills"] = [round((x1 - x0) / W_, 2), round((y1 - y0) / H_, 2)]
                            if any(cut["touches"][:4] if view == "side" else cut["touches"][:2]): s_ = 0.05; row["why"] = "the animal is cut off by the edge of the picture"
                        elif cut:
                            x0, y0, x1, y1 = cut["box"]; W_, H_ = cut["size"]; tall = (y1 - y0) / H_; ratio = (y1 - y0) / max(1, x1 - x0); row["full_length"] = round(tall, 2)
                            if cut["touches"][0] or cut["touches"][1]: s_ = 0.05; row["why"] = "the head or the feet are cut off by the edge"
                            elif tall < 0.6 or not 1.8 <= ratio <= 5.5: s_ = 0.1; row["why"] = f"not a full-length standing figure (fills {tall:.0%} of the height, {ratio:.1f} times as tall as wide)"
                            elif by_look:      # a hidden face (18 Nov 2026): the one place the face network looks at this person: a face found means the edit uncovered it
                                if hidp:
                                    shows, why_ = self.face_showing(cand)
                                    if shows: s_ = 0.2; row["why"] = why_
                                    elif shows is None: row["face_check"] = why_
                            elif view == "back":
                                fs = faces.detect(im); shows = bool(fs and fs[0]["w"] > 0.02 * W_ and fs[0]["det"] > 0.6); s_ = 0.2 if shows else 1.0
                                if shows: row["why"] = "a face is visible in the back view"
                            else:
                                fs = faces.detect(im); row["as_made"] = round(float(fs[0]["emb"] @ seed_emb), 3) if fs else None
                                if ff is not None and fs:      # the master face back on, then judged
                                    fixed, done = ff.fix_image(im, gal, cid, "hyperswap", 0.8)
                                    if done: cv2.imwrite(str(cand), fixed); im = fixed; fs = faces.detect(im); row["face_swapped"] = True
                                if not fs: s_ = 0.15; row["why"] = "no face found"
                                else:
                                    a_ = float(fs[0]["emb"] @ seed_emb); g2 = ff.glint_image(im, gmean) if (ff is not None and gmean is not None) else None
                                    row["identity"] = round(a_, 3); row["second_scorer"] = None if g2 is None else round(g2, 3); row["face_px"] = round(fs[0]["w"]); s_ = a_ if g2 is None else min(a_, g2)
                                    if s_ < need_v: row["why"] = f"identity {a_:.2f}" + (f" / second scorer {g2:.2f}" if g2 is not None else "") + f" under {need_v}"
                        if by_look and cut and not row.get("why"):      # judged by look: 1 - the clothes distance to the picture it was edited from
                            d_ = _look_dist(sig, ref_sig); row["look_dist"] = None if d_ is None else round(d_, 3)
                            if by_eye: s_ = 1.0; row["whole"] = True      # whole: kept if it is the first; the distance is information only
                            elif d_ is None: s_ = 0.1; row["why"] = "the look could not be measured (no figure in the cut-out of the candidate or of the reference)"
                            else:
                                s_ = 1.0 - d_
                                if s_ < need_v: row["why"] = f"look distance {d_:.2f} over {self.look_bar():.2f}"
                        row["score"] = round(s_, 3); rows.append(row)
                        log(f"   {cand.name} {size}: {s_:.2f} " + (row.get("why") or "ok") + (f" (as the edit made it: {row['as_made']})" if row.get("as_made") is not None else ""))
                        if best is None or s_ > best[0]: best = (s_, cand, base + tw, size)
                    if n >= lim or (best and best[0] >= stop_v): break
                d_best = next((r_.get("look_dist") for r_ in rows if r_["file"] == best[1].name), None) if best else None
                look_rec = ({"judged": "by eye", "look_dist": d_best, "look_dist_is": "information only: the waist-up key against a full-length body cannot tell right from wrong"} if by_eye else
                            {"judged": "by look", "look_dist": d_best, "bar": round(self.look_bar(), 3)} if by_look else {})
                if best and best[0] >= need_v:
                    shutil.copy(best[1], out); cut = compose.cutout_full(out, rgba)
                    rec[view] = {"score": round(best[0], 3), "prompt": best[2], "size": best[3], "box": cut["box"], "frame": cut["size"], "from": best[1].name, "candidates": rows,
                                 **({"face": "the master face swapped back on (hyperswap, detail 0.8), judged by two networks"} if view == "front" and ff is not None and not by_look else {}), **look_rec}
                    log(f"[bible] {cid}: full-length {view} for {cos} ready ({best[0]:.2f}" + (", the first whole one of " + str(len(rows)) + ": judged BY EYE, the others stay for --pick" if by_eye else ", judged by look: no readable face" if by_look else "") + f") in bible/pending/{cid}/ : it is NOT a master yet. After a person has looked " + ("(who it is, its whole look, cut-off parts)" if by_look else "(face, neck, hands, shoes)") + f": bible accept-bodies {cid} --costume {cos}")
                else:
                    rec[view] = {"failed": True, "score": round(best[0], 3) if best else 0, "candidates": rows, **look_rec}; out.unlink(missing_ok=True); rgba.unlink(missing_ok=True)
                    log(f"[bible] {cid}: full-length {view} for {cos} FAILED (best {best[0] if best else 0:.2f}, needs {'a whole one' if by_eye else need_v}); the candidates are kept in bible/pending/{cid}/ as {out.stem}.cand<N>.png. Until there is one, a staged still uses the nearest master this person has and says so (a blocking still pastes a grey dummy). "
                        f"A person who looks at them and sees {c['who']} may accept one by eye: bible accept-bodies {cid} --costume {cos} --pick N{' --view ' + view if view != 'front' else ''} --by NAME"
                        + (f"; or the film may set its own bar in bible.json, \"thresholds\": {{\"body_id\": ...}} (now {need_v})" if view == "front" and not by_look else ""))
                self.save_state()

    def accept_bodies(self, cid, costumes=None, log=print, pick=None, view="front", by=None):
        """A person has approved the pending full-length pictures: they become masters (bible/masters/<CHAR>/body_*.png
        and cut-outs). The bible lock must be renewed afterwards, like after any new master. pick: accept candidate N of
        a build instead (pick_body), by eye. -> what was accepted"""
        if pick is not None: return self.pick_body(cid, (costumes or [None])[0] if costumes and len(costumes) == 1 else None, int(pick), view or "front", by, log)
        st = self.state["chars"].setdefault(cid, {"views": {}, "costumes": {}}); pend = self.D / "pending" / cid; done = []
        for cos, views in list(st.get("bodies_pending", {}).items()):
            if costumes and cos not in costumes: continue
            for view, rec in list(views.items()):
                name = f"body_{cos}{self.SFX.get(view, '')}.png"; src = pend / name; rg = src.with_suffix(".rgba.png")
                if rec.get("failed") or not src.exists() or not rg.exists(): continue
                shutil.move(str(src), str(self.M / cid / name)); shutil.move(str(rg), str(self.M / cid / rg.name))
                st.setdefault("bodies", {}).setdefault(cos, {})[view] = rec; views.pop(view); done.append(f"{cos} {view}")
            if not views: st["bodies_pending"].pop(cos, None)
        self.save_state(); log(f"[bible] {cid}: accepted as masters: {done or 'nothing was waiting'}" + ("; now renew the lock: bible lock --by NAME" if done else "")); return done

    def pick_body(self, cid, cos, n, view, by, log=print):
        """A person accepts candidate n of a full-length build by eye (bible/pending/<CHAR>/body_<cos>[_back].cand<n>.png),
        also when the build failed its score: MAAJI's front body (munh, 18 Nov 2026) failed at 0.38 against 0.42 and is
        recognisably herself. The candidate gets the same cut-out an accepted body gets and becomes the master; the state
        says it was picked by eye, by whom, with its scores. The lock is not touched: renew it (bible lock --by NAME).
        -> what was accepted"""
        if not by: raise BibleError("accept-bodies --pick needs --by NAME: who looked at the candidate and accepts it")
        if not cos: raise BibleError("accept-bodies --pick needs exactly one --costume")
        if view not in self.body_views(cid): raise BibleError(f"--view is {' or '.join(self.body_views(cid)) if len(self.body_views(cid)) == 2 else 'front, back or side'}, not {view!r}")
        st = self.state["chars"].setdefault(cid, {"views": {}, "costumes": {}}); pend = self.D / "pending" / cid; name = f"body_{cos}{self.SFX[view]}"
        cand = pend / f"{name}.cand{n}.png"
        if not cand.exists():
            have = sorted(p_.name for p_ in pend.glob(f"{name}.cand*.png")); raise BibleError(f"{cid}: there is no {cand.name} in bible/pending/{cid}/" + (f" (there are {', '.join(have)})" if have else " (no candidates of this build are on disk: run bible bodies first)"))
        rec = st.get("bodies_pending", {}).get(cos, {}).get(view) or {}; row = next((r_ for r_ in rec.get("candidates", []) if r_.get("n") == n), {})
        out = pend / f"{name}.png"; rgba = out.with_suffix(".rgba.png"); shutil.copy(cand, out); cut = compose.cutout_full(out, rgba)      # the cut-out step every accepted body gets (build_bodies)
        need = self.T.get("body_id", 0.42) if view == "front" else 0.9
        if rec.get("judged") == "by look": need = round(1.0 - self.look_bar(), 3)      # no readable face: the bar of the look (18 Nov 2026)
        if rec.get("judged") == "by eye": need = "by eye"      # no number judges it (18 Nov 2026)
        new = {"score": row.get("score"), "size": row.get("size"), "box": cut["box"], "frame": cut["size"], "from": cand.name, "candidates": rec.get("candidates", []),
               "picked_by_eye": {"by": by, "candidate": n, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "score": row.get("score"), "identity": row.get("identity"), "second_scorer": row.get("second_scorer"), "bar": need,
                                 "build_failed": bool(rec.get("failed")), **({"cut_touches": cut["touches"]} if any(cut["touches"][:2]) else {}), **({"look_dist": row.get("look_dist")} if rec.get("judged") in ("by look", "by eye") else {})},
               **({k_: rec[k_] for k_ in ("judged", "bar") if k_ in rec} if rec.get("judged") in ("by look", "by eye") else {})}
        shutil.move(str(out), str(self.M / cid / out.name)); shutil.move(str(rgba), str(self.M / cid / rgba.name))
        st.setdefault("bodies", {}).setdefault(cos, {})[view] = new; pv = st.get("bodies_pending", {}).get(cos)
        if pv is not None:
            pv.pop(view, None)
            if not pv: st["bodies_pending"].pop(cos, None)
        self.save_state()
        log(f"[bible] {cid}: {cand.name} accepted by eye by {by} as the {view} full-length master for {cos} (score {row.get('score')}, the bar is {need}); now renew the lock: bible lock --by NAME")
        return [f"{cos} {view} (candidate {n}, by eye)"]

    def recut_bodies(self, cid, log=print):
        """Make the cut-outs of the accepted full-length masters again from their pictures (after the cut-out itself
        was improved). The pictures do not change, the .rgba.png files do, so the lock must be renewed. -> what was recut"""
        done = []
        for pth in sorted((self.M / cid).glob("body_*.png")):
            if pth.name.endswith(".rgba.png") or ".cand" in pth.name: continue
            cut = compose.cutout_full(pth, pth.with_suffix(".rgba.png")); done.append(pth.name)
            for cos, views in self.state["chars"].get(cid, {}).get("bodies", {}).items():
                for view, rec in views.items():
                    if pth.name == f"body_{cos}{self.SFX.get(view, '')}.png": rec["box"] = cut["box"]; rec["frame"] = cut["size"]
        self.save_state(); log(f"[bible] {cid}: cut-outs made again for {done or 'nothing'}" + ("; look at them on the sheet, then renew the lock" if done else "")); return done

    KEY_ANIMAL = ("Keep the animal exactly the same: same coat, markings, build, pose and framing. Replace the entire background "
                  "with a plain flat medium grey studio backdrop, completely empty, evenly lit, nothing else in the image. Soft even frontal light on the animal.")

    def build_keys(self, cid, log=print, force=False):
        st = self.state["chars"][cid]; g = None
        seed_emb = faces.detect(faces.read(self.seed(cid)))[0]["emb"] if any(self.reads_face(cid, cos) for cos, v in st.get("costumes", {}).items() if not v.get("failed")) else None
        for cos, v in st.get("costumes", {}).items():
            if v.get("failed"):
                continue
            kp = self.M / cid / f"key_{cos}.png"; rp = self.M / cid / f"key_{cos}.rgba.png"
            if kp.exists() and rp.exists() and v.get("key") and not force:
                continue
            if not self.reads_face(cid, cos):      # no readable face (18 Nov 2026): judged by look against the costume master, cut out by colour (compose.cutout needs a face)
                # a hidden face (18 Nov 2026): "Keep the person exactly the same: same face, ..." asked the edit for the face; the character's own keep
                # text takes its place, then what hides the face, then the backdrop words unchanged
                kpr = self.KEY_ANIMAL if self.kind(cid) == "animal" else f"{self.chars[cid]['keep']} {self.hidden(cid, cos)} {self.KEY[self.KEY.index('Replace the entire'):]}"
                r = self._best_look([self.M / cid / f"costume_{cos}.png"], [kpr], kp, self.look_of(self.M / cid / f"costume_{cos}.png"), 2, log, sizes=("1280x720", "1088x608"), face_check=self.hides_person_face(cid, cos))
                if r is None or r.get("failed"):
                    v["key"] = {"score": (r or {}).get("score"), "judged": "by look", "look_dist": (r or {}).get("look_dist"), "failed": True}; kp.unlink(missing_ok=True)
                    log(f"[bible] {cid}: key master for {cos} FAILED by look ({(r or {}).get('info', 'no edit came back')}, bar {self.look_bar():.2f})")
                else:
                    compose.cutout_full(kp, rp); v["key"] = {"score": r["score"], "judged": "by look", "look_dist": r["look_dist"]}
                    log(f"[bible] {cid}: key cut-out for {cos} ready, judged by look ({r['info']}): look at it on the sheet")
                self.save_state(); continue
            best = None
            for size in ("1280x720", "1088x608"):
                cand = kp.with_name(f"key_{cos}.cand.png")
                imagegen.edit([self.M / cid / f"costume_{cos}.png"], self.KEY, cand, size=size, log=lambda *_: None, model=self.edit_model)
                fs = faces.detect(faces.read(cand)); s_ = float(fs[0]["emb"] @ seed_emb) if fs else 0.0
                if best is None or s_ > best[0]:
                    best = (s_, size); cand.replace(kp)
                else:
                    cand.unlink()
                if s_ >= self.T["still_id"]:
                    break
            if best[0] < self.T["still_id"]:
                v["key"] = {"score": round(best[0], 3), "failed": True}; kp.unlink(missing_ok=True)
                log(f"[bible] {cid}: key master for {cos} FAILED identity ({best[0]:.2f})")
            else:
                compose.cutout(kp, rp); v["key"] = {"score": round(best[0], 3)}
                log(f"[bible] {cid}: key cut-out for {cos} ready ({best[0]:.2f})")
            self.save_state()

    def build_locations(self, log=print, force=False):
        for lid, l in self.spec.get("locations", {}).items():
            d = self.M / "_loc" / lid; d.mkdir(parents=True, exist_ok=True); st = self.state["locs"].setdefault(lid, {})
            m = d / "master.png"
            if not m.exists() or force:
                src = self.P / l["seed"]
                if not src.exists():
                    raise BibleError(f"location {lid}: seed plate {src} missing")
                imagegen.fit(src, m)
            st["master"] = {"sig": continuity.background_sig(faces.read(m))}
            for var, vs in l.get("variants", {}).items():
                out = d / f"{var}.png"
                if out.exists() and var in st and not force:
                    continue
                base = self.location(lid, vs.get("from", "master"))
                if vs.get("grade"):      # another time of day by plain image maths: nothing in the room can move or be added
                    from . import grade as grade_
                    grade_.apply(base, out, vs["grade"]); st[var] = {"sig": continuity.background_sig(faces.read(out)), "grade": vs["grade"], "from": vs.get("from", "master")}
                    log(f"[bible] location {lid}/{var} made as a grade of {vs.get('from', 'master')} ({vs['grade']})")
                else:
                    imagegen.edit([base], vs["prompt"], out, log=lambda *_: None, model=self.edit_model)
                    st[var] = {"sig": continuity.background_sig(faces.read(out)), "prompt": vs["prompt"], "from": vs.get("from", "master")}
                    log(f"[bible] location {lid}/{var} made as an edit of {vs.get('from', 'master')}")
            self.save_state()

    def build_props(self, log=print, force=False):
        for pid, p in self.spec.get("props", {}).items():
            d = self.M / "_prop"; d.mkdir(parents=True, exist_ok=True); out = d / f"{pid}.png"
            if out.exists() and not force:
                continue
            if p.get("seed"):
                imagegen.fit(self.P / p["seed"], out)
            elif p.get("from"):
                imagegen.edit([self.resolve(p["from"])], p["prompt"], out, log=lambda *_: None, model=self.edit_model)
            else:
                continue  # described in words only
            self.state["props"][pid] = {"desc": p["desc"]}
            log(f"[bible] prop {pid} master ready")
        self.save_state()

    def build(self, only=None, log=print, force=False):
        for cid in self.chars:
            if only and cid not in only:
                continue
            self.build_character(cid, log, force)
            self.build_keys(cid, log, force)
        if not only:
            self.build_locations(log, force); self.build_props(log, force)
        g = self.gallery(rebuild=True)
        cross = g.cross()
        self.state["impostor_max"] = {a: round(max(r.values()), 3) if r else 0 for a, r in cross.items()}
        self.save_state()
        log("[bible] gallery: " + ", ".join(f"{c}={len(v)} views" for c, v in g.views.items()))
        log("[bible] closest look-alikes: " + ", ".join(f"{a}:{max(r, key=r.get)}={max(r.values()):.2f}" for a, r in cross.items() if r))

    # ------------------------------------------------------------ lock
    def master_files(self):
        return sorted(p for p in self.M.rglob("*.png") if ".cand" not in p.name) + [self.D / "gallery.npz"]

    def lock(self, by):
        files = {str(p.relative_to(self.D)): sha(p) for p in self.master_files() if p.exists()}
        failed = [f"{c}/{k}" for c, s in self.state["chars"].items() for grp in ("views", "costumes") for k, v in s.get(grp, {}).items() if v.get("failed") and grp == "costumes"]
        if failed:
            raise BibleError(f"cannot lock: costume masters failed identity: {failed}")
        lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "locked_by": by, "approved_by": None, "files": files}
        (self.D / "bible.lock.json").write_text(json.dumps(lock, indent=1))
        return lock

    def approve(self, by):
        self.verify()
        lp = self.D / "bible.lock.json"; lock = json.loads(lp.read_text())
        lock["approved_by"] = by; lock["approved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        lp.write_text(json.dumps(lock, indent=1)); return lock

    def verify(self, need_approval=False):
        lp = self.D / "bible.lock.json"
        if not lp.exists():
            raise BibleError("bible is not locked: run `bible lock` after reviewing the sheets")
        lock = json.loads(lp.read_text())
        for rel, h in lock["files"].items():
            p = self.D / rel
            if not p.exists():
                raise BibleError(f"locked master missing: {rel}")
            if sha(p) != h:
                raise BibleError(f"locked master changed after the lock: {rel}")
        extra = [str(p.relative_to(self.D)) for p in self.master_files() if str(p.relative_to(self.D)) not in lock["files"]]
        if extra:
            raise BibleError(f"masters added after the lock (re-lock to accept): {extra}")
        if need_approval and not lock.get("approved_by"):
            raise BibleError("bible is locked but not yet approved by a person")
        return lock

    # ------------------------------------------------------------ reference sheets
    def sheets(self, log=print):
        from PIL import Image, ImageDraw, ImageFont
        out = self.D / "sheets"; out.mkdir(exist_ok=True)

        def font(n):
            for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
                try:
                    return ImageFont.truetype(f, n)
                except Exception:
                    pass
            return ImageFont.load_default()

        def tile(path, w, h, label, sub="", whole=False):
            im = Image.open(path).convert("RGB")
            if whole:      # a full-length body: the WHOLE figure, fitted above the label bar on the sheet's background (18 Nov 2026: a crop showed a chest or a back)
                r = min(w / im.width, (h - 30) / im.height); im = im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.LANCZOS)
                bg = Image.new("RGB", (w, h), (18, 18, 20)); bg.paste(im, ((w - im.width) // 2, (h - 30 - im.height) // 2)); im = bg
            else:
                r = max(w / im.width, h / im.height)
                im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
                x, y = (im.width - w) // 2, (im.height - h) // 2; im = im.crop((x, y, x + w, y + h))
            d = ImageDraw.Draw(im); d.rectangle((0, h - 30, w, h), fill=(0, 0, 0))
            d.text((8, h - 26), label, fill=(255, 220, 90), font=font(18))
            if sub:
                d.text((w - 8 - d.textlength(sub, font=font(16)), h - 25), sub, fill=(170, 230, 170), font=font(16))
            return im

        made = []
        for cid, c in self.chars.items():
            st = self.state["chars"].get(cid, {})
            if not self.seed(cid).exists():
                continue
            # judged by look (no readable face, 18 Nov 2026): the label says so and the score is the look distance, so a person checks it by eye
            # judged by eye (18 Nov 2026): no number judged it; the look distance is shown for information ("info")
            sc = lambda v: "seed" if v.get("judged") == "seed" else ("seed" if str(v.get("info", "")).startswith("seed") else f"info {v['look_dist']:.2f}" if v.get("look_dist") is not None else "") if v.get("judged") == "by eye" else f"look {v['look_dist']:.2f}" if v.get("judged") == "by look" and v.get("look_dist") is not None else "look ?" if v.get("judged") == "by look" else f"{v.get('score', 0):.2f}"
            lk = lambda v: "  BY LOOK" if v.get("judged") == "by look" else "  BY EYE: look at it" if v.get("judged") == "by eye" else ""
            faces_row = [("seed (locked face)" if self.reads_face(cid) else "seed (no readable face)", self.seed(cid), "1.00" if self.reads_face(cid) else "")] + [(n, self.view(cid, n), f"{v['score']:.2f}") for n, v in st.get("views", {}).items() if not v.get("failed")]
            cos_row = [(f"costume: {n}{lk(v)}", self.M / cid / f"costume_{n}.png", sc(v)) for n, v in st.get("costumes", {}).items() if not v.get("failed")]
            key_row = [(f"cut-out source: {n}{lk(v['key'])}", self.M / cid / f"key_{n}.png", sc(v["key"])) for n, v in st.get("costumes", {}).items()
                       if not v.get("failed") and v.get("key") and not v["key"].get("failed") and (self.M / cid / f"key_{n}.png").exists()]
            prop_ids = sorted({p for cs in c.get("costumes", {}).values() for p in cs.get("props", [])} | set(c.get("props", [])))
            prop_row = [(f"prop: {p}", self.M / "_prop" / f"{p}.png", "") for p in prop_ids if (self.M / "_prop" / f"{p}.png").exists()]
            TW, TH = 384, 216; cols = 5; pad = 8
            body_row = [(f"{'body' if lk(r_) else 'full length'}: {n} {v_}{lk(r_)}", self.M / cid / f"body_{n}{self.SFX.get(v_, '')}.png", sc(r_)) for n, bd in st.get("bodies", {}).items() for v_, r_ in bd.items()
                        if not r_.get("failed") and (self.M / cid / f"body_{n}{self.SFX.get(v_, '')}.png").exists()]
            body_row += [(f"{'WAIT' if lk(r_) else 'WAITING'}: {n} {v_}{lk(r_)}", self.D / "pending" / cid / f"body_{n}{self.SFX.get(v_, '')}.png", sc(r_)) for n, bd in st.get("bodies_pending", {}).items() for v_, r_ in bd.items()
                         if not r_.get("failed") and (self.D / "pending" / cid / f"body_{n}{self.SFX.get(v_, '')}.png").exists()]
            items = [faces_row, cos_row + prop_row, key_row, body_row]
            n_rows = sum((len(r) + cols - 1) // cols for r in items if r)
            W = cols * TW + (cols + 1) * pad; H = 96 + n_rows * (TH + pad) + pad + 70
            sheet = Image.new("RGB", (W, H), (18, 18, 20)); d = ImageDraw.Draw(sheet)
            d.text((pad + 4, 10), f"{cid}  -  {c.get('name', cid)}", fill=(255, 255, 255), font=font(34))
            d.text((pad + 4, 54), (("" if self.reads_face(cid) else ("AN ANIMAL: " if self.kind(cid) == "animal" else "NO READABLE FACE: ") + "masters judged BY EYE or BY LOOK, check who it is by eye. ")
                                  + ("COSTUMES WITH NO READABLE FACE: " + ", ".join(cos for cos in c.get("costumes", {}) if not self.reads_face(cid, cos)) + ", judged BY EYE or BY LOOK. " if self.reads_face(cid) and self.hides_face(cid) else "") + c.get("look", ""))[:150], fill=(190, 190, 190), font=font(18))
            y = 96
            for r in items:
                for i, (label, path, sub) in enumerate(r):
                    if i and i % cols == 0:
                        y += TH + pad
                    sheet.paste(tile(path, TW, TH, label, sub, whole=r is body_row), (pad + (i % cols) * (TW + pad), y))
                if r:
                    y += TH + pad
            notes = "; ".join(f"{n}: {v['desc']}" for n, v in c.get("costumes", {}).items())
            for k, line in enumerate(_wrap(notes, 190)[:3]):
                d.text((pad + 4, y + 4 + k * 21), line, fill=(170, 170, 170), font=font(16))
            p = out / f"{cid}.jpg"; sheet.save(p, quality=90); made.append(p)
        # locations
        locs = [(f"{lid} / {p.stem}", p) for lid in self.spec.get("locations", {}) for p in sorted((self.M / "_loc" / lid).glob("*.png"))]
        if locs:
            TW, TH, cols, pad = 480, 270, 4, 8
            rows = (len(locs) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * TW + (cols + 1) * pad, 60 + rows * (TH + pad) + pad), (18, 18, 20)); d = ImageDraw.Draw(sheet)
            d.text((pad + 4, 12), "LOCATIONS (every variant is an edit of its master plate)", fill=(255, 255, 255), font=font(28))
            for i, (label, path) in enumerate(locs):
                sheet.paste(tile(path, TW, TH, label), (pad + (i % cols) * (TW + pad), 60 + (i // cols) * (TH + pad)))
            p = out / "LOCATIONS.jpg"; sheet.save(p, quality=90); made.append(p)
        for p in made:
            log(f"[bible] sheet {p}")
        return made


def _ref_clothes(path):
    from .stage import ref_clothes
    return ref_clothes(path)


def _look_dist(a, b):
    """stage.clothes_dist: the mean distance of the torso and legs bands of two clothes signatures, or None."""
    from .stage import clothes_dist
    return clothes_dist(a, b)


def _wrap(text, n):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    b = Bible(argv[0]); cmd = argv[1]; rest = argv[2:]
    by = rest[rest.index("--by") + 1] if "--by" in rest else None
    if cmd == "build":
        b.build(only=[a for a in rest if not a.startswith("--")] or None, force="--force" in rest); b.sheets()
    elif cmd == "bodies":      # bodies [CHAR ...] [--costume day] [--view back|front] [--force]: full-length front and back masters (--view back --force: the back alone again)
        cos = [rest[i + 1] for i, a_ in enumerate(rest) if a_ == "--costume" and i + 1 < len(rest)]; vw = [rest[i + 1] for i, a_ in enumerate(rest) if a_ == "--view" and i + 1 < len(rest)]
        skip = set(cos) | set(vw) | {"--costume", "--view", "--force", "--no-facefix"}
        only = [a_ for a_ in rest if a_ not in skip and not a_.startswith("--")]
        for cid in b.chars:
            if only and cid not in only: continue
            b.build_bodies(cid, force="--force" in rest, costumes=cos or None, facefix="--no-facefix" not in rest, views=tuple(vw) or None)
        b.sheets()
    elif cmd == "accept-bodies":      # accept-bodies [CHAR ...] [--costume day]: after a person approved the pending pictures; CHAR --costume X --pick N [--view front|back] --by NAME: candidate N, by eye
        val = lambda f_: [rest[i + 1] for i, a_ in enumerate(rest) if a_ == f_ and i + 1 < len(rest)]
        cos, pick, vw = val("--costume"), val("--pick"), val("--view"); only = [a_ for a_ in rest if a_ not in set(cos) | set(pick) | set(vw) | set(val("--by")) | {"--costume", "--pick", "--view", "--by"} and not a_.startswith("--")]
        if pick:
            if len(only) != 1 or len(cos) != 1:
                print("accept-bodies --pick N needs one CHAR and one --costume (and --by NAME)"); return 2
            try: b.accept_bodies(only[0], cos, pick=int(pick[0]), view=vw[0] if vw else "front", by=by)
            except (BibleError, ValueError) as e:
                print(f"[bible] {e}"); return 2
            b.sheets(); return 0
        for cid in b.chars:
            if only and cid not in only: continue
            b.accept_bodies(cid, cos or None)
        b.sheets()
    elif cmd == "recut-bodies":      # the cut-outs of the accepted full-length masters, made again from their pictures
        for cid in b.chars:
            if rest and cid not in [a_ for a_ in rest if not a_.startswith("--")]: continue
            b.recut_bodies(cid)
        b.sheets()
    elif cmd == "sheets":
        b.sheets()
    elif cmd == "lock":
        print(json.dumps({k: v for k, v in b.lock(by or "unknown").items() if k != "files"}))
    elif cmd == "approve":
        if not by:
            print("approve needs --by NAME"); return 2
        print(json.dumps({k: v for k, v in b.approve(by).items() if k != "files"}))
    elif cmd == "verify":
        l = b.verify(); print(f"bible lock ok: {len(l['files'])} masters, locked by {l['locked_by']}, approved by {l.get('approved_by')}")
    elif cmd == "status":
        for cid, s in b.state["chars"].items():
            print(cid, "views:", {k: v.get("score") for k, v in s.get("views", {}).items()}, "costumes:", {k: v.get("score") for k, v in s.get("costumes", {}).items()})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
