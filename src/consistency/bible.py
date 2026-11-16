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

    # ------------------------------------------------------------ lookups
    @property
    def chars(self):
        return self.spec["characters"]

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

    def prop(self, pid):
        p = self.M / "_prop" / f"{pid}.png"
        if not p.exists():
            raise BibleError(f"no prop master {pid}")
        return p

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
                self._g = faces.Gallery.from_images({c: self.gallery_images(c) for c in self.chars})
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
                    imagegen.edit(refs, pr, cand, size=size, log=lambda *_: None)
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

    def build_character(self, cid, log=print, force=False):
        c = self.chars[cid]; d = self.cdir(cid); st = self.state["chars"].setdefault(cid, {"views": {}, "costumes": {}})
        if not self.seed(cid).exists() or force:
            src = self.P / c["seed"]
            if not src.exists():
                raise BibleError(f"{cid}: seed portrait {src} missing")
            shutil.copy(src, self.seed(cid))
        f = faces.detect(faces.read(self.seed(cid)))
        if not f:
            raise BibleError(f"{cid}: no face in the seed portrait")
        seed_emb = f[0]["emb"]; st["seed_face_px"] = round(f[0]["w"])
        log(f"[bible] {cid}: seed ok (face {f[0]['w']:.0f}px)")

        def idscore(p):
            fs = faces.detect(faces.read(p))
            if not fs:
                return 0.0, "no face"
            s = float(fs[0]["emb"] @ seed_emb)   # every master is verified against the seed portrait itself
            return s, f"faces={len(fs)} w={fs[0]['w']:.0f}"

        for name, (instr, in_gallery) in VIEWS.items():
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
            if cs.get("seed"):   # the seed portrait already wears it
                imagegen.fit(self.seed(cid), out, 1280, 720)
                r = {"score": 1.0, "info": "seed", "prompt": None, "size": "1280x720"}
            else:
                base = (f"{c['keep']} Same person, now wearing {cs['desc']}. {cs.get('pose', 'Waist-up portrait, standing, facing the camera, arms relaxed, neutral calm expression, mouth closed')}, {STUDIO}")
                r = self._best_edit([self.seed(cid)], [base + t for t in TWEAKS], out, idscore, self.T["still_id"], 8, log)
            if not r:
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

    def build_keys(self, cid, log=print, force=False):
        st = self.state["chars"][cid]; g = None
        seed_emb = faces.detect(faces.read(self.seed(cid)))[0]["emb"]
        for cos, v in st.get("costumes", {}).items():
            if v.get("failed"):
                continue
            kp = self.M / cid / f"key_{cos}.png"; rp = self.M / cid / f"key_{cos}.rgba.png"
            if kp.exists() and rp.exists() and v.get("key") and not force:
                continue
            best = None
            for size in ("1280x720", "1088x608"):
                cand = kp.with_name(f"key_{cos}.cand.png")
                imagegen.edit([self.M / cid / f"costume_{cos}.png"], self.KEY, cand, size=size, log=lambda *_: None)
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
                imagegen.edit([base], vs["prompt"], out, log=lambda *_: None)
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
                imagegen.edit([self.resolve(p["from"])], p["prompt"], out, log=lambda *_: None)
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

        def tile(path, w, h, label, sub=""):
            im = Image.open(path).convert("RGB"); r = max(w / im.width, h / im.height)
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
            faces_row = [("seed (locked face)", self.seed(cid), "1.00")] + [(n, self.view(cid, n), f"{v['score']:.2f}") for n, v in st.get("views", {}).items() if not v.get("failed")]
            cos_row = [(f"costume: {n}", self.M / cid / f"costume_{n}.png", f"{v['score']:.2f}") for n, v in st.get("costumes", {}).items() if not v.get("failed")]
            key_row = [(f"cut-out source: {n}", self.M / cid / f"key_{n}.png", f"{v['key']['score']:.2f}") for n, v in st.get("costumes", {}).items()
                       if not v.get("failed") and v.get("key") and not v["key"].get("failed") and (self.M / cid / f"key_{n}.png").exists()]
            prop_ids = sorted({p for cs in c.get("costumes", {}).values() for p in cs.get("props", [])} | set(c.get("props", [])))
            prop_row = [(f"prop: {p}", self.M / "_prop" / f"{p}.png", "") for p in prop_ids if (self.M / "_prop" / f"{p}.png").exists()]
            TW, TH = 384, 216; cols = 5; pad = 8
            items = [faces_row, cos_row + prop_row, key_row]
            n_rows = sum((len(r) + cols - 1) // cols for r in items if r)
            W = cols * TW + (cols + 1) * pad; H = 96 + n_rows * (TH + pad) + pad + 70
            sheet = Image.new("RGB", (W, H), (18, 18, 20)); d = ImageDraw.Draw(sheet)
            d.text((pad + 4, 10), f"{cid}  -  {c.get('name', cid)}", fill=(255, 255, 255), font=font(34))
            d.text((pad + 4, 54), c.get("look", "")[:150], fill=(190, 190, 190), font=font(18))
            y = 96
            for r in items:
                for i, (label, path, sub) in enumerate(r):
                    if i and i % cols == 0:
                        y += TH + pad
                    sheet.paste(tile(path, TW, TH, label, sub), (pad + (i % cols) * (TW + pad), y))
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
