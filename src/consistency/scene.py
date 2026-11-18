"""A scene = a group of shots in one place with one cast, built ONLY from locked bible masters.

scenes/<ID>.json (authored; Claude expands the story into this at runtime):
{
 "id": "KITCHEN_NIGHT", "title": "...",
 "location": "KITCHEN/night_blood",          # bible location / variant shared by the scene
 "cast": {"ARJUN": "kurta", "MEERA": "night"},   # character -> costume for this scene
 "props": ["PHONE", "NECKLACE"],
 "stills": {                                  # every still is an edit; there is no text-to-image here
   "NAME": {"refs": ["char:ARJUN/kurta", "loc:KITCHEN/night"],   # bible masters, "still:OTHER", or "frame:SHOT:last"
            "prompt": "...what the frame shows...",
            "chars": {"ARJUN": {"face": true}},     # who must be in frame; face:false = seen from behind
            "hands": {"max": 2, "expected": true},  # most hands allowed / the shot is about hands
            "wide": false, "id_min": 0.62, "why": "reason when id_min is lowered"}
 },
 "shots": [ {"id": "T01", "kind": "talk|beat|action|scare|insert", "still": "NAME", "end_still": "NAME2",
             "frames": 121, "prompt": "LTX prompt", "speaker": "ARJUN", "line": "...", "seed": 11,
             "must_see": ["phone light in his right hand"],
             "anchor": {"frames": [60, 120], "strength": 0.5}} ]       # the start still pinned again (held shots get one by default; false = none), docs/STAGE.md "Anchors"
}
Outputs live in scenes/<ID>/: stills/ clips/ qc/ sheets/ review.json final/
"""
import json, pathlib
from . import cfg
from .bible import Bible, BibleError, sha


def drawn_by_edit(meta):
    """Did the edit model draw this still? Not for as-is / dim (a frame or a picture by plain image maths) or a blocking
    still that is its plate with pasted people and no edit (its only step is "plate"). Every other recipe (edit,
    compose, stage, blocking with an edit) did. -> bool"""
    rec = meta.get("recipe")
    if rec in ("as-is", "dim"): return False
    steps = {r.get("step") for r in meta.get("candidates") or []}
    return not (rec == "blocking" and steps == {"plate"})


class Scene:
    def __init__(self, project, sid, need_approval=False):
        self.P = pathlib.Path(project).resolve()
        self.id = sid
        self.spec = json.loads((self.P / "scenes" / f"{sid}.json").read_text())
        self.bible = Bible(self.P)
        self.lock = self.bible.verify(need_approval=need_approval)   # raises if a master changed or the bible is unlocked
        self.T = self.bible.T
        self.D = self.P / "scenes" / sid
        for d in ("stills", "clips", "qc", "sheets", "final", "logs"):
            (self.D / d).mkdir(parents=True, exist_ok=True)
        self.shots = self.spec["shots"]
        self.cast = self.spec.get("cast", {})
        # A take that is pinned to an end frame snaps to it over its last few frames (brightness and tone jump when the
        # take had drifted from that picture). When the NEXT shot is chained to this one, those frames must never be
        # shown or handed on: the shot's usable part stops before the last latent frame (8 frames + 1).
        chained_on = set()
        for st in self.spec.get("stills", {}).values():
            r = (st.get("refs") or [""])[0]
            if st.get("use_ref_as_is") and r.startswith("frame:"): chained_on.add(r.split(":")[1])
        # 17 Nov 2026: the snap also fails the glitch check on shots nobody is chained to (spikes at frames 117 and 119 of a
        # 121-frame take), so the rule holds for EVERY end-pinned shot: its usable part stops before the last latent frame.
        for sh in self.shots:
            if sh.get("end_still") and not sh.get("use") and sh.get("snap", True):      # "snap": false = checked, this take ends cleanly
                sh["use"] = [0, round((sh["frames"] - 9) / 24.0 + 1e-4, 4)]; sh["use_auto"] = True

    def shot(self, shot_id):
        return next(s for s in self.shots if s["id"] == shot_id)

    def still_path(self, name):
        return self.D / "stills" / f"{name}.png"

    def still_meta(self, name):
        p = self.D / "stills" / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def still_ok(self, name):
        """A still may be used only if it passed its checks and its file is the one that was checked."""
        m = self.still_meta(name); p = self.still_path(name)
        if not m or not p.exists() or not m.get("ok"):
            return False, "still missing or failed its checks"
        if m.get("sha") != sha(p):
            return False, "still file changed after it was checked"
        if drawn_by_edit(m):      # a still records its edit model only when it is not the default (no record = mage): a film that now asks for another model draws it again
            had, want = m.get("edit_model") or cfg.DEFAULT_MODELS["edit"], self.bible.edit_model
            if had != want:
                return False, f"it was drawn with the edit model {had}; the film now asks for {want}"
        for r in m.get("refs", []):
            if r.get("take_sha"):
                take, rec = self.accepted(r["shot"])
                if take is None or rec["sha"] != r["take_sha"]:
                    return False, f"it was cut from a take of {r['shot']} that is no longer the accepted one"
        return True, ""

    def shot_chars(self, shot):
        """Characters whose identity must hold in a shot: union of the start (and end) still's cast."""
        chars = {}
        for key in ("still", "end_still"):
            n = shot.get(key)
            if n and n in self.spec["stills"]:
                sp_ = self.spec["stills"][n]; given = sp_.get("chars")
                if not given and sp_.get("recipe") in ("blocking", "stage"):      # a still made from a blocking: its cast is whoever the blocking put in view
                    given = (self.still_meta(n) or {}).get("chars_auto", {})
                for c, v in (given or {}).items():
                    chars.setdefault(c, dict(v))
        for c, v in shot.get("chars", {}).items():
            chars[c] = dict(chars.get(c, {}), **v)
        return self.faces_of(chars)

    def face_of(self, cid, v=None):
        """A cast entry ({"face", "why", ...}) as the bible has it: a character with no readable face in the costume
        worn (bible.json "face": false on the character or the costume, or "kind": "animal") is face false with the why
        "no face", whatever the scene says; it is treated like a back view wherever face identity or face size is
        concerned (18 Nov 2026). The costume: the entry's own "costume" (a staged still records it), else the scene
        cast's. Everyone else is returned as given (a copy). -> dict"""
        v = dict(v or {})
        if cid in self.bible.chars:
            cos = v.get("costume") or (self.cast.get(cid) if isinstance(self.cast.get(cid), str) else None)
            if not self.bible.reads_face(cid, cos): v.update(face=False, why="no face")
        return v

    def faces_of(self, chars):
        """face_of for every entry of a cast dict. -> dict"""
        return {c: self.face_of(c, v) for c, v in (chars or {}).items()}

    def hands_of(self, chars):
        """How many people of a cast have hands for the hand check: an animal ("kind": "animal") has none (18 Nov 2026). -> int"""
        return sum(1 for c in chars if c not in self.bible.chars or self.bible.kind(c) != "animal")

    def take_path(self, shot_id, seed):
        return self.D / "clips" / f"{shot_id}_s{seed}.mp4"

    def accepted(self, shot_id):
        """-> (path, record) of the accepted take, or (None, record) when the shot is blocked / waiting for review."""
        rp = self.D / "qc" / f"{shot_id}.json"
        if not rp.exists():
            return None, None
        r = json.loads(rp.read_text())
        if r.get("status") != "accepted":
            return None, r
        p = self.D / "clips" / r["take"]
        if not p.exists() or sha(p) != r["sha"]:
            return None, dict(r, status="stale", why="take file changed after QC")
        fin = r.get("finished")      # a finished clip that passed its checks IS the shot: review, edit and chained shots read it
        if fin and fin.get("ok") and fin.get("clip"):
            fp = self.D / "clips" / fin["clip"]
            if fp.exists() and sha(fp) == fin["sha"]:
                return fp, dict(r, take=fin["clip"], sha=fin["sha"], raw_take=r["take"], raw_sha=r["sha"])
        return p, r
