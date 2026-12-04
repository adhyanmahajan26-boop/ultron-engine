# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=1.2,<2"]
# ///
"""Ultron Director MCP: the AI-first way into the film studio.

The Studio is mostly driven by AI, so this server is organised around what an AI needs to do, in order, and every
answer is machine-readable JSON with the same keys: ok, summary, problems, next_actions, look_at (images to open).

  guide                         the map: read this first
  films / watch_*               look before you act: bible, scene, shot, joins, any frame
  read_* / write_scene          author the bible and the scenes
  build_bible / build_stills / render_takes / review_sheet / record_review / gate / assemble     make the film
  judge_cuts / add_bridge / chain_shot                                                           keep it continuous
  cinema_* / angle_reshoot      film language (camera, lens, light, emotion, 3D angle)
  beat_reel / add_captions / thumbnail / carousel / ad_variations / dub_* / enhance / restyle     creator tools
  job_status / jobs             long work runs in the background and reports here

Heavy work (stills, takes, lip-sync, LTX) is serialised by the engine's own lock, shared with the Studio web UI and the
content-studio MCP, so starting two things is safe: the second one waits.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

HOME = Path.home()
ENGINE = Path(os.environ.get("ULTRON_ENGINE", HOME / "Documents/ChatGPT/studio/ultron-engine"))
SRC = ENGINE / "src"
FILMS = Path(os.environ.get("ULTRON_FILMS", HOME / "Documents/ChatGPT/studio/videos"))
PY = os.environ.get("ULTRON_PY", str(HOME / "jstest/work/local-avatar/.venv/bin/python"))
JOBS = HOME / ".ultron/jobs"
JOBS.mkdir(parents=True, exist_ok=True)
NOISE = ("Applied providers", "find model", "set det-size", "FutureWarning", "tform.estimate", "stft_stretch", "warnings.warn")

mcp = FastMCP("ultron-director", instructions=(
    "Film studio for AI directors. Call `guide` first. Always `watch_scene` before and after you change anything: it "
    "tells you what is wrong and what to do next. Never judge consistency by eye alone when a watcher can measure it; "
    "open the images listed under look_at when a watcher says to. Scene stills are edits of locked masters, never fresh "
    "text-to-image. A failed take is never used: change the direction, not the bar."))


# ── helpers ──────────────────────────────────────────────────────────────────
def _film(film: str) -> str:
    p = Path(film).expanduser()
    if not p.is_absolute():
        p = FILMS / film
    if not p.exists():
        raise ValueError(f"no film folder {p}. Known films: {[d.name for d in FILMS.iterdir() if d.is_dir()]}")
    return str(p)


def _run(args: list[str], timeout: int = 600) -> dict:
    """Run an engine module and return its JSON line (or its cleaned output)."""
    r = subprocess.run([PY, "-u", *args], cwd=SRC, capture_output=True, text=True, timeout=timeout)
    lines = [l for l in (r.stdout + "\n" + r.stderr).splitlines() if l.strip() and not any(n in l for n in NOISE)]
    for l in reversed(lines):
        if l.startswith("JSON:"):
            return json.loads(l[5:])
    return {"ok": r.returncode == 0, "exit_code": r.returncode, "output": lines[-40:]}


def _job(kind: str, args: list[str], note: str = "") -> dict:
    """Start a long engine run in the background. Its log is the record; job_status reads it."""
    jid = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:5]; log = JOBS / f"{jid}.log"
    meta = {"job_id": jid, "kind": kind, "args": args, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "log": str(log), "note": note}
    with open(log, "w") as fh:
        p = subprocess.Popen([PY, "-u", *args], cwd=SRC, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    meta["pid"] = p.pid; (JOBS / f"{jid}.json").write_text(json.dumps(meta))
    return {"ok": True, "job_id": jid, "summary": f"{kind} started in the background" + (f": {note}" if note else ""),
            "next_actions": [f"job_status('{jid}') until it reports done, then watch_scene / watch_bible"]}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


# ── the map ──────────────────────────────────────────────────────────────────
@mcp.tool()
def guide() -> dict:
    """START HERE. How the studio is laid out, the order of work, the rules, and which tool does what."""
    return {
        "what_this_is": "A local film studio on a Mac Studio (LTX-2.5 video, Mage-Flow image edits, Whisper, InsightFace). Films are folders; consistency is enforced by a character bible and automatic checks.",
        "folders": {"films": str(FILMS), "engine": str(ENGINE), "docs": [str(ENGINE / "docs/CONSISTENCY.md"), str(ENGINE / "docs/CINEMA.md"), str(ENGINE / "docs/PROMPTING.md")],
                    "skills": [str(ENGINE / "skills/studio-consistency-qc/SKILL.md"), str(ENGINE / "skills/studio-cinema/SKILL.md"), str(ENGINE / "skills/studio-ltx-video/SKILL.md")]},
        "a_film_folder": {"bible/bible.json": "characters (seed portrait, look, costumes; \"face\": false on a character or a costume whose face the face network cannot read: a ghost behind her hair, a veil, a mask, with \"hidden\": what hides it, as a statement (required for a person); \"kind\": \"animal\" for an animal, one costume with \"seed\": true, no \"legs\", \"seed_view\": \"side\" when its seed is side-on; their costume master and front body are judged by eye, back and side by look, docs/CONSISTENCY.md), props, locations (plate + variants)", "bible/sheets/*.jpg": "master sheets to look at",
                          "scenes/<SCENE>.json": "stills + shots + edit", "scenes/<SCENE>/": "stills, clips, qc, sheets, review.json, final"},
        "order_of_work": [
            "1 films() then watch_bible(film): is the bible built and locked?",
            "2 write_scene(film, scene, spec): stills (recipe compose for faces, location-first edit for wide/back views) and shots; declare state_in/state_out, shot_size, angle, contact on shots",
            "3 judge_cuts(film, scene) BEFORE rendering: fix every bad join with chain_shot or add_bridge",
            "4 build_stills -> watch_scene -> render_takes -> watch_scene (a blocked shot means: change the direction, re-run)",
            "5 review_sheet -> open the sheet image -> record_review with all seven checks and cut_ok where a join was warned -> gate -> assemble",
        ],
        "rules": [
            "Scene stills are EDITS of locked masters or frames of accepted takes. There is no text-to-image for scene stills.",
            "Identity is measured against the master gallery. Stills need 0.58, takes 0.55 (close-up) / 0.50 (medium, action) on the 20th percentile. Lowering a bar needs id_min plus a written why.",
            "A take that fails is never used. After 6 failed takes the shot is blocked: rewrite the prompt (calmer expression, fewer moves), do not lower the bar.",
            "Joins: continuous (chained) and character cuts are fine; same person + same framing = jump cut; a change of state with nothing in between = skipped action; never cut during physical contact.",
            "For a long unbroken shot chain takes: each shot's still is frame:<previous shot>:last. Each take is at most 10 s (241 frames). The runner tunes each start frame so detail carries across, the edit levels brightness and eases a jerky start in; after assemble run watch_final.",
            "Exact movement or camera: put a grey layout clip on the shot (\"control\"). A Blender blockout gives the true room and camera path; footage with control_from 'footage' copies a performance onto another character. QC checks the take follows it.",
            "Realism and weak faces: approve the take first, then finish it (finish_takes: facefix, or refine + facefix). The finish is scored on its own against the unfinished take; never lower the identity bar to let a finished clip through.",
            "True proportions: a film with bible/plan.json (rooms in metres, each character's height, ONE camera lens and height) gets a 3D blockout at real scale. Lay shots out in it (shot \"blocking\" -> blockout_shot -> \"control\"), remake room plates from it (blockout_plate, replate_room, a person looks, adopt_plate), and takes are then checked for people against each other, against the layout and against the room. A face is only large when the camera is close: frame by moving the camera in the blocking, never by enlarging a person. Read skills/studio-scale/SKILL.md.",
            "A take is also checked for what identity cannot see (docs/PRESENCE_AND_SOUND.md): more people than the shot has, the same face twice, a head that pops in, size that jumps, a look change after the first frame, a grey mannequin left in a start picture, clipped or missing sound. One person may be pinned by the start picture and ONE more picture; start + middle + end pictures of the same person make them appear twice and the shot is refused. The edit levels every clip's sound and fills silence with room tone; a final with clipping or dead air is refused.",
            "Places: a house is a set with rooms (SET/ROOM), exits and items (bible/sets.json). Shoot a room only from its locked views; watch_room tells you whether a frame is that room and what is out of place.",
            "One heavy job at a time is enforced for you. Launch long runs through these tools (they run in the background).",
            "LTX prompts: present tense, what CHANGES, one paragraph of 60-110 words, at most two camera moves, no negations.",
            "Models: edits are Mage-Flow (mage), text to image Qwen-Image (qwen) or Krea (krea), takes LTX-2.5 (ltx) unless the film says otherwise in bible.json \"models\": {\"edit\": \"mage\", \"t2i\": \"qwen\", \"video\": \"ltx\"}. A shot may take MiniMax-H3 with \"video_model\": \"h3\" (first frame = its still, last frame = its end_still, with sound; no control clip, no keyframes). Changing the film's edit model draws its stills again. See docs/MODELS.md, Choosing models.",
        ],
        "scene_file_fields": {
            "stills.<NAME>": {"recipe": "stage (THE way to put whole people in a room: \"plate\": \"loc:ID/variant\" of a calibrated photo plate, \"light\", \"people\": [{\"char\", \"at\": [x, y] of the feet, \"posture\", \"facing\", \"doing\", \"holds\": PROP}]; each person is drawn in place, measured against the room's camera, corrected, face locked; any other pose and every animal: \"posture\": \"free\", \"pose\": \"stands on all four legs\", \"tall_m\": 0.75 (metres to the top of the head in that pose), \"wide_m\": 1.0 (how far it reaches across, optional); someone with no readable face is not face locked and is flagged for the eye; docs/STAGE.md) | compose | edit (default) | as-is (use_ref_as_is) | blocking (\"shot\": ID, \"frame\": 0|last|N: people placed by the scaled set, never by hand; needs the shot's \"blocking\" and an adopted plate)", "refs": ["char:MEERA/night", "loc:KITCHEN/night", "still:OTHER", "frame:T02:last"],
                              "compose fields": "char, plate, crop [x0,y0,x1,y1], scale, x, y, gain, tint, prompt (small relight edit), then [one change each]",
                              "chars": {"MEERA": {"face": True}}, "hands": {"max": 2, "expected": False, "count": 2}, "id_min": 0.5, "why": "reason"},
            "shots[]": {"id": "T01", "kind": "talk | beat | action | bridge | scare | insert", "still": "NAME", "end_still": "NAME (bridge / scare)", "frames": "8k+1, 24 fps",
                        "prompt": "LTX prompt", "line": "spoken words", "use": [0.1, 4.2], "state_in": "pose/facing at the first frame", "state_out": "at the last frame",
                        "shot_size": "wide|medium|close...", "angle": 0, "contact": False, "must_see": ["things the reviewer must confirm"],
                        "control": "grey layout clip (Blender blockout, or footage with control_from: 'footage'): the take follows its camera and movement frame by frame; see docs/LAYOUT.md",
                        "turn": "true on a shot where someone turns from a back view to the camera: the master face is put on each take BEFORE it is judged (raw kept in clips/_raw), a second face network must agree; see docs/FINISH.md",
                        "blocking": "who stands where in the room in metres, for blockout_shot: {room, camera: {view, from, look, moves}, people: [{char, at, posture, facing, moves}]}; see docs/SCALE.md",
                        "camera": "only when this shot must depart from the film camera: {lens_mm, height_m, why}",
                        "video_model": "\"h3\" renders this shot with MiniMax-H3 instead of the film's video model (ltx unless bible.json \"models\" says otherwise); not with control or keyframes"},
            "edit": {"order": ["T01", "T02", {"black": 1.0}], "match_cuts": ["A>B"], "morph": {"A>B": 4}, "grade": "ffmpeg filter", "music": {"file": "...", "gain": -19}, "sfx": [], "subs": True},
        },
        "tools_by_purpose": {
            "look": ["films", "watch_bible", "watch_set", "watch_scene", "watch_shot", "watch_joins", "watch_room", "watch_final", "watch_frame", "job_status", "jobs"],
            "author": ["read_bible", "read_scene", "write_scene", "scene_template"],
            "make": ["build_bible", "lock_bible", "build_stills", "render_takes", "review_sheet", "record_review", "gate", "assemble"],
            "continuity": ["judge_cuts", "add_bridge", "chain_shot"],
            "film language": ["cinema_options", "cinema_brief", "angle_reshoot"],
            "creator": ["beat_reel", "add_captions", "thumbnail", "carousel", "ad_variations", "dub_transcribe", "dub_render", "enhance", "restyle", "motion_transfer"],
            "sets": ["watch_set", "watch_room", "add_room_view"],
            "finish": ["finish_takes", "finish_check"],
            "stage": ["calibrate_plate", "stage_still", "restore_plate", "bible_bodies", "accept_bodies", "build_stills"],
            "scale": ["watch_scale", "blockout_build", "blockout_plate", "blockout_shot", "blockout_still", "bible_bodies", "replate_room", "adopt_plate"],
        },
        "also_available": "The content-studio MCP has the raw generators (generate_image, edit_image, generate_video, generate_music, generate_speech, lipsync, transcribe) and the Studio web UI runs on port 8790.",
    }


@mcp.tool()
def films() -> dict:
    """List the film folders, their scenes and whether the bible is locked."""
    return _run(["-m", "consistency.watch", "films", str(FILMS)])


# ── watchers ─────────────────────────────────────────────────────────────────
@mcp.tool()
def watch_bible(film: str) -> dict:
    """Bible status: characters, master scores, costumes with cut-outs, locations, look-alike ceiling, thresholds, lock
    and approval. `film` is a folder name under the films root or a full path."""
    return _run(["-m", "consistency.watch", "bible", _film(film)])


@mcp.tool()
def watch_scene(film: str, scene: str) -> dict:
    """Everything about a scene in one call: each shot's status and identity numbers, every join judged against the cut
    policy, the gate state, the problems and the next actions. Call it before and after every change."""
    return _run(["-m", "consistency.watch", "scene", _film(film), scene])


@mcp.tool()
def watch_shot(film: str, scene: str, shot: str) -> dict:
    """One shot in detail: stills, accepted take, identity per character against the master (p20, min, need, margin,
    drift), motion, hands, spoken words, every take tried with its fails, and what to do next."""
    return _run(["-m", "consistency.watch", "shot", _film(film), scene, shot])


@mcp.tool()
def watch_joins(film: str, scene: str) -> dict:
    """Judge every join in the scene against the cut policy (continuous, character cut, big cut = ok; jump cut, skipped
    action, contact cut = bad) with the fix for each bad one. Works before anything is rendered."""
    return _run(["-m", "consistency.watch", "joins", _film(film), scene])


@mcp.tool()
def judge_cuts(film: str, scene: str) -> dict:
    """Same as watch_joins: the cut-policy verdict for every join and the fixes. Run it before rendering."""
    return _run(["-m", "consistency.watch", "joins", _film(film), scene])


@mcp.tool()
def watch_frame(film: str, path: str, expect: list[str] | None = None) -> dict:
    """Check ANY image or clip against the bible: which characters are in it and how well each matches its master.
    expect: character ids that should be there. Use it on anything you generated before trusting it."""
    return _run(["-m", "consistency.watch", "frame", _film(film), str(Path(path).expanduser()), *(expect or [])])


# ── authoring ────────────────────────────────────────────────────────────────
@mcp.tool()
def read_bible(film: str) -> dict:
    """The authored bible spec (characters, costumes, props, locations)."""
    return json.loads((Path(_film(film)) / "bible/bible.json").read_text())


@mcp.tool()
def read_scene(film: str, scene: str) -> dict:
    """The scene file as written (stills, shots, edit)."""
    return json.loads((Path(_film(film)) / "scenes" / f"{scene}.json").read_text())


@mcp.tool()
def scene_template() -> dict:
    """A small worked example of a scene file (two set-ups, a chained shot and a bridge) to copy from."""
    return {"id": "EXAMPLE", "title": "She hears a sound, stands and turns", "location": "KITCHEN/night", "cast": {"MEERA": "night"}, "props": ["NECKLACE"],
            "stills": {
                "WIDE": {"refs": ["loc:KITCHEN/night", "char:MEERA/night"], "prompt": "Keep the exact same kitchen... Add only the woman from the second image: she crouches..., seen from behind. Wide shot.", "chars": {"MEERA": {"face": False}}, "wide": True, "location": "KITCHEN/night"},
                "CLOSE": {"recipe": "compose", "char": "MEERA", "plate": "loc:KITCHEN/night", "crop": [0.25, 0.05, 0.95, 0.75], "scale": 1.1, "gain": 0.75, "prompt": "Keep the woman and the kitchen exactly... relight her to match the dark room...", "chars": {"MEERA": {"face": True}}},
                "RISE_START": {"refs": ["frame:S1:last"], "use_ref_as_is": True, "prompt": "", "chars": {"MEERA": {"face": False}}},
            },
            "shots": [
                {"id": "S1", "kind": "beat", "still": "WIDE", "frames": 121, "prompt": "She keeps still, then lifts her head...", "state_out": "crouched, back to camera", "shot_size": "wide", "angle": 180},
                {"id": "S2", "kind": "bridge", "still": "RISE_START", "end_still": "CLOSE", "frames": 121, "prompt": "She rises, turns to face the camera as it glides in...", "chars": {"MEERA": {"face": True, "must_face": False}},
                 "state_in": "crouched, back to camera", "state_out": "standing, facing camera"},
                {"id": "S3", "kind": "beat", "still": "CLOSE", "frames": 97, "prompt": "She holds perfectly still...", "state_in": "standing, facing camera", "shot_size": "medium_close", "angle": 0},
            ],
            "edit": {"order": ["S1", "S2", "S3"], "match_cuts": ["S2>S3"], "subs": False}}


@mcp.tool()
def write_scene(film: str, scene: str, spec: dict) -> dict:
    """Write a scene file after basic checks (every still has refs or a recipe, every shot points at a real still, frames
    are 8k+1). Then run judge_cuts. An existing file is kept as <scene>.json.bak."""
    probs = []
    stills = spec.get("stills", {})
    for n, s in stills.items():
        if not (s.get("refs") or s.get("recipe") == "compose"):
            probs.append(f"still {n}: needs refs (masters, still:NAME or frame:SHOT:last) or recipe compose. Text-to-image is not allowed for scene stills")
    for sh in spec.get("shots", []):
        for k in ("still", "end_still"):
            if sh.get(k) and sh[k] not in stills:
                probs.append(f"shot {sh.get('id')}: {k} '{sh[k]}' is not in stills")
        if (int(sh.get("frames", 9)) - 1) % 8:
            probs.append(f"shot {sh.get('id')}: frames must be 8k+1 (97 = 4 s, 121 = 5 s, 241 = 10 s)")
        if not sh.get("prompt"):
            probs.append(f"shot {sh.get('id')}: no prompt")
    if probs:
        return {"ok": False, "summary": "scene not written", "problems": probs, "next_actions": ["fix the problems and call write_scene again; see scene_template and guide"]}
    p = Path(_film(film)) / "scenes" / f"{scene}.json"; p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.with_suffix(".json.bak").write_text(p.read_text())
    spec["id"] = scene; p.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    return {"ok": True, "summary": f"wrote {p}", "problems": [], "next_actions": [f"judge_cuts('{film}', '{scene}')", f"build_stills('{film}', '{scene}')"]}


# ── making ───────────────────────────────────────────────────────────────────
@mcp.tool()
def build_bible(film: str, characters: list[str] | None = None) -> dict:
    """Build the bible masters (views, costumes, cut-outs, locations, sheets) in the background. Look at the sheets
    after, then lock_bible."""
    return _job("build_bible", ["-m", "consistency.bible", _film(film), "build", *(characters or [])])


@mcp.tool()
def lock_bible(film: str, by: str) -> dict:
    """Lock the bible after you have LOOKED at bible/sheets. Scene work refuses to run on an unlocked or changed bible.
    Approval by a person (needed for final edits) is theirs to give: `python -m consistency.bible <film> approve --by NAME`."""
    return _run(["-m", "consistency.bible", _film(film), "lock", "--by", by])


@mcp.tool()
def build_stills(film: str, scene: str, names: list[str] | None = None, force: bool = False) -> dict:
    """Build the scene's stills (background job). Each is checked against the masters; a failing still is not written
    and blocks its shots."""
    return _job("build_stills", ["-m", "consistency.stills", _film(film), scene, *(names or []), *(["--force"] if force else [])], scene)


@mcp.tool()
def render_takes(film: str, scene: str, shots: list[str] | None = None, takes: int | None = None) -> dict:
    """Render and check takes (background job, about 2-3 minutes per take). Stops at the first clean pass per shot; a
    shot with no passing take is blocked and nothing is used."""
    return _job("render_takes", ["-m", "consistency.takes", _film(film), scene, *(shots or []), *(["--takes", str(takes)] if takes else [])], scene)


@mcp.tool()
def review_sheet(film: str, scene: str) -> dict:
    """Measure every join and build the scene sheet (masters on top, each shot with zoomed faces and hands, a strip for
    every join). Returns the image paths: open them and look before record_review."""
    r = _run(["-m", "consistency.review", _film(film), scene, "sheet"], timeout=900)
    d = Path(_film(film)) / "scenes" / scene / "sheets"
    return {"ok": True, "summary": "sheet built", "look_at": [str(d / f"{scene}_scene.jpg")] + sorted(str(p) for p in d.glob("*_take.jpg")), "output": r.get("output", [])[-12:],
            "next_actions": ["open the scene sheet image", "record_review(...) with identity, hands, costume, props, location, motion, continuity for every shot"]}


@mcp.tool()
def record_review(film: str, scene: str, reviewer: str, verdicts: dict) -> dict:
    """Record the review. verdicts = {"SHOT": {"verdict": "pass"|"fail", "identity": true, "hands": true, "costume": true,
    "props": true, "location": true, "motion": true, "continuity": true, "cut_ok": "why the join into this shot is fine
    (only when the join was warned)", "notes": "what you saw"}}. A fail rejects that take for good and it is re-shot."""
    p = Path(_film(film)) / "scenes" / scene / f"review_verdicts_{int(time.time())}.json"; p.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
    r = _run(["-m", "consistency.review", _film(film), scene, "record", "--by", reviewer, "--verdicts", str(p)])
    return {"ok": True, "summary": "review recorded", "output": r.get("output", []), "next_actions": [f"gate('{film}', '{scene}')"]}


@mcp.tool()
def gate(film: str, scene: str) -> dict:
    """May this scene be edited? Open only when every shot has an accepted take, a passing review of exactly that take
    with all seven checks, every warned join answered, and no open flag."""
    r = _run(["-m", "consistency.review", _film(film), scene, "gate"]); out = r.get("output", [])
    return {"ok": any("GATE OPEN" in l for l in out), "summary": out[0] if out else "", "problems": [l.strip() for l in out[1:]], "next_actions": [f"assemble('{film}', '{scene}')"] if any("GATE OPEN" in l for l in out) else ["fix the problems; watch_scene lists the next actions"]}


@mcp.tool()
def assemble(film: str, scene: str, tag: str = "cut", final: bool = False) -> dict:
    """Edit the scene from its accepted takes (refuses if the gate is closed). Chained joins are trimmed to the shared
    frame. final=True also needs the bible approved by a person."""
    r = _run(["-m", "consistency.assemble", _film(film), scene, "--tag", tag, *(["--final"] if final else [])], timeout=1800)
    d = Path(_film(film)) / "scenes" / scene / "final"
    return {"ok": r.get("ok", False), "summary": (r.get("output") or [""])[-1], "files": sorted(str(p) for p in d.glob(f"{scene}_{tag}_*.mp4")), "output": r.get("output", [])[-8:]}


# ── continuity fixes ─────────────────────────────────────────────────────────
@mcp.tool()
def add_bridge(film: str, scene: str, after: str, before: str, prompt: str, frames: int = 97) -> dict:
    """Fix a skipped action: insert a bridge shot that starts on `after`'s last frame, ends on `before`'s first frame and
    plays the action you describe in `prompt` (what the person does and how the camera moves, LTX rules)."""
    p = Path(_film(film)) / "scenes" / f"{scene}.json"
    r = _run(["-c", f"import sys; sys.path.insert(0, '.'); from consistency import cuts; print('JSON:' + __import__('json').dumps({{'shot': cuts.add_bridge({str(p)!r}, {after!r}, {before!r}, {prompt!r}, {int(frames)})}}))"])
    return {"ok": "shot" in r, "summary": f"bridge {r.get('shot')} added between {after} and {before}", "next_actions": [f"judge_cuts('{film}', '{scene}')", f"render_takes('{film}', '{scene}', ['{r.get('shot')}'])"], **r}


@mcp.tool()
def chain_shot(film: str, scene: str, shot: str, after: str) -> dict:
    """Fix a jump cut or a contact cut: make `shot` start on `after`'s last frame so the two play as one continuous shot."""
    p = Path(_film(film)) / "scenes" / f"{scene}.json"
    r = _run(["-c", f"import sys; sys.path.insert(0, '.'); from consistency import cuts; print('JSON:' + __import__('json').dumps({{'still': cuts.chain_shot({str(p)!r}, {shot!r}, {after!r})}}))"])
    return {"ok": "still" in r, "summary": f"{shot} now starts on {after}'s last frame", "next_actions": [f"render_takes('{film}', '{scene}', ['{shot}'])"], **r}


# ── film language ────────────────────────────────────────────────────────────
@mcp.tool()
def cinema_options() -> dict:
    """The Cinema Studio choices (keys and labels): camera look, lens, focal, aperture, shot_size, angle, 35 moves (some
    risky on LTX), tempo, light_direction, light_color, genre, decade, grade, emotion."""
    cat = json.loads((SRC / "cinema/catalog.json").read_text())
    return {g: {k: v["label"] + (" [risky on LTX]" if v.get("ltx") not in (None, "ok") else "") for k, v in o.items() if not k.startswith("_")} for g, o in cat.items() if isinstance(o, dict)}


@mcp.tool()
def cinema_brief(scene: str, action: str = "", choices: dict | None = None, who: str = "the subject", sound: str = "") -> dict:
    """Turn film choices into a still prompt and an LTX motion prompt, with warnings and the grade filter. You then
    rewrite the drafts in your own words inside rules_for_rewrite."""
    c = dict(choices or {}, scene=scene, action=action, who=who, sound=sound)
    return _run(["-c", f"import sys, json; sys.path.insert(0, '.'); from cinema import compose; print('JSON:' + json.dumps(compose.brief(json.loads({json.dumps(c)!r})), ensure_ascii=False))"])


@mcp.tool()
def angle_reshoot(image: str, out: str, yaw: float = 0, pitch: float = 0, distance: str = "", subject: str = "the person", film: str = "", char: str = "") -> dict:
    """3D Angle: the same scene from another camera position, as an edit of the still (about 15 s). yaw: degrees around
    the subject (negative = their left, 180 = behind); pitch: above (+) / below (-) eye level, 90 = top-down. With film
    and char the result is scored against the bible. Background job."""
    args = ["-m", "cinema.angles", str(Path(image).expanduser()), str(Path(out).expanduser()), "--yaw", str(yaw), "--pitch", str(pitch), "--subject", subject]
    if distance: args += ["--distance", distance]
    if film and char: args += ["--film", _film(film), "--char", char]
    return _job("angle_reshoot", args, out)


# ── creator tools ────────────────────────────────────────────────────────────
@mcp.tool()
def beat_reel(out: str, clips: list[str], music: str, aspect: str = "9:16", seconds: float = 20, shot: float = 1.6, title: str = "", captions: str = "", lang: str = "hi", fit: str = "crop") -> dict:
    """Cut clips and photos to the beat of a song (9:16 by default). shot = wanted seconds per cut; captions = "" | pop |
    karaoke | clean (word captions from the reel's own speech)."""
    args = ["-m", "creator.reel", str(Path(out).expanduser()), "--clips", *[str(Path(c).expanduser()) for c in clips], "--music", str(Path(music).expanduser()), "--aspect", aspect,
            "--seconds", str(seconds), "--shot", str(shot), "--fit", fit, "--lang", lang]
    if title: args += ["--title", title]
    if captions: args += ["--captions", captions]
    return _job("beat_reel", args, out)


@mcp.tool()
def add_captions(video: str, out: str, lang: str = "hi", style: str = "pop", words: int = 3, pos: str = "lower") -> dict:
    """Burn word-by-word captions into a video from its own speech (Whisper). style: pop | karaoke | clean."""
    return _job("add_captions", ["-m", "creator.captions", str(Path(video).expanduser()), str(Path(out).expanduser()), "--lang", lang, "--style", style, "--words", str(words), "--pos", pos], out)


@mcp.tool()
def thumbnail(out: str, title: str, image: str = "", sub: str = "", size: str = "youtube", pos: str = "left", accent: str = "#FFD400") -> dict:
    """Thumbnail or poster with real typography over a picture. Put *stars* around words for the accent colour. size:
    youtube | poster | square | story | portrait; pos: left | right | center | bottom | top. Hindi is shaped correctly."""
    args = ["-m", "creator.thumbs", "thumb", str(Path(out).expanduser()), "--title", title, "--size", size, "--pos", pos, "--accent", accent]
    if image: args += ["--image", str(Path(image).expanduser())]
    if sub: args += ["--sub", sub]
    r = _run(args); return {"ok": Path(out).expanduser().exists(), "file": str(Path(out).expanduser()), "look_at": [str(Path(out).expanduser())], "output": r.get("output", [])[-3:]}


@mcp.tool()
def carousel(outdir: str, slides: list[dict], image: str = "", accent: str = "#FFD400", brand: str = "") -> dict:
    """Swipe carousel, 1080x1350. slides = [{"title": "...", "body": "..."}]; slide 1 is the cover over `image`."""
    d = Path(outdir).expanduser(); d.mkdir(parents=True, exist_ok=True); sp = d / "slides.json"; sp.write_text(json.dumps(slides, ensure_ascii=False))
    args = ["-m", "creator.thumbs", "carousel", str(d), "--slides", str(sp), "--accent", accent, "--brand", brand] + (["--image", str(Path(image).expanduser())] if image else [])
    _run(args); files = sorted(str(p) for p in d.glob("slide_*.png")); return {"ok": bool(files), "files": files, "look_at": files[:2]}


@mcp.tool()
def ad_variations(product_image: str, outdir: str, scenes: list[str] | None = None, n: int = 6, aspect: str = "4:5", name: str = "", headline: str = "", cta: str = "", video: bool = False) -> dict:
    """Ad variations from ONE product photo: the same product in different scenes (marble, sunlit, dark_luxe, festive,
    nature, pastel, splash, lifestyle, neon, desk) with headline and CTA set in real type. video=True adds an LTX
    push-in clip per scene. Check that no label was invented on the product."""
    args = ["-m", "creator.ads", str(Path(product_image).expanduser()), str(Path(outdir).expanduser()), "--n", str(n), "--aspect", aspect]
    if scenes: args += ["--scenes", ",".join(scenes)]
    for k, v in (("--name", name), ("--headline", headline), ("--cta", cta)):
        if v: args += [k, v]
    if video: args.append("--video")
    return _job("ad_variations", args, outdir)


@mcp.tool()
def dub_transcribe(video: str, outdir: str, source_language: str = "hi") -> dict:
    """Dubbing step 1: transcribe into timed segments. YOU then translate: fill "out" for every segment (speakable in the
    same time) and call dub_render with that list."""
    r = _run(["-m", "creator.dub", str(Path(video).expanduser()), str(Path(outdir).expanduser()), "--from", source_language, "--to", "x"], timeout=900)
    p = Path(outdir).expanduser() / "segments.json"
    return {"ok": p.exists(), "segments": json.loads(p.read_text()) if p.exists() else [], "segments_file": str(p), "output": r.get("output", [])[-3:], "next_actions": ["translate every segment into 'out', then dub_render(video, outdir, segments, to)"]}


@mcp.tool()
def dub_render(video: str, outdir: str, segments: list[dict], to: str = "en", voice: str = "clone", lipsync: bool = False) -> dict:
    """Dubbing step 2 (background): voice every translated segment, fit it to its slot, mix over the ducked original and
    mux. voice "clone" copies the original speaker from the video itself (only for footage whose speaker agreed);
    "default" uses the stock voice. lipsync=True re-times the mouth with LatentSync."""
    d = Path(outdir).expanduser(); d.mkdir(parents=True, exist_ok=True); tp = d / "translation.json"; tp.write_text(json.dumps(segments, ensure_ascii=False, indent=1))
    return _job("dub_render", ["-m", "creator.dub", str(Path(video).expanduser()), str(d), "--to", to, "--translation", str(tp), "--voice", voice, *(["--lipsync"] if lipsync else [])], outdir)


@mcp.tool()
def enhance(video: str, out: str, scale: int = 2, fps: float = 48, sharpen: float = 0.6) -> dict:
    """Upscale and smooth a clip. Uses Real-ESRGAN / RIFE when installed; otherwise plain ffmpeg (Lanczos + unsharp,
    motion-compensated interpolation), which sharpens and smooths but invents no detail. Background job."""
    return _job("enhance", ["-m", "creator.enhance", str(Path(video).expanduser()), str(Path(out).expanduser()), "--scale", str(scale), "--fps", str(fps), "--sharpen", str(sharpen)], out)


@mcp.tool()
def restyle(video: str, out: str, style: str, action: str) -> dict:
    """Re-perform a clip in a new visual style: first and last frames are restyled by image edits and LTX plays the
    described action between them. Not frame-accurate. Background job."""
    return _job("restyle", ["-m", "creator.restyle", str(Path(video).expanduser()), str(Path(out).expanduser()), "--style", style, "--action", action], out)


@mcp.tool()
def motion_transfer(driver: str, out: str, action: str, film: str = "", char: str = "", face: str = "", gap: int = 24, seconds: float = 5.0, background: str = "keep", audio: str = "ltx") -> dict:
    """Motion transfer (Genjutsu style): the performance in the `driver` clip, played by another character. Say who
    plays it with film + char ("MEERA/night", a bible character) or with face (a portrait file). `action` describes
    what the performer does, present tense. The driver is turned into a grey layout and the layout-control model plays
    the character through it frame by frame (docs/LAYOUT.md). For a face that holds, do it as a scene shot instead: a
    checked start still plus "control": driver clip, "control_from": "footage". The job's last line is a JSON report:
    identity against the character and how well the face path and movement follow the driver. Background job."""
    args = ["-m", "creator.motion", str(Path(driver).expanduser()), str(Path(out).expanduser()), "--action", action, "--gap", str(gap), "--seconds", str(seconds), "--background", background, "--audio", audio]
    args += (["--film", _film(film), "--char", char] if film and char else ["--face", str(Path(face).expanduser())])
    return _job("motion", args, out)


# ── finish: realism and identity on an approved take ─────────────────────────
@mcp.tool()
def finish_takes(film: str, scene: str, shots: list[str], steps: str = "facefix", mode: str = "redraw", prompt: str = "look", pin: bool = False,
                 model: str = "hyperswap", detail: float = 0.5, variant: str = "", redo: bool = False, keep: str = "") -> dict:
    """Finish ACCEPTED takes: steps "facefix" (master identity swapped back onto the faces, CPU) and / or "refine,facefix"
    (Refine Details pass for real skin, then the swap; the refine is a GPU render). With `variant` the result is written
    beside the take for comparison and the shot is not changed; without it the finished clip becomes the shot if it passes
    its checks (identity vs master and a second scorer, and drift against the unfinished take: position, size, shape,
    mouth). mode redraw|single, prompt look|story: read skills/studio-finish/SKILL.md first. Background job; each shot's
    result is a JSON line in the job log."""
    args = ["-m", "consistency.finish", _film(film), scene, *shots, "--steps", steps, "--mode", mode, "--prompt", prompt, "--model", model, "--detail", str(detail)]
    if pin: args.append("--pin")
    if variant: args += ["--variant", variant]
    if redo: args.append("--redo")
    if keep: args += ["--keep", keep]      # what the refine must not lose, a few words: "the phone torch glows bright white"
    return _job("finish", args, f"{scene} {' '.join(shots)} {steps}" + (f" [{variant}]" if variant else ""))


@mcp.tool()
def finish_check(film: str, unfinished: str, finished: str, characters: str) -> dict:
    """Compare a finished clip with its unfinished take: per character the face position, size, shape and mouth-movement
    match, the fine detail inside the face before and after, and identity on a second, independent face network.
    characters: comma-separated bible ids, e.g. "NAINA,KABIR"."""
    return _run(["-m", "consistency.finish", "check", str(Path(unfinished).expanduser()), str(Path(finished).expanduser()), _film(film), characters], timeout=600)


# ── scale: true proportions ─────────────────────────────────────────────────
@mcp.tool()
def watch_scale(film: str) -> dict:
    """True proportions for a film: its measured plan (rooms in metres, each character's height), the ONE film camera
    (lens and height), what the 3D blockout has made, which location plates came from it, and every shot that departs
    from the film camera or is not tied to the scaled set yet. Read skills/studio-scale/SKILL.md first."""
    return _run(["-m", "consistency.watch", "scale", _film(film)])


@mcp.tool()
def blockout_build(film: str) -> dict:
    """Build the film's set at true size in Blender from bible/plan.json (2.1 m doors, 2.8 m ceilings, furniture, every
    room where it really is) and compare what was built with the plan. Seconds, no AI model."""
    return _run(["-m", "consistency.blockout", _film(film), "build"], timeout=300)


@mcp.tool()
def blockout_plate(film: str, room: str, view: str = "front", dry: bool = False, open: str = "") -> dict:
    """A grey still of one room view through the film camera, with where every door and table lands in the frame. This
    is what `replate_room` turns into the photo plate. Doors are closed with one handle each unless opened here:
    open="FRONT_DOOR=85" (degrees, comma separated). Loose props are left out. dry=True only writes the projection."""
    return _run(["-m", "consistency.blockout", _film(film), "plate", room, view, *(["--dry"] if dry else []), *(["--open", open] if open else [])], timeout=300)


@mcp.tool()
def blockout_shot(film: str, scene: str, shot: str, dry: bool = False) -> dict:
    """The grey layout clip for a shot from its "blocking" (who stands or sits where in the room in metres, who moves
    when, any camera move), with a dummy of each character's real height. Returns the "control" path to put on the shot
    and where each face should land; dry=True writes only those numbers so the framing can be judged before rendering."""
    return _run(["-m", "consistency.blockout", _film(film), "shot", scene, shot, *(["--dry"] if dry else [])], timeout=900)


@mcp.tool()
def blockout_still(film: str, scene: str, shot: str, frame: str = "0", variant: str = "") -> dict:
    """The base of a still straight from a shot's blocking, with nobody placed by hand: the room's adopted photo plate
    for that camera, every standing person pasted from their full-length master at the dummy's feet and height (front
    or back as they stand to the camera, behind furniture that is in front of them), everyone else and any door that
    moved laid on in grey. frame "0", "last" or a number. Returns the base picture, the edit prompt and who was placed
    how. To use it, give the scene a still {"recipe": "blocking", "shot": SHOT, "frame": ...} and build it."""
    return _run(["-m", "consistency.blockout", _film(film), "still", scene, shot, "--frame", str(frame), *(["--variant", variant] if variant else [])], timeout=600)


@mcp.tool()
def calibrate_plate(film: str, location: str, refs: list[str] | None = None, horizon: float = 0.0) -> dict:
    """The camera of a photo plate, as the two numbers that size everyone who stands in it: where the horizon is and how
    high the camera stood. refs: two or more things of known height standing on its floor at different distances, each
    "what:height_m:floor_y:top_y" (rows as shares of the picture height, 0 = top), for example
    ["bed:0.5:0.865:0.645", "door:2.1:0.78:0.12"]. With no refs: shows what is stored. Writes bible/calib.json and a
    check sheet (look_at) with poles of 1.78, 1.65 and 1.22 m all over the floor: LOOK at it before staging anyone.
    See docs/STAGE.md."""
    if not refs:
        return _run(["-m", "consistency.calib", _film(film), "show"], timeout=60)
    a = ["-m", "consistency.calib", _film(film), "solve", location]
    for r in refs: a += ["--ref", r]
    return _run(a + (["--horizon", str(horizon)] if horizon else []), timeout=120)


@mcp.tool()
def restore_plate(film: str, location: str) -> dict:
    """Put a location's ORIGINAL photo plates back (the ones adopt_plate set aside when it made the blockout's repainted
    room the master). Nothing is deleted: the repainted pictures are kept in blockouts/scaled/unadopted/. Afterwards
    calibrate_plate the location and have a person renew the bible and set locks; stills and takes made on the
    repainted room are stale. Changes the film's masters: only after the person who owns the film said yes."""
    return _run(["-m", "consistency.blockout", _film(film), "restore", location], timeout=120)


@mcp.tool()
def stage_still(film: str, scene: str, still: str) -> dict:
    """Preview of a staged still (recipe "stage": people drawn in place on a calibrated photo plate, each measured
    against the size the plate's camera demands, face locked, laid onto the untouched plate): only the guide picture,
    a box per person where the camera puts them. No GPU. Move "at" in the scene file until the boxes sit where the
    people should be, then build the still with build_stills. The way to put whole people into a room: not compose,
    not pasted cut-outs, not grey dummies. See docs/STAGE.md."""
    return _run(["-m", "consistency.stage", _film(film), scene, still, "--dry"], timeout=120)


@mcp.tool()
def bible_bodies(film: str, characters: list[str] | None = None, costume: str = "", force: bool = False, view: str = "") -> dict:
    """Full-length standing pictures, front and back, per costume: what a whole person is placed from in a still (the
    other masters are head and shoulders). Each costume needs "legs" in bible.json (what is worn below the waist and on
    the feet). The master face is swapped back onto each front candidate and judged by two networks. They are made in
    bible/pending (the lock is not touched) and shown as WAITING on the character sheets; after a person approves:
    accept_bodies, then renew the bible lock. Background job (GPU). view "back" or "front" makes only that one;
    view="back" with force=True redoes a back master (front details drawn on the back) without touching the front
    master every still is placed from. An animal ("kind": "animal") needs no "legs" and also gets view "side"; a
    character or costume with "face": false has no face swap: its front is judged BY EYE (the first whole of three
    candidates), its back (and side) BY LOOK against the front; the sheet says which."""
    return _job("bodies", ["-m", "consistency.bible", _film(film), "bodies", *(characters or []), *(["--costume", costume] if costume else []), *(["--view", view] if view else []), *(["--force"] if force else [])], " ".join(characters or ["all"]))


@mcp.tool()
def accept_bodies(film: str, characters: list[str] | None = None, costume: str = "", pick: int = -1, view: str = "", by: str = "") -> dict:
    """After a person approved the WAITING full-length pictures on the character sheets: make them masters. Until then
    they sit in bible/pending and no still uses them. Afterwards renew the bible lock. pick N (with one character, one
    costume and `by`, the person's name): accept candidate N of a build by eye, also one that failed its score
    (bible/pending/<CHAR>/body_<costume>[_back|_side].cand<N>.png; view "back" for a back one, "side" for an animal's side); the state records who."""
    if pick >= 0:
        return _run(["-m", "consistency.bible", _film(film), "accept-bodies", *(characters or []), *(["--costume", costume] if costume else []), "--pick", str(pick), *(["--view", view] if view else []), *(["--by", by] if by else [])], timeout=600)
    return _run(["-m", "consistency.bible", _film(film), "accept-bodies", *(characters or []), *(["--costume", costume] if costume else [])], timeout=600)


@mcp.tool()
def replate_room(film: str, room: str, view: str = "front", variant: str = "master", tries: int = 2, look: str = "text", style_from: str = "", seed: int = -1) -> dict:
    """Remake a room's photo plate FROM the scaled blockout. look "text" (default): the grey still is the only picture
    and materials and light come in words from the plan's "look" fields, so nothing from an old plate can be copied in.
    look "plate" adds the old plate (or style_from "loc:ID") as a second picture: only for comparison, it copies
    contents too. Works for a view with no bible location yet. Writes a candidate and an overlay with the blockout's
    edges drawn on it; nothing in the bible changes. Count doors, handles and furniture against the grey still, then
    `adopt_plate`. Background job (GPU image edit)."""
    args = ["-m", "consistency.blockout", _film(film), "replate", room, view, "--variant", variant, "--tries", str(tries), "--look", look]
    if style_from: args += ["--style-from", style_from]
    if seed >= 0: args += ["--seed", str(seed)]      # every run makes NEW attempts by itself; a seed picks where to start
    return _job("replate", args, f"{room}/{view} {variant}")


@mcp.tool()
def adopt_plate(film: str, room: str, view: str = "front", variant: str = "master", force: bool = False, variants: bool = True, attempt: int = -1) -> dict:
    """Make an approved replate candidate the location master (the old plate is kept in blockouts/scaled/replaced). A
    view the bible does not have yet becomes a new location (bible.json, refs, the room's view in sets.json). With
    `variants` the location's other versions (night ...) are remade from the new master (GPU image edits), so day and
    night share one geometry. Only after a person has looked at the overlay. The bible lock (and the set lock for a
    new view) must then be renewed and the stills on that plate rebuilt. Background job."""
    return _job("adopt", ["-m", "consistency.blockout", _film(film), "adopt", room, view, "--variant", variant, *(["--force"] if force else []), *([] if variants else ["--no-variants"]), *(["--attempt", str(attempt)] if attempt >= 0 else [])], f"{room}/{view} {variant}")


# ── sets: the house ──────────────────────────────────────────────────────────
@mcp.tool()
def watch_set(film: str) -> dict:
    """The house as the bible has it: every room with its ID (SET/ROOM), the exits that join the rooms, the locked views
    of each room, and the fixtures and props that belong in each room. Open the sheet under look_at to see the boxes."""
    return _run(["-m", "consistency.watch", "sets", _film(film)])


@mcp.tool()
def watch_room(film: str, image_or_clip: str, room: str, view: str = "front", variant: str = "") -> dict:
    """Is this still or take the room it should be (room = "HAVELI/KITCHEN"), and is every fixture and prop where the
    room master has it? Per item: present, hidden (someone stands in front), out_of_frame, unclear, or changed. A fire or
    lamp marked lit must still be burning. Advisory for small items in dark or blurred frames: check those by eye."""
    return _run(["-m", "consistency.watch", "room", _film(film), str(Path(image_or_clip).expanduser()), room, view] + ([variant] if variant else []), timeout=300)


@mcp.tool()
def add_room_view(film: str, room: str, name: str, yaw: float, pitch: float = 0.0, source_view: str = "front", variant: str = "master") -> dict:
    """Make a new locked view of a room (the reverse angle, the left wall) as an angle reshoot of an existing locked
    view. A view is made ONCE: what it shows becomes the truth for that side of the room. Afterwards list its items in
    bible/sets.json and re-lock the sets. Background job."""
    return _job("room_view", ["-m", "consistency.sets", _film(film), "view", room, name, "--yaw", str(yaw), "--pitch", str(pitch), "--from", source_view, "--variant", variant], f"{room}/{name}")


@mcp.tool()
def watch_final(film: str, scene: str, tag: str = "cut") -> dict:
    """Check a FINISHED edit join by join, on the file itself: repeated frames, a jump at the join, a change of detail,
    brightness or colour across it, and the sound level. Run it after every assemble; a continuous take is only done
    when this is clean."""
    return _run(["-m", "consistency.watch", "final", _film(film), scene, tag], timeout=300)


# ── jobs ─────────────────────────────────────────────────────────────────────
@mcp.tool()
def job_status(job_id: str, tail: int = 25) -> dict:
    """State of a background job and the last lines of its log (noise removed)."""
    mp = JOBS / f"{job_id}.json"
    if not mp.exists():
        return {"ok": False, "summary": f"no job {job_id}", "problems": ["unknown job id"], "next_actions": ["jobs()"]}
    m = json.loads(mp.read_text()); running = _alive(m["pid"])
    lines = [l for l in Path(m["log"]).read_text(errors="replace").splitlines() if l.strip() and not any(n in l for n in NOISE)]
    err = any("Traceback" in l for l in lines)
    return {"ok": not err, "job_id": job_id, "kind": m["kind"], "state": "running" if running else ("failed" if err else "done"), "started": m["started"], "note": m.get("note"),
            "summary": f"{m['kind']} {'running' if running else ('FAILED' if err else 'done')}", "log_tail": [l[:400] for l in lines[-tail:]],
            "next_actions": [] if running else ["watch_scene / watch_bible to see the result"]}


@mcp.tool()
def jobs(limit: int = 10) -> dict:
    """Recent background jobs, newest first."""
    out = []
    for mp in sorted(JOBS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        m = json.loads(mp.read_text()); out.append({"job_id": m["job_id"], "kind": m["kind"], "note": m.get("note"), "started": m["started"], "running": _alive(m["pid"])})
    return {"ok": True, "jobs": out, "summary": f"{sum(1 for j in out if j['running'])} running"}


if __name__ == "__main__":
    mcp.run()
