"""Render takes for a scene with LTX (or MiniMax-H3: "video_model" / bible.json "models") and keep ONLY a take that passes QC. Hard fail, no fallback.

usage: python -m consistency.takes <project> <SCENE> [SHOT ...] [--takes N] [--redo]
Per shot: render seed -> QC against the masters -> stop at the first clean pass.
  accepted      a take passed every check (flags, if any, still need the reviewer's sign-off on the scene sheet)
  blocked       no take passed after N takes -> NOTHING is linked; the shot is flagged for a person in qc/flags.json
The old runner picked the best FAILED take when all takes failed. This one never does.
"""
import json, pathlib, shutil, subprocess, sys, time
import httpx
from . import cfg
from .bible import BibleError, sha
from .heavy import heavy
from .scene import Scene
from .shotqc import qc_take
from . import stills as stills_mod
from . import layout
from . import finish as finish_mod


SOFT = ("checked by eye", "clothing colours change", "possible extra hand in 1/")      # properties of the shot (or a one-frame blip), not worth another take
LTX_ONLY = {"control": "a layout control clip (ltx-2-mlx ic-lora)", "keyframes": "middle keyframes (--image at a frame)"}      # what only the LTX command line takes
H3_SIZE = (896, 512)      # the canvas H3 is asked for: content-studio's H3_SIZES["landscape"], the only size H3 has been run at on this machine (18 Nov 2026: 1024x576 never was); normalise() scales the result to cfg.W x cfg.H


def video_model(scene, shot):
    """The video model a shot is rendered with: its own "video_model", else the film's (bible.json "models"), else ltx.
    A shot on h3 that needs something only the LTX command line has is refused here, before anything is spent.
    -> short name; ValueError for an unknown name (with the known ones) or an LTX-only feature on h3"""
    vm = cfg.model_name("video", shot.get("video_model") or scene.bible.models["video"])
    bad = [f'{what} ("{k}")' for k, what in LTX_ONLY.items() if shot.get(k)] if vm == "h3" else []
    if bad:
        raise ValueError(f"shot {shot.get('id')}: the video model h3 cannot take {' or '.join(bad)}: only LTX has it. Put \"video_model\": \"ltx\" on this shot, or take it off")
    return vm


END_TAIL = 8      # frames rendered past an end anchor and cut off: the anchored frame jumps back to the start still (frame 119 -> 120 changed 9.7 to 18 grey levels against 0.3 to 1.3 elsewhere; both people of A02 back in their start poses, 19 Nov 2026)
ANCHOR_DEFAULT = {"frames": ["end"], "strength": 0.4}      # a held talk shot's start still pinned again lightly at its last frame only, with overscan where the still allows it (19 Nov 2026, docs/STAGE.md "Anchors", "Overscan"). Middle + end at 0.7 held the camera and froze the people (listeners 5-8 -> 0.1-0.5); overscan alone let B03 push in x1.30-1.56 (refused, 3 of 3); end-only 0.4 with overscan held B03 at 0.999 with 91% of the old take's body motion


def anchor_of(scene, shot):
    """The start still pinned again at later frames of a take, so the video model cannot carry the camera away from it.
    "anchor" on the shot: {"frames": [60, 120], "strength": 0.5} (frames: pixel frame numbers, or "middle" / "end"),
    false to switch it off. Without it a shot the hold applies to (a staged still, people held, camera locked) gets
    ANCHOR_DEFAULT when it is a "talk" shot; any other shot none. Never with an end_still of another picture,
    keyframes, a layout clip or h3. Why only talk by default (19 Nov 2026): on A03 (a beat, the boy is to pick the doll
    up) the anchor at 0.7 held the camera and the doll, and the boy never picked it up: he stepped toward the window
    and was back in his start pose at frames 48 and 96. A held shot where someone must DO something asks for it itself.
    A shot rendered with overscan (consistency.overscan) gets the same light end anchor (19 Nov 2026): the old anchor held the
    camera and froze the people with it (head motion 9.6 -> 4.3, listeners 5-8 -> 0.1-0.5); with overscan the hold takes
    the camera back without a border reaching anyone, and the light end anchor stops the push-in beyond x1.30 that overscan alone cannot take back. An "anchor" written on the shot is still used.
    -> {"frames": [int, ...], "strength": float} or None"""
    from . import overscan
    a = shot.get("anchor")
    if a is False or a is None and not (hold_applies(scene, shot) and shot.get("kind", "beat") == "talk"): return None
    if shot.get("control") or shot.get("keyframes") or (shot.get("end_still") and shot["end_still"] != shot.get("still")): return None
    a = dict(ANCHOR_DEFAULT, **(a if isinstance(a, dict) else {})); n = int(shot["frames"]); fr = []
    for f in a["frames"]:
        k = (n - 1) // 2 if f == "middle" else n - 1 if f == "end" else int(f)
        if not 0 < k < n: raise ValueError(f"shot {shot.get('id')}: anchor frame {f} is outside the take (1 to {n - 1})")
        fr.append(k)
    s = float(a["strength"])
    if not 0 < s <= 1: raise ValueError(f"shot {shot.get('id')}: anchor strength {s} must be over 0 and at most 1")
    return {"frames": sorted(set(fr)), "strength": s}


def render(scene, shot, seed, out, log=print):
    """One LTX (or h3) take of a shot into `out`. With overscan (consistency.overscan) the take is rendered on the wider
    render still at its size (the start still, an end still or keyframe that is the start still, and an anchor all use
    it); the hold cuts it back to the frame. -> (ok, seconds)"""
    if video_model(scene, shot) == "h3":
        return render_h3(scene, shot, seed, out, log)
    from . import overscan
    ov = overscan.prepare(scene, shot, log); W_, H_ = (ov["box"][2], ov["box"][3]) if ov else (cfg.W, cfg.H)
    pic = lambda n: pathlib.Path(ov["files"]["still"]) if (ov and n == shot["still"]) else scene.still_path(n)      # the start still (and the same picture as end still or keyframe): the wide render still
    an = anchor_of(scene, shot); n = int(shot["frames"])
    tail = END_TAIL if (an and (n - 1) in an["frames"] and not shot.get("end_still")) else 0      # an anchor on the last frame snaps it back to the still: render past it and cut the extra off
    common =["--model", str(cfg.LTX_PACK), "--prompt", shot["prompt"], "--height", str(H_), "--width", str(W_), "--frames", str(n + tail),
              "--frame-rate", str(cfg.FPS), "--seed", str(seed), "-o", str(out)]
    if shot.get("control"):      # the take follows a grey layout clip (camera, framing, movement); the still sets who and how it looks
        ctrl = layout.prepare(scene, shot, log)
        cmd = ["uv", "run", "ltx-2-mlx", "ic-lora", *common, "--lora", str(layout.LORA), "1.0", "--video-conditioning", str(ctrl), str(shot.get("control_strength", 1.0))]
    else:
        cmd = ["uv", "run", "ltx-2-mlx", "generate", "--distilled", *common]
    cmd += ["--image", str(pic(shot["still"])), "0", "1.0"]
    if shot.get("end_still"):
        cmd += ["--image", str(pic(shot["end_still"])), str(shot["frames"] - 1), str(shot.get("end_strength", 1.0))]
    for kf in shot.get("keyframes", []):   # optional middle anchors: {"still": NAME, "frame": 24, "strength": 0.8}
        cmd += ["--image", str(pic(kf["still"])), str(kf["frame"]), str(kf.get("strength", 1.0))]
    for f in (an or {}).get("frames", []):      # the start still again at reduced strength: the camera is held to it (anchor_of)
        if shot.get("end_still") and f == shot["frames"] - 1: continue      # an end_still of the same picture already pins the last frame
        cmd += ["--image", str(pic(shot["still"])), str(f + tail if f == n - 1 else f), str(an["strength"])]
    if an: log(f"[take] {shot['id']} seed {seed}: start still anchored at frames {an['frames']}, strength {an['strength']}")
    if ov: log(f"[take] {shot['id']} seed {seed}: overscan: rendered {W_}x{H_} on the staged picture round the frame (x{ov['zoom'][0]:.2f} across, x{ov['zoom'][1]:.2f} down); cut back to the frame after the hold")
    t = time.time()
    with heavy("ltx", log):
        rc = subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(scene.D / "logs" / f"ltx_{out.stem}.log", "w"), stderr=subprocess.STDOUT).returncode
    if rc == 0 and out.exists() and tail:
        cut_tail(out, n); log(f"[take] {shot['id']} seed {seed}: rendered {tail} frames past the end anchor and cut them off (the anchored last frame snaps back to the still)")
    return rc == 0 and out.exists(), time.time() - t


def cut_tail(clip, frames):
    """Keep the first `frames` frames of a take (and its sound to the same length), in place."""
    secs = frames / cfg.FPS; tmp = clip.with_name(clip.stem + ".tail.mp4")
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(clip), "-map", "0:v:0", "-map", "0:a:0?", "-frames:v", str(frames), "-af", f"atrim=end={secs:.6f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(clip)


H3_FPS = 24      # mlx-serve's MiniMax-H3 answers at 24 fps (its complete event carries "fps"; content-studio falls back to 24)


def h3_request(scene, shot, seed):
    """The body for mlx-serve's /v1/video/generations, in the order content-studio's generate_video builds it for engine
    h3 (model, prompt, width, height, num_frames, turbo, seed, first_frame_image, then stream), plus last_frame_image
    (the shot's end_still), which mlx-serve's own help names for H3 ("first_frame_image / last_frame_image").
    Images go as base64 of the PNG file, as content-studio's _b64_file sends them. -> dict"""
    import base64
    w, h = H3_SIZE
    body = {"model": cfg.model_id("video", "h3"), "prompt": shot["prompt"], "width": w, "height": h,
            "num_frames": int(round(shot["frames"] / cfg.FPS * H3_FPS)), "turbo": True, "seed": int(seed)}
    body["first_frame_image"] = base64.b64encode(scene.still_path(shot["still"]).read_bytes()).decode()
    if shot.get("end_still"):
        body["last_frame_image"] = base64.b64encode(scene.still_path(shot["end_still"]).read_bytes()).decode()
    body["stream"] = True
    return body


def _h3_complete(body, logf):
    """POST with stream:true and return the final `complete` event (content-studio's _post_sse, without asyncio)."""
    with httpx.stream("POST", f"{cfg.MLX_API}/v1/video/generations", json=body, timeout=httpx.Timeout(3600, connect=10)) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"mlx-serve /v1/video/generations HTTP {r.status_code}: {r.read()[:500]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "progress":
                logf.write(json.dumps({k: v for k, v in ev.items() if k not in ("type", "preview")}) + "\n"); logf.flush()
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("message") or ev.get("error") or json.dumps(ev)[:500])
            elif ev.get("type") == "complete":
                return ev
    raise RuntimeError("stream ended without a complete event")


def _h3_save(ev, raw):
    """The complete event (raw rgb8 frames + s16le PCM, both base64) encoded as an H.264/AAC MP4, as content-studio's
    _save_video does. -> what came back (size, fps, frames, sound)"""
    import base64, tempfile
    if ev.get("format") != "rgb8" or not isinstance(ev.get("data"), str):
        raise RuntimeError(f"unrecognised video response: { {k: v for k, v in ev.items() if not isinstance(v, str) or len(v) < 100} }")
    w, h, fps = ev["width"], ev["height"], ev.get("fps", H3_FPS); got = {"width": w, "height": h, "fps": fps, "frames": ev.get("frames"), "sound": False}
    with tempfile.TemporaryDirectory(dir=raw.parent) as td:
        fr = pathlib.Path(td) / "frames.rgb"; fr.write_bytes(base64.b64decode(ev["data"]))
        cmd = [cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(fr)]
        if isinstance(ev.get("audio_data"), str) and ev["audio_data"]:
            pcm = pathlib.Path(td) / "audio.pcm"; pcm.write_bytes(base64.b64decode(ev["audio_data"]))
            cmd += ["-f", "s16le", "-ar", str(ev.get("audio_sample_rate", 32000)), "-ac", str(ev.get("audio_channels", 2)), "-i", str(pcm), "-c:a", "aac", "-b:a", "192k", "-shortest"]
            got.update(sound=True, sample_rate=ev.get("audio_sample_rate", 32000), channels=ev.get("audio_channels", 2))
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(raw)]
        subprocess.run(cmd, check=True)
    return got


def normalise(src, dst, frames, log=print):
    """Any clip made into what an LTX take is, so hold, face-first, the checks and finish read the same kind of file:
    H.264 yuv420p at cfg.W x cfg.H (scaled to cover, centre-cropped), cfg.FPS, exactly `frames` frames (a longer clip is
    trimmed, a shorter one holds its last frame), and its sound as AAC 48 kHz stereo cut or padded with silence to the
    same length. (An LTX take, measured 18 Nov 2026 on Flat 1104 A03: h264 High yuv420p 1024x576 24 fps 97 frames,
    AAC LC 48 kHz stereo; the later steps read the sound through ffmpeg at 48 kHz / 16 kHz and copy it with "1:a?".)
    A clip without sound gets none (the presence and sound checks then say the take has no sound). -> probe of dst"""
    secs = frames / cfg.FPS
    has_a = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip())
    vf = (f"fps={cfg.FPS},scale={cfg.W}:{cfg.H}:force_original_aspect_ratio=increase:flags=lanczos,crop={cfg.W}:{cfg.H},setsar=1,"
          f"tpad=stop_mode=clone:stop={frames},trim=end_frame={frames},setpts=PTS-STARTPTS")
    cmd = [cfg.FF, "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-vf", vf, "-frames:v", str(frames), "-r", str(cfg.FPS),
           "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "16"]
    cmd += (["-map", "0:a:0", "-af", f"aresample=48000,apad=whole_dur={secs:.6f},atrim=end={secs:.6f},asetpts=PTS-STARTPTS", "-ac", "2", "-ar", "48000", "-c:a", "aac", "-b:a", "192k"]
            if has_a else ["-an"])
    subprocess.run(cmd + ["-movflags", "+faststart", str(dst)], check=True)
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_read_frames,sample_rate,channels",
                                    "-of", "json", str(dst)], capture_output=True, text=True).stdout or "{}")
    v = next((s for s in pr.get("streams", []) if s.get("codec_type") == "video"), {}); a = next((s for s in pr.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {"size": f"{v.get('width')}x{v.get('height')}", "fps": v.get("r_frame_rate"), "frames": int(v.get("nb_read_frames") or 0),
            "sound": {"sample_rate": a.get("sample_rate"), "channels": a.get("channels")} if a else None}


def render_h3(scene, shot, seed, out, log=print):
    """One take with MiniMax-H3 inside mlx-serve: first frame = the shot's start still, last frame = its end_still when
    it has one, the prompt as it is, the length from shot["frames"]. What H3 returns is kept as clips/_raw/<take>.h3.mp4
    (with <take>.h3.json: what was asked and what came back) and normalised to an LTX-shaped take (normalise).
    The lock is heavy("h3"): every other studio model unloaded, H3 kept if it is loaded, and the take starts only when
    the 70 GB H3 fits in memory (otherwise it fails saying what holds the rest). -> (ok, seconds)"""
    t = time.time(); body = h3_request(scene, shot, seed); rawd = out.parent / "_raw"; rawd.mkdir(exist_ok=True)
    raw = rawd / (out.stem + ".h3.mp4"); rec_p = rawd / (out.stem + ".h3.json")
    asked = {k: (f"<{len(v)} base64 chars>" if k.endswith("_image") else v) for k, v in body.items()}
    with open(scene.D / "logs" / f"h3_{out.stem}.log", "w") as lf:
        lf.write(json.dumps({"asked": asked}) + "\n"); lf.flush()
        try:
            with heavy("h3", log):
                ev = _h3_complete(body, lf)
            got = _h3_save(ev, raw)
            norm = normalise(raw, out, shot["frames"], log)
        except Exception as e:
            lf.write(f"FAILED: {type(e).__name__}: {e}\n"); log(f"[take] {shot['id']}: h3 render failed: {type(e).__name__}: {e}")
            return False, time.time() - t
        rec = {"asked": asked, "got": got, "normalised": norm, "seconds": round(time.time() - t)}
        if got.get("frames") and got["frames"] != shot["frames"]:
            rec["note"] = (f"H3 returned {got['frames']} frames for {shot['frames']} asked: " + ("trimmed" if got["frames"] > shot["frames"] else "the last frame held")
                           + (" (the end_still is H3's LAST frame, so a trimmed take does not end on it)" if shot.get("end_still") and got["frames"] > shot["frames"] else ""))
            log(f"[take] {shot['id']}: {rec['note']}")
        rec_p.write_text(json.dumps(rec, indent=1)); lf.write(json.dumps(rec) + "\n")
    return out.exists() and norm["frames"] == shot["frames"], time.time() - t


def turn_spec(shot):
    """The "turn" switch of a shot (also spelled "facefix_before_qc"): true, a list of characters, or
    {"chars": [...], "model": "hyperswap", "detail": 0.8}. The model is "auto" unless the shot names one: each
    character gets the candidate swap the independent scorer rates highest on this take (facefix._choose). -> dict or None"""
    v = shot.get("turn", shot.get("facefix_before_qc"))
    if not v: return None
    d = {"model": "auto", "detail": 0.8, "chars": None, "kind": "turn", "repair": REPAIR_BAR}
    if isinstance(v, dict): d.update(v)
    elif isinstance(v, (list, tuple)): d["chars"] = list(v)
    if d.get("repair") is False: d["repair"] = None
    return d


REPAIR_BAR = 0.45      # consistency.facelock.REPAIR_BAR: a readable face frame under this on the independent scorer is repaired after the lock


def lock_spec(scene, shot):
    """The face lock of a shot (19 Nov 2026): the master face put on every frame where it shows, BEFORE the take is
    judged (face_first), then the speaker's mouth kept moving and the frames the lock did not hold repaired
    (consistency.facelock). Two switches:
      "turn": someone turns from a back view to the camera (turn_spec; detail 0.8 unless the shot says);
      "facelock": people who face the camera. true, a list of characters, or {"chars", "model", "detail", "repair"};
                  false switches it off. Without the key it is ON for a shot that starts on a staged still in which
                  someone faces the camera: the video model keeps a face for a second and then redraws it (V1_ARRIVAL
                  A02: the mother 0.53 on frame 0, 0.05 to 0.37 from frame 8 on), and a face 60 to 80 px wide is
                  too small for the main identity check, so nothing caught it. Detail 0.0, as the staged still's own
                  face lock uses on a face of this size.
    "repair": the bar of the frame-by-frame repair (0.45), or false for none.
    -> dict {"kind", "model", "detail", "chars", "repair"} or None"""
    ts = turn_spec(shot)
    if ts: return ts
    v = shot.get("facelock")
    if v is False: return None
    facing = [c for c, x in scene.shot_chars(shot).items() if x.get("face", True)]
    if v is None:
        st = scene.spec.get("stills", {}).get(shot.get("still") or "", {})
        if st.get("recipe") != "stage" or not facing: return None
        v = True
    d = {"model": "auto", "detail": 0.0, "chars": None, "kind": "facelock", "repair": REPAIR_BAR}
    if isinstance(v, dict): d.update(v)
    elif isinstance(v, (list, tuple)): d["chars"] = list(v)
    if not d["chars"]: d["chars"] = facing
    if d.get("repair") is False: d["repair"] = None
    return d


def turn_chars(scene, shot, ts):
    """Who a turn shot's master face goes onto: the characters the shot names in "turn"; otherwise everyone the start
    picture has turned away from the camera (face false, and a "why" that does not say the face is merely small; no
    "why" at all is the old meaning of face false, a back view), and everyone already facing the camera, whose face
    must stay the master's. In the order the shot's cast has them, once each. (18 Nov 2026, P4_TURN T01: the still
    recorded NAINA as turned away, only people facing the camera were taken, the face went onto nobody over 121
    frames, her identity was not judged either, and a take with a stranger's face was accepted.) -> [char ids]"""
    cast = scene.shot_chars(shot)
    if ts.get("chars"):
        blind = [c for c in dict.fromkeys(ts["chars"]) if scene.face_of(c, cast.get(c)).get("why") == "no face"]      # 18 Nov 2026: a face that cannot be read cannot be locked
        if blind: raise ValueError(f"\"turn\" names {', '.join(blind)}, who {'has' if len(blind) == 1 else 'have'} no readable face in this shot (bible.json \"face\": false or \"kind\": \"animal\"): a face that cannot be read cannot be locked. Take {'them' if len(blind) > 1 else blind[0]} out of \"turn\"")
        return list(dict.fromkeys(ts["chars"]))
    def away(v):      # stage: "small in this frame", blockout: "too small in this frame". Someone lying down does not turn to the camera: name them in "turn" if they do. No readable face at all ("no face", 18 Nov 2026): never
        why = str(v.get("why") or "").lower(); return not v.get("face", True) and "small" not in why and "lying" not in why and why != "no face"
    return [c for c, v in cast.items() if v.get("face", True) or away(v)]


def turn_shot(scene, shot, ts):
    """The shot as the checks of a turn shot read it: a copy whose "chars" says face true for every turn character
    (other keys the shot gave them are kept), so the identity check measures them on the frames where the face shows.
    The scene file and the scene's own shot are never changed; take_tag reads nothing that differs. -> dict"""
    given = shot.get("chars") or {}
    return dict(shot, chars={**given, **{c: dict(given.get(c) or {}, face=True) for c in turn_chars(scene, shot, ts)}})


def _place(scene, shot, view=None):
    """Where the layout puts each person's eyes, frame by frame, or None when the shot has no scaled layout. view: the
    tighter view a held take was framed to (consistency.hold.view_of): the eyes are where that picture has them."""
    from . import scale
    side = scale.sidecar(scene, shot, make=False, view=view)
    if not side or not side.get("frames") or side.get("_stale"): return None
    if side.get("_no_control") and not side.get("_still"): return None      # nothing drives the take and people move: the layout says nothing after the start
    # (a staged still, or a blocking that stands still, without a layout clip: people stay where the start picture has them, so their places hold)
    ks = sorted(int(k) for k in side["frames"])
    def at(i):
        sn = side["frames"][str(min(ks, key=lambda k: abs(k - i)))]
        return {c: (v["eye"][0], v["eye"][1], v.get("ipd_px")) for c, v in sn["people"].items() if v.get("in_front")}
    return at


def hold_applies(scene, shot):
    """A shot that starts on a staged still, whose people stay where the still has them, filmed by a camera that does
    not move: the take is held on that still (consistency.hold). "camera": "free" on the shot switches it off."""
    st = scene.spec.get("stills", {}).get(shot.get("still") or "", {})
    same = lambda n: not n or n == shot.get("still")      # an end picture or a keyframe that is the start still itself pins the same view: still held (19 Nov 2026)
    return (st.get("recipe") == "stage" and shot.get("staging", "held") == "held" and shot.get("camera") != "free" and not shot.get("control")
            and same(shot.get("end_still")) and all(same(k.get("still")) for k in shot.get("keyframes", [])))


def _aside(p):
    """p renamed to <name>.stale-<unix time>, so nothing is deleted (a name already taken gets a counter). -> new path"""
    t = int(time.time()); q = p.with_name(f"{p.name}.stale-{t}"); k = 1
    while q.exists(): q = p.with_name(f"{p.name}.stale-{t}-{k}"); k += 1
    p.rename(q); return q


def hold_take(scene, shot, out, log=print):
    """The rendered take held on its start still: the camera taken back, the room put back where the take changed it.
    The raw render is kept as clips/_raw/<name>.unheld.mp4 and the held clip takes its place. -> report (also kept
    beside the raw render, with "held_sha", the held clip's sha), with "ok": False when the take had wandered too far to
    be held (it then fails). A hold that is redone (its record deleted) starts again from the raw render, never from the
    clip in clips/, which a face swap may have changed since; and a face swap made on the earlier held clip
    (_raw/<name>.mp4 and <name>.facefix.json) is moved aside (<name>.stale-<unix time>), so face_first swaps the new one.
    The hold is given the still's horizon (its plate's calibration through the still's frame: a camera that travelled
    fails) and the living parts of the picture ("alive" on the shot, else the still, else the location in bible.json),
    read from the scene now, so a declaration added after the still was staged counts; the still's own is kept as
    stills/<STILL>.alive.png, a shot's own as clips/_raw/<take>.alive.png."""
    from . import hold, stage
    import cv2
    rawd = out.parent / "_raw"; rawd.mkdir(exist_ok=True); raw = rawd / (out.stem + ".unheld.mp4"); rp = rawd / (out.stem + ".hold.json")
    if raw.exists() and rp.exists(): return dict(json.loads(rp.read_text()), again=True)
    src = raw if raw.exists() else out
    from . import overscan
    sp = scene.still_path(shot["still"]); rm = sp.with_name(f"{shot['still']}.room.png"); spec = scene.spec["stills"][shot["still"]]
    if not rm.exists():      # a still staged before the room picture was kept: it is the plate (cut to the still's frame), nothing is generated
        cv2.imwrite(str(rm), stage.room(scene, spec, shot["still"])[0])
    hz, hz_from = stage.horizon_of(scene, spec, shot["still"]); al = stage.alive(scene, spec, shot["still"], shot)
    ov = overscan.prepare(scene, shot, log) if _rendered_wide(src, scene, shot) else None      # an overscan take: held on the wide pictures, cut to the frame
    if ov: al_w = overscan.alive(scene, ov, shot); hz_w, _ = overscan.horizon(scene, ov)
    own = "alive" in shot; ap = (rawd / f"{out.stem}.alive.png") if own else sp.with_name(f"{shot['still']}.alive.png")
    if al is not None:
        old = cv2.imread(str(ap), cv2.IMREAD_GRAYSCALE) if ap.exists() else None
        if old is None or old.shape != al.shape or (old != al).any(): cv2.imwrite(str(ap), al)      # the picture beside the still is always what the hold used
    elif ap.exists() and not own: log(f"[take] {shot['id']}: nothing is alive in {shot['still']} now: its old living parts moved aside as {_aside(ap).name}")
    dt = shot.get("detail", "room")
    if dt not in ("room", "take"): raise ValueError(f"shot {shot['id']}: \"detail\" is {dt!r}; it is \"room\" (the default: where nobody is and nothing lives, the plate's fine detail) or \"take\" (the take's own everywhere)")
    tmp = out.with_suffix(".held.mp4")
    if ov:
        rep = hold.hold_clip(src, ov["files"]["still"], tmp, log=lambda *_: None, room=ov["files"]["room"], people=ov["files"]["people"], horizon=hz_w, alive=al_w, detail=dt, keep=ov["keep"])
        rep["overscan"] = {k: ov[k] for k in ("factor", "box", "keep", "zoom", "default")}
    else: rep = hold.hold_clip(src, sp, tmp, log=lambda *_: None, room=rm, people=sp.with_name(f"{shot['still']}.people.png"), horizon=hz, alive=al, detail=dt)
    rep["horizon_from"] = hz_from if hz is not None else f"none ({hz_from}): 0.5 of the height assumed"
    if al is not None: rep["alive_from"] = "the shot" if own else ("the still" if "alive" in spec else "the location")
    if rep.get("ok") and tmp.exists():
        if not raw.exists(): out.replace(raw)
        tmp.replace(out); rep["raw"] = f"_raw/{raw.name}"; rep["held_sha"] = sha(out)
        for old in (rawd / out.name, rawd / (out.stem + ".facefix.json")):      # a face swap of the previous held clip: it would be taken as done ("again") and the new clip left unswapped
            if old.exists(): log(f"[take] {shot['id']}: the face swap of the earlier hold moved aside as clips/_raw/{_aside(old).name}")
        fr_ = f", framed x{rep['view']['zoom']:.2f} tighter so that nobody stands in an uncovered border" if rep.get("view") else ""
        tv_ = f", near against far {rep['travel_rate_per_s'] * 100:+.1f}% a second" if rep.get("travel_rate_per_s") is not None else ", travel not measured"
        ov_ = f", rendered {rep['rendered'][0]}x{rep['rendered'][1]} round the frame and cut back to it" if rep.get("overscan") else ""
        log(f"[take] {shot['id']}: held on its start still{ov_} (the camera had gone x{rep['scale_far']}{tv_}, {rep['put_back_median'] * 100:.0f}% of the room put back{fr_}{', living parts kept' if rep.get('alive') else ''}); raw render kept as clips/_raw/{raw.name}")
    else:
        tmp.unlink(missing_ok=True); log(f"[take] {shot['id']}: could not be held on its start still: {rep.get('problem')}")
    rp.write_text(json.dumps(rep, indent=1)); return rep


def _rendered_wide(clip, scene, shot):
    """Was this take rendered with overscan: its picture is the overscan render size, not the film's. A take rendered
    before overscan existed (or with it off) is held as it always was. -> bool"""
    from . import overscan
    p = overscan.plan(scene, shot)
    if p is None: return False
    import cv2
    cap = cv2.VideoCapture(str(clip)); wh = (int(cap.get(3)), int(cap.get(4))); cap.release()
    return wh == (p["box"][2], p["box"][3])


def face_first(scene, shot, out, ts, log=print):
    """A shot in which someone turns from a back view to the camera: the start picture has no face, so the video model
    invents one (measured 0.13 against the master, Flat 1104 A05R, 17 Nov 2026) and no take can ever pass identity,
    which also means the finish step never gets to run on it. Here the master face goes onto the rendered take BEFORE
    it is judged. The raw render is kept in clips/_raw/ and the fixed clip takes its place, so everything after it
    (checks, chaining, the edit) reads the fixed clip. -> record of what was done"""
    from . import facefix as ff
    chars = turn_chars(scene, shot, ts)
    if not chars:      # nobody to put a face on: the swap is not run, and judge_face_first fails the take
        why = (f"the turn switch found nobody to put the master face on: the start picture {shot.get('still')} has nobody turned away from the camera "
               "or facing it (a face that is only small does not count). Name them on the shot: \"turn\": [\"NAME\"]")
        log(f"[take] {shot['id']}: {why}"); return {"chars": [], "faces_fixed": 0, "problem": why}
    from . import hold
    raw = out.parent / "_raw" / out.name; raw.parent.mkdir(exist_ok=True); rp = raw.parent / (out.stem + ".facefix.json"); hp = raw.parent / (out.stem + ".hold.json")
    held = json.loads(hp.read_text()).get("held_sha") if hp.exists() else None
    if raw.exists() and held and sha(raw) != held:      # the swap was made on the clip of an EARLIER hold (the hold was redone since): moved aside, the new held clip is swapped
        gone = [_aside(p_).name for p_ in (raw, rp) if p_.exists()]
        log(f"[take] {shot['id']}: the face swap was made on an earlier hold of this take: moved aside as {', '.join(gone)}")
        if sha(out) != held:
            why = f"the take {out.name} is not the clip its hold made (held_sha in {hp.name}): hold it again (delete clips/_raw/{hp.name})"
            log(f"[take] {shot['id']}: {why}"); return {"chars": chars, "faces_fixed": 0, "problem": why}
    if raw.exists():      # done on an earlier run: the saved record is used only when it is the swap the shot asks for now
        old = json.loads(rp.read_text()) if rp.exists() else None
        if old and old.get("chars") == chars and old.get("model") == ts["model"] and float(old.get("detail", -1)) == float(ts["detail"]) and old.get("repair_bar") == ts.get("repair"):
            return dict(old, again=True)
        why = ("no record of it was kept (made before records were kept)" if old is None else
               f"it was made for {old.get('chars')}, {old.get('model')}, detail {old.get('detail')}, repair {old.get('repair_bar')}; the shot now asks for {chars}, {ts['model']}, detail {ts['detail']}, repair {ts.get('repair')}")
        log(f"[take] {shot['id']}: the master face is put on again: {why}")
        back = out.with_suffix(".unfixed.mp4"); shutil.copyfile(raw, back); back.replace(out)      # the take back to the raw render (copied: the raw stays as it is)
    tmp = out.with_suffix(".ffx.mp4")
    rep = ff.fix_clip(out, tmp, scene.bible.gallery(), chars, ts["model"], float(ts["detail"]), log=lambda *_: None, place=_place(scene, shot, hold.view_of(out)), bible=scene.bible,
                      talkers=finish_mod.speakers(shot, chars), repair=ts.get("repair"))
    if not raw.exists(): out.replace(raw)      # the first time the take itself becomes the raw; a raw that exists is never written over
    tmp.replace(out)
    rec = {"raw": f"_raw/{raw.name}", "raw_sha": sha(raw), "kind": ts.get("kind", "turn"), "model": ts["model"], "detail": ts["detail"], "repair_bar": ts.get("repair"), "chars": chars,
           "frames": rep["frames"], "faces_fixed": rep["faces_fixed"], "by_char": rep.get("by_char"), "left_unfixed": rep.get("left_unfixed"), "matched_by": rep.get("matched_by")}
    if rep.get("lock"): rec["lock"] = rep["lock"]      # "model" stays the one the shot asks for ("auto"); what was chosen for each person is here
    if rep.get("repair"): rec["repair"] = rep["repair"]      # per person: scores before / after, the swap kept, the mouth, the frames repaired
    rp.write_text(json.dumps(rec, ensure_ascii=False, indent=1))      # last: a crash before it leaves a raw with no record, and the next run swaps again
    how_ = ", ".join(f"{c} {v['model']}/{v['source']}" for c, v in (rep.get("lock") or {}).items()) or ts["model"]
    log(f"[take] {shot['id']}: master face put on before the checks ({rep['faces_fixed']} faces over {rep['frames']} frames, {how_}, detail {ts['detail']}); raw render kept as clips/_raw/{raw.name}")
    return rec


def unturned(done):
    """A turn shot whose master face went onto no frame at all for a turn character, or onto nobody: the take was never
    fixed, and the face in it is the one the video model invented. -> fail texts"""
    if done.get("problem"): return [done["problem"]]
    bc = done.get("by_char")
    sw = "face lock" if done.get("kind") == "facelock" else "turn switch"
    return [f"{c}: the {sw} put the master face on no frame: no face was found where the start picture has {c}" + (" (did they turn to the camera at all?)" if sw == "turn switch" else "")
            for c in done.get("chars") or [] if ((bc or {}).get(c, 0) if bc is not None else done.get("faces_fixed")) == 0]


def judge_face_first(scene, shot, out, r, done):
    """What a face-first take must pass on top of the normal checks (which run on the fixed clip at their normal bars).
    The swap is built on the same kind of network as the identity check, so that check alone would be marking its own
    homework: a second, independent network (glintr100) must agree, on the frames where the face is turned to the
    camera. And the fixed clip must still be the same performance as the raw one: faces where they were, the size they
    were, and the speaker's mouth moving as it did. -> r with "face_first" added and any extra fails"""
    import numpy as np, cv2
    from . import facefix as ff, facelock
    T = scene.T; g = scene.bible.gallery(); chars = done["chars"]; fails, flags = list(r["fails"]), list(r["flags"]); info = dict(done); normal = {}
    fails += unturned(done)      # 18 Nov 2026, P4_TURN T01: "0 faces over 121 frames" was accepted
    for c in chars:      # the master face must be on every frame that shows a face of this person, not on a handful (18 Nov 2026: 2 to 57 of 121)
        fx, ms = (done.get("by_char") or {}).get(c), (done.get("left_unfixed") or {}).get(c)
        if fx is not None and ms and ms >= 6 and ms > 0.25 * (fx + ms): fails.append(f"{c}: the master face went onto {fx} frames, but {ms} more frames show a face that fits {c} and were left as the model drew them")
    for c in chars:      # the normal bar, whatever "id_min" the shot was given to get past the invented face: with the master face on, it has to hold
        ids = (r.get("ids") or {}).get(c) or {}; normal[c] = T["id_close"] if (ids.get("w") or 0) >= T["close_px"] else T["id_medium"]
        if ids.get("p20") is not None and round(ids["p20"], 2) < round(normal[c], 2) and not any(f.startswith(f"{c}: identity") for f in fails):
            fails.append(f"{c}: identity {ids['p20']:.2f} < {normal[c]:.2f} against the master (a take with the master face put on is held to the normal bar: take \"id_min\" off the shot)")
    try:
        if (cfg.FACEFIX / "glintr100.onnx").exists():
            from . import hold
            means = {c: ff.glint_gallery(scene.bible.gallery_images(c)) for c in chars}; place = _place(scene, shot, hold.view_of(out)); cap = cv2.VideoCapture(str(out)); W, H = int(cap.get(3)), int(cap.get(4)); sims = {c: [] for c in chars}; small = {c: [] for c in chars}; widths = {c: [] for c in chars}; prev = {}; seen_ = {}; i = 0
            while True:
                ok, fr = cap.read()
                if not ok: break
                if i % 3 == 0:
                    dets = ff.detect_kps(fr); ex = place(i) if place else None
                    got = ff.place_follow(dets, {c: e for c, e in ex.items() if c in chars}, W, H, {c: v for c, v in seen_.items() if i - v[0] <= 12})[0] if ex else ff.track_assign(dets, g, chars, prev)      # as the lock matched them: the face each person had, then place
                    if ex and any(got.get(c) is None for c in chars):      # by likeness and the last frame's box where the layout no longer finds them (a camera that pushed in)
                        taken = {id(v) for v in got.values() if v is not None}; miss = [c for c in chars if got.get(c) is None]
                        got.update({c: v for c, v in ff.track_assign([d for d in dets if id(d) not in taken], g, miss, prev).items() if v is not None})
                    prev = {c: v for c, v in got.items() if v is not None} or prev; seen_.update({c: (i, v) for c, v in got.items() if v is not None})
                    for c, f in got.items():
                        if f is None or c not in sims: continue
                        le, re_, nose = f["kps"][0], f["kps"][1], f["kps"][2]; ipd = float(np.linalg.norm(re_ - le)); w = (f["box"][2] - f["box"][0]) * 1024.0 / W; widths[c].append(w)
                        if abs((nose[0] - (le[0] + re_[0]) / 2) / (ipd + 1e-6)) >= 0.25: continue      # turned to the camera only
                        s_ = None
                        if ipd >= 22: s_ = float(ff._glint(fr, f["kps"]) @ means[c]); sims[c].append(s_)      # large enough to read
                        if facelock.SMALL_PX <= w < T["id_px"]: small[c].append(s_ if s_ is not None else float(ff._glint(fr, f["kps"]) @ means[c]))
                i += 1
            cap.release(); info["second_scorer"] = {}; info["small_faces"] = {}
            for c in chars:
                need = normal[c]
                if len(sims[c]) < 4:
                    if len(small[c]) < 8: flags.append(f"{c}: the second face scorer had only {len(sims[c])} frames with the face turned to the camera")      # a small face it read on 8+ frames is judged below
                    info["second_scorer"][c] = {"n": len(sims[c])}
                else:
                    p20 = float(np.percentile(sims[c], 20)); info["second_scorer"][c] = {"p20": round(p20, 3), "mean": round(float(np.mean(sims[c])), 3), "n": len(sims[c]), "need": need}
                    if round(p20, 2) < round(need, 2): fails.append(f"{c}: the second face scorer does not agree after the face was put on ({p20:.2f} < {need:.2f})")
                if ((r.get("ids") or {}).get(c) or {}).get("p20") is not None: continue      # the main check read the face: its bars stand
                # 19 Nov 2026: a face the main check cannot read (under 90 px: the mother in A02 at 60 to 68 px, the boy
                # at 66 to 97) is judged on the LOCKED frames by the second, independent network, at the main check's
                # own bars: 20th percentile, the lowest frame (5th percentile from 20 frames on, as the main check reads
                # dense samples), and the fall from the first third to the last. Under 40 px nothing reads a face:
                # it stays a flag for the eye.
                unread = [f for f in fails if f.startswith(f"{c}: face visible in only")] + [f for f in flags if f.startswith(f"{c}: face measurable in only")]
                fx, ms = (done.get("by_char") or {}).get(c), (done.get("left_unfixed") or {}).get(c)
                v = small[c]; wmed = float(np.median(widths[c])) if widths[c] else None
                sf = {"n": len(v), "face_px": None if wmed is None else round(wmed), "lock_frames": None if fx is None else f"{fx} of {fx + (ms or 0)}"}
                if len(v) >= 8:
                    p20 = float(np.percentile(v, 20)); lo = float(np.percentile(v, 5)) if len(v) >= 20 else float(min(v)); third = max(1, len(v) // 3)
                    dr_ = float(np.mean(v[:third]) - np.mean(v[-third:])); floor = min(T["id_floor"], need - 0.12)
                    sf.update(p20=round(p20, 3), min=round(lo, 3), mean=round(float(np.mean(v)), 3), drift=round(dr_, 3), need=need, floor=floor)
                    for f in unread:
                        if f in fails: fails.remove(f)
                        if f in flags: flags.remove(f)
                    why = f"(second scorer on {len(v)} locked frames, face {sf['face_px']} px: too small for the main check; master face on {sf['lock_frames']} face frames)"
                    if round(p20, 2) < round(need, 2): fails.append(f"{c}: identity {p20:.2f} < {need:.2f} against the master {why}")
                    if lo < floor: fails.append(f"{c}: face breaks in some frames (min {lo:.2f} < {floor:.2f}) {why}")
                    if dr_ > shot.get("id_drift", T["id_drift"]) and shot.get("kind") != "scare": fails.append(f"{c}: face drifts during the take (-{dr_:.2f}) {why}")
                elif unread and wmed is not None and wmed < facelock.SMALL_PX:
                    for f in unread:
                        if f in fails: fails.remove(f)
                        if f in flags: flags.remove(f)
                    flags.append(f"{c}: face {wmed:.0f} px wide, under {facelock.SMALL_PX} px: no network reads it, identity checked by eye")
                info["small_faces"][c] = sf
        else:
            flags.append("no second face scorer installed (glintr100): the swapped face is judged by the swap's own kind of network only")
        raw = out.parent / "_raw" / out.name; dr = finish_mod.drift(finish_mod._frames(raw), finish_mod._frames(out), g, chars); info["drift"] = dr; talkers = finish_mod.speakers(shot, chars)
        for c, d in dr.items():
            if d is None: continue
            if d["lost"] > T["drift_lost"]: fails.append(f"{c}: face lost or moved away in {d['lost'] * 100:.0f}% of frames after the face was put on")
            if d["pos_p90"] is not None and d["pos_p90"] > T["drift_pos"]: fails.append(f"{c}: face moved {d['pos_p90'] * 100:.1f}% of the frame width from where the raw take has it")
            if d["size"] is not None and not T["drift_size"][0] <= d["size"] <= T["drift_size"][1]: fails.append(f"{c}: face size x{d['size']:.2f} of the raw take")
            if d["mouth"] is not None and d["mouth"] < T["drift_mouth"] and c in talkers: fails.append(f"{c}: mouth movement no longer follows the raw take (match {d['mouth']:.2f}): lip-sync at risk")
        for c in chars:      # 19 Nov 2026: the lock must not close a speaker's mouth (facelock.repair lays the raw mouth back when it does)
            mo = ((done.get("repair") or {}).get(c) or {}).get("mouth") or {}; fin = mo.get("raw_mouth_kept") if mo.get("kept_raw_mouth") else mo
            if c in talkers and (fin or {}).get("ratio") is not None and fin["ratio"] < facelock.MOUTH_KEEP:
                fails.append(f"{c}: the mouth moves only {fin['ratio']:.2f} of the raw take's after the face lock (needs {facelock.MOUTH_KEEP}): the talking is lost")
    except Exception as e:
        flags.append(f"face-first checks could not run ({type(e).__name__}: {e})")
    out_r = dict(r, fails=fails, flags=flags, ok=not fails, face_first=info)
    if fails and r.get("ok"): out_r["score"] = round(float(r.get("score", 0)) - 0.5 * (len(fails) - len(r["fails"])), 3)
    return out_r


def flag(scene, shot_id, why, takes):
    fp = scene.D / "qc" / "flags.json"
    fl = json.loads(fp.read_text()) if fp.exists() else {}
    fl[shot_id] = {"why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "takes": takes, "needs": "human review"}
    fp.write_text(json.dumps(fl, ensure_ascii=False, indent=1))


def unflag(scene, shot_id):
    fp = scene.D / "qc" / "flags.json"
    if fp.exists():
        fl = json.loads(fp.read_text())
        if fl.pop(shot_id, None) is not None:
            fp.write_text(json.dumps(fl, ensure_ascii=False, indent=1))


def take_tag(scene, shot, anchored=True):
    """Six characters that name one exact prompt + length + start/end frame (+ the video model when it is not ltx, + the
    anchor when there is one, + the overscan render box when there is one). Change any of them and old takes are not reused. anchored=False: the tag the take had
    before anchors existed (19 Nov 2026), so a take accepted then is not thrown away for it."""
    import hashlib
    from . import overscan
    vm = video_model(scene, shot)      # 18 Nov 2026: an LTX take of a shot is never taken for its H3 take; with ltx the signature is what it always was
    an = anchor_of(scene, shot) if anchored and vm == "ltx" else None; ov = overscan.plan(scene, shot) if anchored else None
    sig = "|".join([shot["prompt"], str(shot["frames"])] + [json.dumps((scene.still_meta(shot[k]) or {}).get("sha")) for k in ("still", "end_still") if shot.get(k)]
                   + ([layout.signature(scene, shot)] if shot.get("control") else []) + ([f"video={vm}"] if vm != cfg.DEFAULT_MODELS["video"] else [])
                   + ([f"anchor={an['frames']}@{an['strength']}" + (f"+tail{END_TAIL}" if (int(shot["frames"]) - 1) in an["frames"] and not shot.get("end_still") else "")] if an else []) + ([overscan.signature(ov)] if ov else []))
    return hashlib.sha1(sig.encode()).hexdigest()[:6]


def run_shot(scene, shot, max_takes=None, redo=False, log=print):
    sid = shot["id"]; rec_p = scene.D / "qc" / f"{sid}.json"
    video_model(scene, shot)      # an unknown model, or h3 with something only LTX has, stops here before a still or a layout is made
    if not redo and scene.accepted(sid)[0] is not None:
        rec = json.loads(rec_p.read_text()); parts = pathlib.Path(rec["take"]).stem.split("_")
        stale = len(parts) >= 3 and all(scene.still_ok(shot[k])[0] for k in ("still", "end_still") if shot.get(k)) and parts[-1] not in (take_tag(scene, shot), take_tag(scene, shot, anchored=False))      # a take accepted before anchors existed stays accepted
        if not stale and all(scene.still_ok(shot[k])[0] for k in ("still", "end_still") if shot.get(k)):
            log(f"[take] {sid}: already accepted"); return rec
        log(f"[take] {sid}: its start or end frame changed since the accepted take was made (the shot before it was re-shot): rendering again")
    # stills that come from an earlier take's frame are made now (that take must be accepted)
    for key in ("still", "end_still"):
        n = shot.get(key)
        if n and not scene.still_ok(n)[0]:
            try:
                stills_mod.build_still(scene, n, log=log)
            except BibleError as e:
                log(f"[take] {sid}: {e}")
        if n:
            ok, why = scene.still_ok(n)
            if not ok:
                rec = {"id": sid, "status": "blocked", "why": f"still {n}: {why}", "takes": []}
                rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
                log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    if not shot.get("anchors_ok"):      # one person pinned by three pictures comes out twice: refuse before a render is spent ("anchors_ok": "why" overrides)
        from . import presence
        ap = presence.anchor_problems(scene, shot)
        if ap:
            rec = {"id": sid, "status": "blocked", "why": "pictures: " + "; ".join(ap), "takes": []}
            rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
            log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    if shot.get("control"):
        try:
            layout.prepare(scene, shot, log)
        except ValueError as e:
            rec = {"id": sid, "status": "blocked", "why": f"layout: {e}", "takes": []}
            rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
            log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    try:      # overscan (consistency.overscan): the wide render still is made before a render is spent, or the shot is blocked saying why
        from . import overscan
        ov = overscan.prepare(scene, shot, log)
        if ov: log(f"[take] {sid}: overscan x{ov['zoom'][0]:.2f} across, x{ov['zoom'][1]:.2f} down: rendered {ov['box'][2]}x{ov['box'][3]} round the frame" + (" (the default for a held shot on a framed still)" if ov["default"] else ""))
    except ValueError as e:
        rec = {"id": sid, "status": "blocked", "why": f"overscan: {e}", "takes": []}
        rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
        log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    N = max_takes or shot.get("takes", scene.T["takes"]); results = []
    base = shot.get("seed", sum(ord(ch) for ch in sid) * 7)
    rejected = set(json.loads(rec_p.read_text()).get("rejected", [])) if rec_p.exists() else set()
    done = 0; k = 0; retunes = 0
    ts = lock_spec(scene, shot)      # "turn", or the face lock of people who face the camera (on by default on a staged still)
    try: qshot = turn_shot(scene, shot, ts) if ts else shot      # from the turn step on, a turn shot's turn characters are people whose face shows
    except ValueError as e:      # "turn" on someone with no readable face: refused before a render is spent (18 Nov 2026)
        rec = {"id": sid, "status": "blocked", "why": f"turn: {e}", "takes": []}
        rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
        log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    while done < N and k < N + len(rejected) + 8:
        tag = take_tag(scene, shot)      # a take belongs to one exact prompt + start/end frame
        seed = base + 1000 * k; out = scene.D / "clips" / f"{sid}_s{seed}_{tag}.mp4"
        if out.name in rejected:
            k += 1; continue
        done += 1
        if not out.exists():
            ok, dt = render(scene, shot, seed, out, log)
            if not ok:
                log(f"[take] {sid} seed {seed}: render failed"); results.append({"clip": out.name, "ok": False, "fails": ["render failed"], "flags": []}); k += 1; continue
            log(f"[take] {sid} seed {seed}: rendered in {dt:.0f}s")
        held = None
        if hold_applies(scene, shot):
            try: held = hold_take(scene, shot, out, log)
            except Exception as e: held = {"ok": False, "problem": f"hold step broke ({type(e).__name__}: {e})"}; log(f"[take] {sid}: {held['problem']}")
        done_ff = None; ff_broke = None
        if ts:
            try: done_ff = face_first(scene, qshot, out, ts, log)
            except Exception as e: ff_broke = f"the master face could not be put on ({type(e).__name__}: {e}): the take has the face the video model drew"; log(f"[take] {sid}: {ff_broke}; the take is judged as rendered")
        r = qc_take(scene, qshot, out)
        if done_ff:
            with heavy("cpu", lambda *_: None): r = judge_face_first(scene, qshot, out, r, done_ff)      # the second scorer and the drift read every face again: one heavy job like the checks
        if ff_broke: r["fails"] = list(r["fails"]) + [ff_broke]; r["ok"] = False
        if held is not None:
            r["hold"] = {k: v for k, v in held.items() if k != "again"}
            if not held.get("ok"): r["fails"] = list(r["fails"]) + [f"camera and room: {held.get('problem', 'the take could not be held on its start still')}"]; r["ok"] = False
        results.append(r)
        with open(scene.D / "qc" / "auto.jsonl", "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"[qc] {out.name}: {'PASS' if r['ok'] else 'FAIL'} score {r['score']:.2f} ids {r.get('ids')} motion {r.get('motion')} handoff {r.get('handoff')} layout {r.get('layout')} fails {r['fails']} flags {r['flags']}")
        if r["ok"] and not [f for f in r["flags"] if not any(q in f for q in SOFT)]:
            break      # a clean pass, or only flags that another take cannot remove (a back view, a small face)
        ho = r.get("handoff")
        if ho and not ho["ok"] and retunes < 3:
            # the start frame came back out of the model softer / darker than the previous shot ends: correct the start
            # frame by the measured error. If that was the take's only problem the same seed is rendered again and the
            # attempt is not counted; otherwise the next seed gets the corrected frame.
            only = all("chained start" in f for f in r["fails"])
            if any("detail step" in f for f in r["fails"]):      # only detail is tuned on the start frame; brightness is levelled in the edit
                stills_mod.retune_handoff(scene, shot["still"], ho, log); retunes += 1
                if only:
                    done -= 1; continue
        k += 1
    passed = [r for r in results if r.get("ok")]
    link = scene.D / "clips" / f"{sid}.mp4"; link.unlink(missing_ok=True)
    slim = [{k: r.get(k) for k in ("clip", "ok", "score", "fails", "flags")} for r in results]
    if passed:
        best = min(passed, key=lambda r: (len(r["flags"]), -r["score"]))
        take = scene.D / "clips" / best["clip"]; link.symlink_to(best["clip"])
        rec = {"id": sid, "status": "accepted", "take": best["clip"], "sha": sha(take), "qc": best, "takes": slim, "rejected": sorted(rejected)}
        unflag(scene, sid)
        if best.get("face_first"): rec["face_first"] = {k: best["face_first"].get(k) for k in ("raw", "raw_sha", "model", "lock", "detail", "chars", "second_scorer")}
        log(f"[take] {sid}: ACCEPTED {best['clip']} (flags for review: {best['flags']})" + (" [master face put on before the checks]" if best.get("face_first") else ""))
        steps = finish_mod.steps_for(scene, qshot)
        if best.get("face_first"): steps = [x for x in steps if x != "facefix"]      # the face is already the master's: no second swap on top
        if steps:      # the realism pass runs only on the approved take, and is scored on its own (a turn shot's turn characters judged as facing, as the take was)
            fin = finish_mod.run(scene, qshot, take, steps=steps, log=log)
            if fin:
                rec["finished"] = fin
                if fin.get("ok"):
                    link.unlink(missing_ok=True); link.symlink_to(fin["clip"])
    else:
        rec = {"id": sid, "status": "blocked", "why": f"no take passed QC in {len(results)} takes", "takes": slim, "rejected": sorted(rejected)}
        flag(scene, sid, rec["why"], slim)
        log(f"[take] {sid}: BLOCKED - no take passed in {len(results)} takes. Nothing is used; flagged for human review.")
    rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    scene = Scene(argv[0], argv[1]); redo = "--redo" in argv
    n = int(argv[argv.index("--takes") + 1]) if "--takes" in argv else None
    skip = {argv[argv.index("--takes") + 1]} if "--takes" in argv else set()
    want = [a for a in argv[2:] if not a.startswith("--") and a not in skip]
    blocked = 0
    for shot in scene.shots:
        if want and shot["id"] not in want:
            continue
        rec = run_shot(scene, shot, n, redo)
        blocked += rec["status"] != "accepted"
    print(f"[takes] done: {blocked} shot(s) blocked", flush=True)
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
