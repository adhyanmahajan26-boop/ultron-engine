"""Edit a scene from its ACCEPTED takes. Refuses to run unless the review gate is open.

usage: python -m consistency.assemble <project> <SCENE> [--final] [--tag NAME] [--edit NAME]   (--edit picks spec["edits"][NAME] over "edit")
The scene json may carry an "edit" block:
  "edit": {"order": ["T01", {"black": 0.4}, "T02", ...],          default = shots in order
           "trim": {"T01": [0.12, null]}, "speed": {"T05": 1.5},   in/out seconds, playback speed
           "grade": "eq=contrast=1.07:saturation=0.85",            ffmpeg filter for every clip
           "music": {"file": "audio/score_dread_b.wav", "gain": -19, "offset": 20},
           "sfx": [{"file": "audio/sfx/sting2.wav", "at": "T05", "offset": 0.0, "gain": 0}],
           "mute_before": {"T05": 0.5}, "subs": true}
"""
import io, json, math, subprocess, sys
import numpy as np, soundfile as sf
from . import cfg
from .scene import Scene
from .review import gate
from . import cuts, joinfix, sound

W, H, SR = 1920, 1080, 48000
POST = "unsharp=5:5:0.5:5:5:0,noise=alls=6:allf=t,vignette=PI/4.8,format=yuv420p"


def dur(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout)


def load(p, start=0.0, length=None):
    raw = subprocess.run([cfg.FF, "-v", "error", "-ss", f"{start:.3f}", "-i", str(p), *(["-t", f"{length:.3f}"] if length else []), "-vn", "-ac", "2", "-ar", str(SR), "-f", "wav", "-"], capture_output=True).stdout
    if not raw:
        return np.zeros((0, 2))
    y, _ = sf.read(io.BytesIO(raw)); return y if y.ndim == 2 else np.stack([y, y], 1)


def db(x):
    return 10 ** (x / 20)


def lufs(p):
    m = subprocess.run([cfg.FF, "-hide_banner", "-i", str(p), "-af", "loudnorm=I=-14:TP=-1:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(json.loads(m[m.rfind("{"): m.rfind("}") + 1])["input_i"])


def build(scene, final=False, tag="cut", log=print, edit=None):
    ok, problems = gate(scene, final, edit)
    if not ok:
        raise SystemExit("EDIT REFUSED, gate closed:\n  " + "\n  ".join(problems))
    ed = dict(scene.spec.get("edit", {}), **scene.spec.get("edits", {}).get(edit, {})) if edit else scene.spec.get("edit", {})
    work = scene.D / "final" / f"work_{tag}"; work.mkdir(parents=True, exist_ok=True)
    order = ed.get("order") or [s["id"] for s in scene.shots]
    # ---- joins: chained shots are trimmed to the exact shared frame; listed match cuts get the least-visible frame pair
    ids = [o for o in order if isinstance(o, str)]; frames = {i: cuts.used(scene, i) for i in ids}
    win = {i: [0 if scene.shot(i).get("use") else 3, len(frames[i]) - 2] for i in ids}; joins = {}
    for a, b in zip(order, order[1:]):
        if not (isinstance(a, str) and isinstance(b, str)):
            continue
        key = f"{a}>{b}"
        if cuts.chained_from(scene, scene.shot(b)) == a:
            win[a][1] = cuts.handoff_index(scene, a, len(frames[a])); win[b][0] = 1; joins[key] = "continuous"
        elif key in ed.get("match_cuts", []) or key in ed.get("morph", {}):
            ia, ib, _ = cuts.join_points(scene, a, b, frames[a], frames[b]); win[a][1] = ia; win[b][0] = ib; joins[key] = "match"
    EDL, t = [], 0.0
    for n_, o in enumerate(order):
        if isinstance(o, dict):
            e = {"k": "black", "d": float(o["black"])}
        else:
            take, rec = scene.accepted(o); shot = scene.shot(o); use0 = (shot.get("use") or [0, None])[0]
            tr = ed.get("trim", {}).get(o)
            # everything is counted in whole source frames: seconds rounded to 3 places once dropped a frame at every
            # chained join and the encoder filled the hole by repeating the next one (a skip and a 1-frame freeze)
            if tr:      # an explicit trim in seconds wins over everything
                f0 = int(round(tr[0] * cfg.FPS)); nf = int(round(((tr[1] or dur(take) - 0.04) - tr[0]) * cfg.FPS))
            else:
                f0 = int(use0 * cfg.FPS) + win[o][0]; nf = win[o][1] - win[o][0] + 1
            i0 = f0 / cfg.FPS; ln = nf / cfg.FPS
            sp = float(ed.get("speed", {}).get(o, 1.0))
            prev = order[n_ - 1] if n_ else None; nxt = order[n_ + 1] if n_ + 1 < len(order) else None
            e = {"k": "clip", "c": o, "src": str(take), "f0": f0, "nf": nf, "i": i0, "len": ln, "speed": sp, "d": round(ln / sp * cfg.FPS) / cfg.FPS, "line": shot.get("line"),
                 "join_in": joins.get(f"{prev}>{o}") if isinstance(prev, str) else None, "join_out": joins.get(f"{o}>{nxt}") if isinstance(nxt, str) else None}
        e["t"] = t; t += e["d"]; EDL.append(e)
        k = ed.get("morph", {}).get(f"{o}>{order[n_ + 1]}") if isinstance(o, str) and n_ + 1 < len(order) and isinstance(order[n_ + 1], str) else None
        if k:           # match cut: flow-morphed in-between frames
            m = {"k": "morph", "a": o, "b": order[n_ + 1], "n": int(k), "d": int(k) / cfg.FPS, "t": t}; t += m["d"]; EDL.append(m)
    segs = []; t = 0.0; carry = None
    for n, e in enumerate(EDL):
        out = work / f"seg{n:02d}.mp4"; segs.append(out)
        enc = ["-r", str(cfg.FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-an", str(out)]
        if e["k"] == "black":
            carry = None
            subprocess.run([cfg.FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s={W}x{H}:r={cfg.FPS}:d={e['d'] + 0.5}", "-frames:v", str(int(round(e["d"] * cfg.FPS))), *enc], check=True)
        elif e["k"] == "morph":
            import cv2
            carry = None
            md = work / f"morph{n:02d}"; md.mkdir(exist_ok=True)
            for q, fr in enumerate(cuts.morph_frames(frames[e["a"]][win[e["a"]][1]], frames[e["b"]][win[e["b"]][0]], e["n"])):
                cv2.imwrite(str(md / f"{q:03d}.png"), fr)
            vf = [f"scale={W}:{H}:flags=lanczos", "setsar=1", ed.get("grade"), POST]
            subprocess.run([cfg.FF, "-v", "error", "-y", "-framerate", str(cfg.FPS), "-i", str(md / "%03d.png"), "-vf", ",".join(v for v in vf if v), *enc], check=True)
        else:
            # the take's frames are read exactly as stored (YUV, by frame number); a chained take is then carried across
            # the join: brightness levelled, the tone difference faded out, and a jerky start eased in (see joinfix)
            fr = joinfix.decode(e["src"], e["f0"], e["nf"])
            if len(fr) != e["nf"]:
                raise SystemExit(f"EDIT STOPPED: {e['c']}: read {len(fr)} frames, the edit list says {e['nf']}")
            if e["join_in"] == "continuous" and carry is not None and not ed.get("raw_joins"):
                sh = scene.shot(e["c"])
                fr, e["carried"] = joinfix.carry_across(fr, carry, fast=sh.get("kind") in ("scare", "action"), ease=not e["line"])
                log(f"[edit] {e['c']}: carried across the join {e['carried']}")
            if e["speed"] != 1.0:
                fr = fr[np.clip((np.arange(int(round(len(fr) / e["speed"]))) * e["speed"]).astype(int), 0, len(fr) - 1)]
            carry = joinfix.tail_state(fr) if e["join_out"] == "continuous" else None
            e["d"] = len(fr) / cfg.FPS
            vf = [f"scale={W}:{H}:flags=lanczos", "setsar=1", ed.get("grade"), POST]
            joinfix.encode(fr, out, ",".join(v for v in vf if v), enc)
        e["t"] = t; t += e["d"]
        got = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip() or 0)
        if got != int(round(e["d"] * cfg.FPS)):
            raise SystemExit(f"EDIT STOPPED: segment {n} ({e.get('c', e['k'])}) has {got} frames, the edit list says {int(round(e['d'] * cfg.FPS))}")
    total = t
    (work / "concat.txt").write_text("".join(f"file '{s}'\n" for s in segs))
    subprocess.run([cfg.FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "concat.txt"), "-c", "copy", str(work / "video.mp4")], check=True)
    # ---- audio: production sound of each take + optional music bed and effects
    N = int(math.ceil(total * SR)) + SR; mix = np.zeros((N, 2)); bed = np.zeros((N, 2))
    def put(buf, y, at, gain=0.0, fi=0.02, fo=0.06, power=False):
        s = int(round(at * SR))
        if s < 0: y = y[-s:]; s = 0
        y = y[: max(0, N - s)]
        if not len(y): return
        env = np.ones(len(y)); a, b = min(len(y), int(fi * SR)), min(len(y), int(fo * SR))
        if a: env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) if power else np.linspace(0, 1, a)
        if b: env[-b:] = np.minimum(env[-b:], np.cos(np.linspace(0, np.pi / 2, b)) if power else np.linspace(1, 0, b))
        buf[s:s + len(y)] += y * env[:, None] * db(gain)
    def floor_db(y):      # the room tone under whatever else is going on: the quiet end of 20 ms levels
        if len(y) < SR // 10: return None
        w = SR // 50; m = y[: len(y) // w * w].mean(axis=1).reshape(-1, w)
        return float(np.percentile(20 * np.log10(np.sqrt((m ** 2).mean(axis=1)) + 1e-7), 20))
    XF = int(0.12 * SR); prev_tail = None
    T0 = {}
    # Every take brings its sound at whatever level the video model gave it (dialogue near full scale, footsteps 30 to
    # 50 dB under it, some takes silent). Each clip is levelled to its place first, and a clip with no sound gets the
    # room tone of its nearest neighbour that has some, so the track never drops to nothing.
    clips_e = [e for e in EDL if e["k"] == "clip"]; raw = {}
    for e in clips_e:
        y = load(e["src"], e["i"], e["len"])
        if e["speed"] != 1.0 and len(y):
            idx = np.clip((np.arange(int(len(y) / e["speed"])) * e["speed"]).astype(int), 0, len(y) - 1); y = y[idx]
        if not len(y): y = np.zeros((int(e["len"] / max(e["speed"], 1e-6) * SR), 2))      # a take with no sound track at all
        raw[id(e)] = y
    grains = [sound.room_tone(raw[id(e)], SR) if not sound.measure(raw[id(e)][: 6 * SR], SR)["silent"] else None for e in clips_e]; sound_rep = []
    for k, e in enumerate(clips_e):
        near = sorted((abs(j - k), j) for j, g_ in enumerate(grains) if g_ is not None); tone = grains[near[0][1]] if near else None
        y, info = sound.level(raw[id(e)], SR, bool(e["line"]), tone); raw[id(e)] = y.astype(np.float64)
        sound_rep.append({"clip": e["c"], "lufs_in": info["in"]["lufs"], "peak_in_db": info["in"]["peak_db"], "gain_db": info.get("gain_db"), "filled": info.get("filled"), "problem": info.get("problem")})
    for e in EDL:
        if e["k"] != "clip": continue
        T0[e["c"]] = e["t"]; y = raw[id(e)]
        cin, cout = e.get("join_in") == "continuous", e.get("join_out") == "continuous"; at = e["t"]
        if cin and prev_tail is not None and len(y) > SR:      # carry the room tone level across, easing back over 1.5 s
            fa, fb = prev_tail, floor_db(y[: int(0.8 * SR)])
            if fa is not None and fb is not None:
                g = float(np.clip(fa - fb, -6, 6)); k = min(len(y), int(1.5 * SR)); y = y.copy(); y[:k] *= db(np.linspace(g, 0, k))[:, None]
        prev_tail = floor_db(y[-int(0.8 * SR):]) if len(y) > SR else None
        ext = int(round((e.get("carried", {}).get("ease_in", {}).get("added_frames", 0)) / cfg.FPS * SR))      # picture eased in = that much longer
        if ext and len(y) > 3 * (XF + ext): y = np.concatenate([y[1:ext + 1][::-1], y])
        if cin and len(y) > 3 * XF: y = np.concatenate([y[1:XF + 1][::-1], y]); at -= XF / SR      # mirrored lead-in / tail: the two takes
        if cout and len(y) > 3 * XF: y = np.concatenate([y, y[-XF - 1:-1][::-1]])                    # overlap in sound only
        put(mix, y, at, 0, 2 * XF / SR if cin else 0.02, 2 * XF / SR if cout else 0.06, power=cin or cout)      # already levelled
    m = ed.get("music")
    if m:
        y = load(scene.P / m["file"], m.get("offset", 0.0), total + 0.5); put(bed, y[: int(total * SR)], 0.0, m.get("gain", -18), 1.5, 0.4)
    for cid, secs in ed.get("mute_before", {}).items():
        if cid in T0:
            a, b = int((T0[cid] - secs) * SR), int(T0[cid] * SR); bed[a:b] *= np.linspace(1, 0, b - a)[:, None] ** 2; mix[a:b] *= np.linspace(1, 0.15, b - a)[:, None]
    for s in ed.get("sfx", []):
        if s["at"] in T0:
            put(mix, load(scene.P / s["file"]), T0[s["at"]] + s.get("offset", 0.0), s.get("gain", 0), 0.003, 1.0)
    master = (mix + bed)[: int(total * SR)]
    sf.write(work / "mix_raw.wav", master.astype(np.float32), SR)
    gain = -14.0 - lufs(work / "mix_raw.wav")
    for _ in range(3):
        subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(work / "mix_raw.wav"), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.85:attack=1:release=60:level=disabled", "-ar", str(SR), str(work / "mix.wav")], check=True)
        L = lufs(work / "mix.wav")
        if abs(L + 14.0) < 0.4: break
        gain += -14.0 - L
    vf = []
    if ed.get("subs"):
        def ts(x): return f"{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"
        ass = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[V4+ Styles]",
               "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
               "Style: Sub,Kohinoor Devanagari,46,&H00DCDCDC,&H000000FF,&H00000000,&H78000000,0,0,0,0,100,100,0,0,1,2,1,2,80,80,64,1", "", "[Events]",
               "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
        ass += [f"Dialogue: 0,{ts(e['t'] + 0.15)},{ts(e['t'] + e['d'] - 0.05)},Sub,,0,0,0,,{e['line']}" for e in EDL if e["k"] == "clip" and e.get("line")]
        (work / "subs.ass").write_text("\n".join(ass) + "\n", encoding="utf-8"); vf = ["-vf", f"ass={work / 'subs.ass'}:fontsdir=/System/Library/Fonts"]
    out = scene.D / "final" / f"{scene.id}_{tag}_1080p.mp4"
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(work / "video.mp4"), "-i", str(work / "mix.wav"), *vf, "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-tune", "film",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", str(out)], check=True)
    json.dump(EDL, open(work / "edl.json", "w"), ensure_ascii=False, indent=1)
    log(f"[edit] wrote {out} ({dur(out):.1f}s, {sum(1 for e in EDL if e['k'] == 'clip')} shots)")
    # the finished file is checked join by join; a final cut with a visible join is not delivered
    aud = cuts.audit_final(out, EDL, log); (work / "joins.json").write_text(json.dumps(aud, ensure_ascii=False, indent=1))
    # the finished sound: clipping, dead air and overall level, plus what each take's own sound was like
    black = [(e["t"], e["t"] + e["d"]) for e in EDL if e["k"] != "clip"] + [tuple(x) for x in ed.get("silence_ok", [])]
    snd = sound.audit(out, allow_silence=black); snd["clips"] = sound_rep
    snd["problems"] += [f"{r['clip']}: {r['problem']}" for r in sound_rep if r.get("problem")]; snd["ok"] = not snd["problems"]
    (work / "sound.json").write_text(json.dumps(snd, ensure_ascii=False, indent=1))
    log("[edit] sound: " + ", ".join(f"{r['clip']} {r['gain_db']:+.0f} dB" if r["gain_db"] is not None else f"{r['clip']} room tone" for r in sound_rep) + f" | finished {snd['lufs']} LUFS, true peak {snd['true_peak_db']} dBTP")
    bad_why = []
    if not aud["ok"]:
        log("[edit] JOIN CHECK FAILED on the finished file:\n  " + "\n  ".join(aud["problems"])); bad_why.append("visible joins")
    if not snd["ok"]:
        log("[edit] SOUND CHECK FAILED on the finished file:\n  " + "\n  ".join(snd["problems"])); bad_why.append("sound")
    if bad_why and final:
        bad = out.with_name(out.stem + "_REJECTED.mp4"); out.replace(bad)
        raise SystemExit(f"FINAL REFUSED: {' and '.join(bad_why)}. The file was kept as {bad.name} for inspection only.")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    build(Scene(a[0], a[1]), "--final" in a, a[a.index("--tag") + 1] if "--tag" in a else "cut", edit=a[a.index("--edit") + 1] if "--edit" in a else None)
