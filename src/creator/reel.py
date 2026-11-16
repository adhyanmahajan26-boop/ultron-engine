"""Beat-synced reels and shorts: cut clips and photos to the strongest beats of a song, 9:16 by default.

usage: python -m creator.reel out.mp4 --clips a.mp4 b.png c.mp4 ... --music song.wav
       [--aspect 9:16|1:1|4:5|16:9] [--fit crop|blur] [--seconds 20] [--shot 1.6] [--start 0] [--keep-audio 0.0]
       [--title "TEXT"] [--captions pop|karaoke|clean] [--lang hi]
Cuts land on beats picked by onset strength with a minimum shot length; every clip is used in order and cycled if the
song is longer. Photos get a slow push-in. Output is 30 fps H.264 with the song at -14 LUFS.
"""
import json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
from consistency import cfg  # noqa: E402
from creator import captions  # noqa: E402

SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "16:9": (1920, 1080)}
IMG = (".png", ".jpg", ".jpeg", ".webp")
FPS = 30


def beat_cuts(music, start=0.0, seconds=20.0, shot=1.6):
    """-> cut times (relative to `start`): every N beats on the strongest beat phase, about `shot` seconds apart."""
    import librosa
    y, sr = librosa.load(str(music), sr=22050, mono=True, offset=start, duration=seconds + 1)
    env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr)
    bt = librosa.frames_to_time(beats, sr=sr); strength = env[np.clip(beats, 0, len(env) - 1)] if len(beats) else np.array([])
    cuts = []
    if len(bt) >= 4:
        # cut every N beats (N from the wanted shot length), on the beat phase with the strongest onsets: this lands
        # the cuts on the bar accents instead of on whichever beats happen to be loud
        period = float(np.median(np.diff(bt))); N = max(1, round(shot / period)); best = None
        for phase in range(N):
            idx = [i for i in range(phase, len(bt), N) if 0.5 * shot <= bt[i] <= seconds - 0.5 * shot]
            if idx:
                score = float(np.mean(strength[idx]))
                if best is None or score > best[0]:
                    best = (score, idx)
        if best:
            cuts = [float(bt[i]) for i in best[1]]
    if not cuts:                              # beat-less music: an even grid
        want = max(1, round(seconds / shot) - 1)
        cuts = [seconds * (k + 1) / (want + 1) for k in range(want)]
    return sorted(cuts), float(np.atleast_1d(tempo)[0])


def _dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip()
    return float(r) if r else 0.0


def build(out, clips, music, aspect="9:16", fit="crop", seconds=20.0, shot=1.6, start=0.0, keep_audio=0.0, title=None, cap=None, lang="hi", log=print):
    out = pathlib.Path(out); W, H = SIZES[aspect]; work = out.with_suffix(".work"); work.mkdir(parents=True, exist_ok=True)
    seconds = min(seconds, max(1.0, _dur(music) - start))
    cuts, tempo = beat_cuts(music, start, seconds, shot)
    edges = [0.0] + cuts + [seconds]; segs = []; used = {}
    log(f"[reel] {tempo:.0f} bpm, {len(edges) - 1} shots, cuts at {[round(c, 2) for c in cuts]}")
    fitf = (f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}" if fit == "crop" else
            f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma=28,eq=brightness=-0.12[bg];[b]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        src = pathlib.Path(clips[k % len(clips)]); d = round((b - a) * FPS) / FPS; seg = work / f"s{k:03d}.mp4"; segs.append(seg)
        enc = ["-r", str(FPS), "-t", f"{d:.4f}", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", str(seg)]
        if src.suffix.lower() in IMG:
            n = max(2, round(d * FPS))      # slow push-in on photos
            vf = f"scale={W * 2}:{H * 2}:force_original_aspect_ratio=increase:flags=lanczos,crop={W * 2}:{H * 2},zoompan=z='1+0.10*on/{n}':d={n}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS}"
            subprocess.run([cfg.FF, "-v", "error", "-y", "-loop", "1", "-i", str(src), "-vf", vf, *enc], check=True)
        else:
            total = _dur(src); off = used.get(str(src), 0.1)
            if off + d > total - 0.05:
                off = 0.1 if d < total else 0.0
            used[str(src)] = off + d
            vf = fitf if fit == "crop" else None
            cmd = [cfg.FF, "-v", "error", "-y", "-ss", f"{off:.3f}", "-i", str(src)]
            cmd += (["-vf", vf] if vf else ["-filter_complex", fitf])
            subprocess.run(cmd + enc, check=True)
    (work / "concat.txt").write_text("".join(f"file '{s}'\n" for s in segs))
    subprocess.run([cfg.FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "concat.txt"), "-c", "copy", str(work / "video.mp4")], check=True)
    vf = []
    if title:
        t = title.replace("'", "’").replace(":", "\\:")
        vf.append(f"drawtext=text='{t}':fontfile=/System/Library/Fonts/Supplemental/Arial Bold.ttf:fontsize={round(H * 0.06)}:fontcolor=white:borderw={round(H * 0.004)}:bordercolor=black@0.85:x=(w-text_w)/2:y=h*0.14:enable='lt(t,2.6)':alpha='if(lt(t,2.1),1,(2.6-t)/0.5)'")
    af = f"[1:a]atrim=start={start}:duration={seconds},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st={seconds - 0.4:.2f}:d=0.4,loudnorm=I=-14:TP=-1.2:LRA=11[m]"
    cmd = [cfg.FF, "-v", "error", "-y", "-i", str(work / "video.mp4"), "-i", str(music), "-filter_complex", af + (";[0:v]" + ",".join(vf) + "[v]" if vf else ""),
           "-map", "[v]" if vf else "0:v", "-map", "[m]", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "224k", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    res = {"out": str(out), "seconds": round(_dur(out), 2), "shots": len(segs), "bpm": round(tempo), "cuts": [round(c, 2) for c in cuts]}
    if cap:
        capped = out.with_name(out.stem + "_captions.mp4"); r = captions.burn(out, capped, lang, cap, log=log); res.update(captioned=str(capped), words=r["words"])
    (out.with_suffix(".json")).write_text(json.dumps(res, indent=1)); log(f"[reel] wrote {out} ({res['seconds']} s, {res['shots']} shots)")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 4 or "--clips" not in a or "--music" not in a:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    i = a.index("--clips") + 1; clips = []
    while i < len(a) and not a[i].startswith("--"):
        clips.append(a[i]); i += 1
    print(build(a[0], clips, opt("--music"), opt("--aspect", "9:16"), opt("--fit", "crop"), float(opt("--seconds", 20)), float(opt("--shot", 1.6)), float(opt("--start", 0)),
                float(opt("--keep-audio", 0)), opt("--title"), opt("--captions"), opt("--lang", "hi")))
