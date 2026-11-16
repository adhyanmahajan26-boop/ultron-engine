"""Dub a video into another language: transcript -> translation -> voice -> timing fit -> optional lip-sync.

usage:
  python -m creator.dub video.mp4 outdir --from hi --to en                         # step 1: writes segments.json and stops
  python -m creator.dub video.mp4 outdir --from hi --to en --translation t.json    # step 2: voices, fits, mixes, muxes
         [--voice clone|default] [--bed -14] [--lipsync]
segments.json / t.json: [{"start": 0.4, "end": 2.9, "text": "<original>", "out": "<translation>"}]
The translation is written by Claude at runtime (or any person): fill "out" for every segment, keeping each line
speakable in the time of the original. --voice clone copies the ORIGINAL speaker's voice from the video itself, so use
it only on footage whose speaker has agreed (your own videos). --lipsync re-times the mouth with LatentSync (2-3 min
per 10 s, one heavy job at a time).
"""
import base64, io, json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import httpx, numpy as np, soundfile as sf  # noqa: E402
from consistency import cfg  # noqa: E402
from consistency.heavy import heavy  # noqa: E402

TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
SR = 48000


def _wav(src, sr=SR, start=None, dur=None, ch=1):
    cmd = [cfg.FF, "-v", "error"] + (["-ss", f"{start:.3f}"] if start is not None else []) + ["-i", str(src)] + (["-t", f"{dur:.3f}"] if dur else []) + ["-vn", "-ac", str(ch), "-ar", str(sr), "-f", "wav", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    y, _ = sf.read(io.BytesIO(raw)); return y


def segments(video, lang):
    from mlx_audio.stt.utils import load
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        wav = t.name
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    r = load(cfg.WHISPER).generate(wav, language=lang, word_timestamps=True); pathlib.Path(wav).unlink(missing_ok=True)
    return [{"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2), "text": s["text"].strip(), "out": ""} for s in (r.segments or []) if s["text"].strip()]


def tts(text, ref_wav=None, speed=None, log=print):
    body = {"model": TTS_MODEL, "input": text}
    if ref_wav:
        body["ref_audio"] = base64.b64encode(pathlib.Path(ref_wav).read_bytes()).decode()
    if speed:
        body["speed"] = speed
    with heavy("mlx", log):
        r = httpx.post(f"{cfg.MLX_API}/v1/audio/speech", json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"speech HTTP {r.status_code}: {r.text[:200]}")
    y, sr = sf.read(io.BytesIO(r.content)); y = y if y.ndim == 1 else y.mean(1)
    if sr != SR:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)


def _trim(y, thr=0.01):
    idx = np.where(np.abs(y) > thr * max(1e-6, np.abs(y).max()))[0]
    return y[max(0, idx[0] - 480):idx[-1] + 2400] if len(idx) else y


def _stretch(y, rate):
    import librosa
    return librosa.effects.time_stretch(y, rate=rate) if abs(rate - 1) > 0.02 else y


def dub(video, outdir, src="hi", to="en", translation=None, voice="clone", bed_db=-14.0, lipsync=False, log=print):
    video, outdir = pathlib.Path(video), pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    if not translation:
        segs = segments(video, src); p = outdir / "segments.json"; p.write_text(json.dumps(segs, ensure_ascii=False, indent=1))
        log(f"[dub] {len(segs)} segments written to {p}. Fill every 'out' with the {to} line, then run again with --translation {p}")
        return {"segments": str(p), "n": len(segs)}
    segs = [s for s in json.loads(pathlib.Path(translation).read_text()) if s.get("out", "").strip()]
    if not segs:
        raise ValueError("no translated lines: every segment needs an 'out' text")
    orig = _wav(video); total = len(orig) / SR; ref = None
    if voice == "clone":      # reference = the original speaker's own speech in this video (6-12 s if there is that much)
        parts = [orig[int(s["start"] * SR):int(s["end"] * SR)] for s in segs]; refy = np.concatenate(parts)[: 12 * SR]
        ref = outdir / "voice_ref.wav"; sf.write(ref, refy, SR)
    track = np.zeros(int(total * SR) + SR, np.float32); report = []; cursor = 0.0
    for i, s in enumerate(segs):
        y = _trim(tts(s["out"], ref, log=log)); slot = s["end"] - s["start"]; nxt = segs[i + 1]["start"] if i + 1 < len(segs) else total
        room = max(slot, nxt - s["start"] - 0.08); d = len(y) / SR; rate = 1.0
        if d > room:
            rate = min(1.25, d / room); y = _stretch(y, rate); d = len(y) / SR
        t0 = max(s["start"], cursor); a = int(t0 * SR); y = y[: max(0, len(track) - a)]
        track[a:a + len(y)] += y; cursor = t0 + d + 0.05
        report.append({"start": s["start"], "slot": round(slot, 2), "spoken": round(d, 2), "sped_up": round(rate, 2), "late_by": round(t0 - s["start"], 2), "overrun": round(max(0, d - room), 2), "out": s["out"]})
        log(f"[dub] {i + 1}/{len(segs)} slot {slot:.2f}s spoken {d:.2f}s x{rate:.2f} {s['out'][:50]}")
    track = track[: int(total * SR)]; peak = np.abs(track).max() or 1.0; track = track / peak * 0.8
    # bed: the original sound ducked wherever the dub speaks, kept elsewhere
    env = np.convolve((np.abs(track) > 0.01).astype(np.float32), np.ones(SR // 5) / (SR // 5), mode="same")
    bed = orig[: len(track)] * (1 - np.clip(env * 3, 0, 1) * (1 - 10 ** (bed_db / 20)))
    for s in segs:      # the original voice itself is removed under each line (no stem separation is used here)
        a, b = int(s["start"] * SR), int(min(total, s["end"] + 0.1) * SR); bed[a:b] *= 10 ** (-30 / 20)
    mix = track + bed.astype(np.float32); sf.write(outdir / "dub_voice.wav", track, SR); sf.write(outdir / "dub_mix.wav", mix, SR)
    out = outdir / f"{video.stem}_{to}.mp4"
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(video), "-i", str(outdir / "dub_mix.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.2", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    res = {"dubbed": str(out), "lines": report, "voice": voice}
    if lipsync:
        raw = outdir / "lipsync.raw.mp4"; ls = outdir / f"{video.stem}_{to}_lipsync.mp4"
        with heavy("ltx", log):      # LatentSync is a heavy job like LTX: studio models are unloaded first
            r = subprocess.run([cfg.PY, "scripts/lipsync.py", "--video", str(video), "--audio", str(outdir / "dub_voice.wav"), "--out", str(raw), "--resolution", "256"],
                               cwd=cfg.AVATAR, env={**__import__("os").environ, "HF_HUB_DISABLE_XET": "1"}, capture_output=True, text=True)
        if r.returncode != 0 or not raw.exists():
            res["lipsync_error"] = (r.stderr or r.stdout)[-400:]; log("[dub] lip-sync failed: " + res["lipsync_error"][-200:])
        else:
            subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(raw), "-i", str(outdir / "dub_mix.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.2", "-c:a", "aac", "-b:a", "192k", "-shortest", str(ls)], check=True)
            raw.unlink(missing_ok=True); res["lipsync"] = str(ls)
    (outdir / "dub.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); log(f"[dub] wrote {out}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    r = dub(a[0], a[1], opt("--from", "hi"), opt("--to", "en"), opt("--translation"), opt("--voice", "clone"), float(opt("--bed", -14)), "--lipsync" in a)
    print(json.dumps(r, ensure_ascii=False, indent=1)[:1500])
