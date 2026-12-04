"""Sound: levels that hold from shot to shot, no clipping, no dead air.

Why: the first full cut of Flat 1104 (17 Nov 2026) had dialogue shots near clipping, walking shots about 50 dB
quieter, and one insert with no sound at all. Every take brings its own production sound at whatever level the video
model gave it, and the edit used to lay them in as they came.

  measure(y, sr)            integrated loudness (EBU R128, through ffmpeg), true peak, clipped samples, silence
  level(y, sr, dialogue)    one clip brought to its place: dialogue to DIALOGUE LUFS, everything else to BED LUFS,
                            a silent or near-silent clip filled with room tone, a faint room tone under every clip
                            (so the pauses inside a take are not dead air), never pushed into clipping
  room_tone / tone_bed      the quietest second of a clip, looped without a click, to fill a silent neighbour
  audit(path)               a finished file or mix: clipping, true peak, dead air, overall loudness
usage: python -m consistency.sound audit <file> [--allow-silence 12.0-14.5]
       python -m consistency.sound clip <file>
"""
import io, json, re, subprocess, sys
import numpy as np, soundfile as sf
from . import cfg

DIALOGUE, BED, TONE = -18.0, -31.0, -44.0      # LUFS: speech, a shot without speech (steps, cloth, a door), room tone on its own
UNDER = -52.0      # dB: room tone laid under EVERY clip. A take's own sound drops to digital silence between words and after a line; a room never does
SILENT = -62.0      # below this a clip has no sound worth the name
CEIL = 0.84      # no sample of a levelled clip above this (about -1.5 dBFS)


def _wav(y, sr):
    b = io.BytesIO(); sf.write(b, np.asarray(y, np.float32), sr, format="WAV", subtype="FLOAT"); return b.getvalue()


def measure(y, sr):
    """-> {"lufs", "true_peak_db", "peak_db", "rms_db", "clipped", "silent", "seconds"}. lufs is None for a clip too
    short or too quiet to measure. clipped: samples in runs of 3 or more at full scale (a flat top)."""
    y = np.asarray(y, np.float32); y = y if y.ndim == 2 else y[:, None]; n = len(y)
    if n == 0:
        return {"lufs": None, "true_peak_db": None, "peak_db": -120.0, "rms_db": -120.0, "clipped": 0, "silent": True, "seconds": 0.0}
    peak = float(np.abs(y).max()); rms = float(np.sqrt((y ** 2).mean())); full = (np.abs(y).max(1) >= 0.999).astype(np.int8)
    runs = np.diff(np.concatenate([[0], full, [0]])); starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]; clipped = int(sum(e - s for s, e in zip(starts, ends) if e - s >= 3))
    lufs = tp = None
    if n > 0.45 * sr and rms > 1e-5:
        err = subprocess.run([cfg.FF, "-hide_banner", "-nostats", "-f", "wav", "-i", "-", "-af", "ebur128=peak=true", "-f", "null", "-"], input=_wav(y, sr), capture_output=True).stderr.decode("utf-8", "replace")
        tail = err[err.rfind("Summary:"):] if "Summary:" in err else ""
        m = re.search(r"I:\s+(-?[0-9.]+|-inf) LUFS", tail); t = re.search(r"Peak:\s+(-?[0-9.]+|-inf) dBFS", tail)
        if m and m.group(1) != "-inf": lufs = float(m.group(1))
        if t and t.group(1) != "-inf": tp = float(t.group(1))
    rdb = 20 * np.log10(rms + 1e-9)
    return {"lufs": lufs, "true_peak_db": tp, "peak_db": round(20 * np.log10(peak + 1e-9), 1), "rms_db": round(float(rdb), 1), "clipped": clipped,
            "silent": bool(rdb < SILENT or (lufs is not None and lufs < SILENT) or (lufs is None and rdb < -50)), "seconds": round(n / sr, 2)}


def room_tone(y, sr, seconds=1.0):
    """The quietest stretch of a clip that still has sound in it: the room on its own. -> samples or None."""
    y = np.asarray(y, np.float32); w = int(seconds * sr)
    if len(y) < 2 * w: return None
    hop = w // 4; lv = [(float(np.sqrt((y[i:i + w] ** 2).mean())), i) for i in range(0, len(y) - w, hop)]; lv = [x for x in lv if x[0] > 10 ** (-75 / 20)]
    if not lv: return None
    return y[min(lv)[1]:min(lv)[1] + w].copy()


def tone_bed(grain, n, sr, seed=7):
    """n samples of room tone from one grain: the grain and its mirror image, overlapped, so the loop has no seam."""
    if grain is None or not len(grain):      # no neighbour has any sound: a very quiet brown noise, so the track is never digital silence
        rng = np.random.default_rng(seed); x = np.cumsum(rng.standard_normal((n + sr, 2)), 0); x -= x.mean(0); x = x - np.convolve(x[:, 0], np.ones(2048) / 2048, "same")[:, None]
        x = x[:n] / (np.abs(x[:n]).max() + 1e-9); return (x * 10 ** (-58 / 20)).astype(np.float32)
    g = grain if grain.ndim == 2 else np.stack([grain, grain], 1); loop = np.concatenate([g, g[::-1]]); xf = min(len(g) // 4, int(0.1 * sr)); out = np.zeros((n + len(loop), g.shape[1]), np.float32); pos = 0
    env = np.ones(len(loop), np.float32); env[:xf] = np.linspace(0, 1, xf); env[-xf:] = np.linspace(1, 0, xf)
    while pos < n:
        out[pos:pos + len(loop)] += loop * env[:, None]; pos += len(loop) - xf
    return out[:n]


def level(y, sr, dialogue, tone=None):
    """One clip brought to its place in the mix. -> (samples, info). info: what was measured, the gain used, whether
    room tone was laid in, and "problem" when the take's own sound is damaged (clipped)."""
    y = np.asarray(y, np.float32); y = y if y.ndim == 2 else np.stack([y, y], 1); m = measure(y, sr); info = {"in": m, "dialogue": bool(dialogue)}
    def bed(n, target):      # by plain level: room tone is too quiet for the loudness meter's gate
        b = tone_bed(tone, n, sr); r = 20 * np.log10(float(np.sqrt((b ** 2).mean())) + 1e-9)
        return b * 10 ** (float(np.clip(target - r, -40, 50)) / 20)
    if m["silent"] or m["lufs"] is None:
        info.update(gain_db=None, filled="room tone only: the take has no sound"); out = bed(len(y), TONE) if len(y) else y
        if dialogue: info["problem"] = "a dialogue shot with no sound"
        return out.astype(np.float32), info
    if m["clipped"] > 0.0005 * len(y):
        info["problem"] = f"the take's own sound is clipped ({m['clipped']} samples at full scale): levelling cannot repair it"
    gain = float(np.clip((DIALOGUE if dialogue else BED) - m["lufs"], -30.0, 20.0)); out = y * 10 ** (gain / 20); pk = float(np.abs(out).max())
    if pk > CEIL: out = out * (CEIL / pk); gain += 20 * np.log10(CEIL / pk)
    info["gain_db"] = round(gain, 1)
    if not dialogue and m["lufs"] + gain < TONE - 4:      # still almost nothing after the most gain it may have: room tone under it
        out = out + bed(len(y), TONE); info["filled"] = "room tone under a very quiet take"
    else:
        out = out + bed(len(y), UNDER)      # far under the take's own sound, but there: no pause falls to nothing
    return out.astype(np.float32), info


def silences(y, sr, min_s=1.0, floor_db=-60.0):
    """Stretches of dead air. -> [(from_s, to_s), ...]"""
    y = np.asarray(y, np.float32); mono = np.abs(y).max(1) if y.ndim == 2 else np.abs(y); w = int(0.05 * sr)
    if len(mono) < w: return []
    lv = 20 * np.log10(np.sqrt((mono[: len(mono) // w * w].reshape(-1, w) ** 2).mean(1)) + 1e-9); quiet = lv < floor_db; out = []; s = None
    for i, q in enumerate(list(quiet) + [False]):
        if q and s is None: s = i
        if not q and s is not None:
            if (i - s) * 0.05 >= min_s: out.append((round(s * 0.05, 2), round(i * 0.05, 2)))
            s = None
    return out


def read(path):
    raw = subprocess.run([cfg.FF, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", "48000", "-f", "wav", "-"], capture_output=True).stdout
    if not raw: return np.zeros((0, 2), np.float32), 48000
    y, sr = sf.read(io.BytesIO(raw), dtype="float32"); return (y if y.ndim == 2 else np.stack([y, y], 1)), sr


def audit(path, allow_silence=(), lufs_range=(-17.0, -12.0)):
    """A finished file (or mix) judged for sound. allow_silence: [(from_s, to_s), ...] stretches that are meant to be
    silent. -> {"ok", "problems", "lufs", "true_peak_db", "clipped", "silences"}"""
    y, sr = read(path); probs = []
    if not len(y):
        return {"ok": False, "problems": ["the file has no sound track"], "lufs": None, "true_peak_db": None, "clipped": 0, "silences": []}
    m = measure(y, sr); dead = [s for s in silences(y, sr) if not any(a - 0.05 <= s[0] and s[1] <= b + 0.05 for a, b in allow_silence)]
    if m["clipped"] > 0: probs.append(f"clipping: {m['clipped']} samples at full scale")
    if m["true_peak_db"] is not None and m["true_peak_db"] > -0.9: probs.append(f"true peak {m['true_peak_db']:+.1f} dBTP (must stay under -1)")
    if m["lufs"] is None: probs.append("the sound track is silent")
    elif not lufs_range[0] <= m["lufs"] <= lufs_range[1]: probs.append(f"overall loudness {m['lufs']:.1f} LUFS (expected {lufs_range[0]} to {lufs_range[1]})")
    for a, b in dead[:8]: probs.append(f"dead air from {a:.1f} s to {b:.1f} s")
    return {"ok": not probs, "problems": probs, "lufs": m["lufs"], "true_peak_db": m["true_peak_db"], "peak_db": m["peak_db"], "clipped": m["clipped"], "silences": dead, "seconds": m["seconds"]}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    if a[0] == "audit":
        allow = [tuple(float(v) for v in x.split("-")) for x in (a[a.index("--allow-silence") + 1].split(",") if "--allow-silence" in a else [])]
        r = audit(a[1], allow); print("JSON:" + json.dumps(r)); sys.exit(0 if r["ok"] else 1)
    y, sr = read(a[1]); print("JSON:" + json.dumps(measure(y, sr)))
