"""Auto-captions: Whisper word timestamps -> styled ASS subtitles -> burned into the video.

usage: python -m creator.captions in.mp4 out.mp4 [--lang hi|en] [--style pop|karaoke|clean] [--words 3] [--pos lower|center|upper]
Styles: pop = two or three big words at a time, the spoken word in yellow; karaoke = one line that fills in as it is
spoken; clean = a plain lower-third line. Works for Devanagari (Kohinoor) and Latin text.
"""
import json, pathlib, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consistency import cfg  # noqa: E402


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)], capture_output=True, text=True)
    d = json.loads(r.stdout); s = d["streams"][0]; n, m = s["r_frame_rate"].split("/")
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": float(n) / float(m), "dur": float(d["format"]["duration"])}


def words(media, lang="hi"):
    """-> [{"w": word, "s": start, "e": end}] from local Whisper (large-v3-turbo, MLX)."""
    from mlx_audio.stt.utils import load
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        wav = t.name
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(media), "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    r = load(cfg.WHISPER).generate(wav, language=lang, word_timestamps=True)
    out = []
    for seg in r.segments or []:
        for w in seg.get("words", []) or []:
            t = w["word"].strip()
            if t:
                out.append({"w": t, "s": float(w["start"]), "e": float(w["end"])})
    pathlib.Path(wav).unlink(missing_ok=True)
    return out


def _ts(x):
    return f"{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"


def chunks(ws, n=3, max_gap=0.6, max_len=1.6):
    out, cur = [], []
    for w in ws:
        if cur and (len(cur) >= n or w["s"] - cur[-1]["e"] > max_gap or w["e"] - cur[0]["s"] > max_len):
            out.append(cur); cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def ass(ws, w, h, style="pop", n=3, pos="lower"):
    deva = any("ऀ" <= ch <= "ॿ" for x in ws for ch in x["w"])
    font = "Kohinoor Devanagari" if deva else "Helvetica Neue"
    size = round(h * (0.058 if style == "pop" else 0.042)); mv = {"lower": round(h * 0.16), "center": round(h * 0.45), "upper": round(h * 0.78)}[pos]
    head = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}", "WrapStyle: 2", "", "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00101010,&H96000000,1,0,0,0,100,100,0,0,1,{max(3, size // 12)},{max(1, size // 30)},2,{round(w * 0.07)},{round(w * 0.07)},{mv},1",
            "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    ev = []
    esc = lambda t: t.replace("{", "(").replace("}", ")")
    for ch in chunks(ws, n if style != "clean" else 7, max_len=1.6 if style != "clean" else 3.2):
        if style == "pop":      # one event per spoken word: the chunk stays, the live word turns yellow and pops
            for i, wd in enumerate(ch):
                end = ch[i + 1]["s"] if i + 1 < len(ch) else wd["e"] + 0.12
                txt = " ".join((r"{\c&H00E6FF&\fscx112\fscy112}" + esc(x["w"]) + r"{\c&HFFFFFF&\fscx100\fscy100}") if j == i else esc(x["w"]) for j, x in enumerate(ch))
                ev.append(f"Dialogue: 0,{_ts(wd['s'])},{_ts(max(end, wd['s'] + 0.08))},Cap,,0,0,0,,{txt}")
        elif style == "karaoke":
            txt = "".join(r"{\k" + str(max(1, round((x["e"] - x["s"]) * 100))) + "}" + esc(x["w"]) + " " for x in ch)
            ev.append(f"Dialogue: 0,{_ts(ch[0]['s'])},{_ts(ch[-1]['e'] + 0.15)},Cap,,0,0,0,,{{\\1c&H00E6FF&\\2c&HFFFFFF&}}{txt.strip()}")
        else:
            ev.append(f"Dialogue: 0,{_ts(ch[0]['s'])},{_ts(ch[-1]['e'] + 0.2)},Cap,,0,0,0,,{' '.join(esc(x['w']) for x in ch)}")
    return "\n".join(head + ev) + "\n"


def burn(video, out, lang="hi", style="pop", n=3, pos="lower", ws=None, log=print):
    info = probe(video); ws = ws if ws is not None else words(video, lang)
    if not ws:
        log("[captions] no speech found; copying the video unchanged")
        subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(video), "-c", "copy", str(out)], check=True); return {"words": 0}
    sub = pathlib.Path(out).with_suffix(".ass"); sub.write_text(ass(ws, info["w"], info["h"], style, n, pos), encoding="utf-8")
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(video), "-vf", f"ass={sub}:fontsdir=/System/Library/Fonts", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)], check=True)
    log(f"[captions] {len(ws)} words burned into {out}")
    return {"words": len(ws), "ass": str(sub), "text": " ".join(x["w"] for x in ws)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    print(burn(a[0], a[1], opt("--lang", "hi"), opt("--style", "pop"), int(opt("--words", 3)), opt("--pos", "lower")))
