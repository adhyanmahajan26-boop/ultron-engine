"""Thumbnails, posters and carousels: real typography (PIL) over a generated or supplied picture.

Image models misspell long titles, so the words are set by code: auto-fitted bold type with an outline, a scrim behind
it for contrast, and *starred* words in the accent colour. Works for Devanagari (Kohinoor) and Latin text.

usage:
  python -m creator.thumbs thumb out.png --image bg.png --title "THE *HAUNTED* HAVELI" [--sub "Full film out now"]
         [--size youtube|poster|square|story|portrait] [--pos left|right|center|bottom|top] [--accent "#FFD400"]
  python -m creator.thumbs carousel outdir --slides slides.json [--image bg.png] [--accent "#FFD400"] [--brand "@handle"]
slides.json: [{"title": "5 *shots* every reel needs", "body": "optional smaller text"}, ...]  -> 1080x1350 slides
"""
import json, pathlib, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZES = {"youtube": (1280, 720), "poster": (1200, 1800), "square": (1080, 1080), "story": (1080, 1920), "portrait": (1080, 1350)}
LATIN = ["/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf", "/System/Library/Fonts/Helvetica.ttc"]
BODY = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"]
DEVA = ["/System/Library/Fonts/Kohinoor.ttc", "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc"]


def _font(text, size, body=False):
    deva = any("ऀ" <= ch <= "ॿ" for ch in text)
    for f in (DEVA if deva else (BODY if body else LATIN)):
        try:
            return ImageFont.truetype(f, size, index=(2 if deva and f.endswith("Kohinoor.ttc") else 0)) if deva else ImageFont.truetype(f, size)
        except Exception:
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                continue
    return ImageFont.load_default()


def cover(im, w, h):
    r = max(w / im.width, h / im.height); im = im.resize((round(im.width * r) + 1, round(im.height * r) + 1), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def _tokens(text):
    """'THE *HAUNTED* HAVELI' -> [(word, accent?)]"""
    out, acc = [], False
    for part in text.replace("\n", " \n ").split(" "):
        if not part:
            continue
        w = part
        if w.startswith("*"): acc = True; w = w[1:]
        end = w.endswith("*")
        if end: w = w[:-1]
        if w: out.append((w, acc))
        if end: acc = False
    return out


def _layout(d, tokens, font, maxw):
    lines, cur, curw = [], [], 0; sp = d.textlength(" ", font=font)
    for w, a in tokens:
        if w == "\n":
            lines.append(cur); cur, curw = [], 0; continue
        ww = d.textlength(w, font=font)
        if cur and curw + sp + ww > maxw:
            lines.append(cur); cur, curw = [], 0
        cur.append((w, a, ww)); curw += (sp if len(cur) > 1 else 0) + ww
    return lines + ([cur] if cur else [])


def _bgr(hexcol):
    h = hexcol.lstrip("#"); return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _draw_shaped(im, text, box, accent, color, align, max_size, min_size, stroke):
    """Devanagari (and any script that needs shaping): Pillow here has no HarfBuzz, so vowel signs land in the wrong
    place. libass shapes correctly, so the words are rendered by ffmpeg's ass filter on a clear canvas and pasted in."""
    import subprocess, tempfile
    w, h = im.size; x0, y0, x1, y1 = [round(v) for v in box]; size = max_size or round((y1 - y0) * 0.5)
    an = {"left": 7, "center": 8, "right": 9}[align]
    body = "".join((r"{\c" + _bgr(accent) + "}" + t + r"{\c" + _bgr(color) + "}" if a else t) + " " for t, a in _tokens(text) if t != "\n").strip()
    with tempfile.TemporaryDirectory() as td:
        for _ in range(14):
            ass = "\n".join(["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}", "WrapStyle: 0", "", "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                f"Style: T,Kohinoor Devanagari,{size},{_bgr(color)},{_bgr(color)},&H00000000&,&H00000000&,1,0,0,0,100,100,0,0,1,{max(2, size // 14) if stroke else 0},0,{an},{x0},{w - x1},{y0},1",
                "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", f"Dialogue: 0,0:00:00.00,0:00:05.00,T,,0,0,0,,{body}", ""])
            f = pathlib.Path(td) / "t.ass"; f.write_text(ass, encoding="utf-8"); out = pathlib.Path(td) / "t.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black@0.0:s={w}x{h}:d=1,format=rgba", "-vf", f"ass={f}:alpha=1:fontsdir=/System/Library/Fonts", "-frames:v", "1", str(out)], check=True)
            layer = Image.open(out).convert("RGBA"); bb = layer.getchannel("A").getbbox()
            if bb is None or (bb[3] <= y1 + 2 and bb[2] <= x1 + 4) or size <= min_size:
                break
            size = round(size * 0.9)
    im.paste(layer, (0, 0), layer)
    return bb[3] if bb else y0


def draw_text(im, text, box, accent="#FFD400", color="#FFFFFF", align="left", max_size=None, min_size=22, body=False, upper=False, stroke=True):
    """Fit `text` into box (x0,y0,x1,y1) with the largest size that fits. -> bottom y of the text."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return _draw_shaped(im, text, box, accent, color, align, max_size, min_size, stroke)
    d = ImageDraw.Draw(im); x0, y0, x1, y1 = box; text = text.upper() if upper else text; toks = _tokens(text)
    size = max_size or round((y1 - y0) * 0.5)
    while size > min_size:
        f = _font(text, size, body); lines = _layout(d, toks, f, x1 - x0); lh = round(size * (1.2 if body else 1.06))
        if len(lines) * lh <= (y1 - y0) and all(sum(w[2] for w in ln) + d.textlength(" ", font=f) * (len(ln) - 1) <= x1 - x0 for ln in lines):
            break
        size = round(size * 0.93)
    f = _font(text, size, body); lines = _layout(d, toks, f, x1 - x0); lh = round(size * (1.2 if body else 1.06)); sp = d.textlength(" ", font=f)
    y = y0; sw = max(2, size // 14) if stroke else 0
    for ln in lines:
        lw = sum(w[2] for w in ln) + sp * (len(ln) - 1)
        x = x0 if align == "left" else (x1 - lw if align == "right" else x0 + (x1 - x0 - lw) / 2)
        for w, a, ww in ln:
            d.text((x, y), w, font=f, fill=accent if a else color, stroke_width=sw, stroke_fill="#000000")
            x += ww + sp
        y += lh
    return y


def scrim(im, side="left", strength=0.7):
    """Darken the side that carries the words so they read on any picture."""
    w, h = im.size; g = Image.new("L", (w, h), 0); px = g.load()
    for i in range(w if side in ("left", "right") else h):
        t = i / ((w if side in ("left", "right") else h) - 1)
        v = {"left": 1 - t / 0.62, "right": (t - 0.38) / 0.62, "bottom": (t - 0.38) / 0.62, "top": 1 - t / 0.62}[side]
        v = int(255 * strength * max(0.0, min(1.0, v)))
        if side in ("left", "right"):
            for j in range(0, h): px[i, j] = v
        else:
            for j in range(0, w): px[j, i] = v
    return Image.composite(Image.new("RGB", (w, h), (0, 0, 0)), im, g)


def thumb(out, image=None, title="", sub="", size="youtube", pos="left", accent="#FFD400", bg="#101018"):
    w, h = SIZES[size]; im = cover(Image.open(image).convert("RGB"), w, h) if image else Image.new("RGB", (w, h), bg)
    m = round(w * 0.05)
    if pos in ("left", "right"):
        im = scrim(im, pos); bw = round(w * 0.52); x0 = m if pos == "left" else w - m - bw
        yb = draw_text(im, title, (x0, round(h * 0.16), x0 + bw, round(h * 0.74)), accent, align=pos, upper=True)
        if sub: draw_text(im, sub, (x0, yb + round(h * 0.02), x0 + bw, round(h * 0.92)), accent, align=pos, body=True, max_size=round(h * 0.07))
    elif pos == "center":
        im = Image.blend(im, Image.new("RGB", (w, h), (0, 0, 0)), 0.45)
        yb = draw_text(im, title, (m, round(h * 0.22), w - m, round(h * 0.70)), accent, align="center", upper=True)
        if sub: draw_text(im, sub, (m, yb + round(h * 0.02), w - m, round(h * 0.9)), accent, align="center", body=True, max_size=round(h * 0.06))
    else:
        im = scrim(im, pos); top = pos == "top"
        box = (m, round(h * 0.05), w - m, round(h * 0.36)) if top else (m, round(h * 0.62), w - m, round(h * 0.88))
        yb = draw_text(im, title, box, accent, align="center", upper=True)
        if sub: draw_text(im, sub, (m, yb + round(h * 0.01), w - m, yb + round(h * 0.09)), accent, align="center", body=True, max_size=round(h * 0.045))
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True); im.save(out, quality=94)
    return str(out)


def carousel(outdir, slides, image=None, accent="#FFD400", brand="", bg="#0E0F1A"):
    """Swipe carousel, 1080x1350: slide 1 is the cover (picture + title), the rest are numbered text slides."""
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True); w, h = SIZES["portrait"]; m = 84; made = []
    base = cover(Image.open(image).convert("RGB"), w, h) if image else None
    for i, s in enumerate(slides):
        if i == 0 and base is not None:
            im = scrim(base.copy(), "bottom", 0.9)
            yb = draw_text(im, s["title"], (m, round(h * 0.56), w - m, round(h * 0.84)), accent, align="left", upper=True)
            if s.get("body"): draw_text(im, s["body"], (m, yb + 12, w - m, round(h * 0.93)), accent, body=True, max_size=44)
        else:
            im = (base.copy().filter(ImageFilter.GaussianBlur(40)) if base is not None else Image.new("RGB", (w, h), bg))
            if base is not None: im = Image.blend(im, Image.new("RGB", (w, h), (8, 8, 14)), 0.72)
            d = ImageDraw.Draw(im); d.text((m, m), f"{i:02d}" if base is not None else f"{i + 1:02d}", font=_font("0", 120), fill=accent)
            yb = draw_text(im, s["title"], (m, 300, w - m, 760), accent, align="left", upper=True, max_size=110)
            if s.get("body"): draw_text(im, s["body"], (m, yb + 36, w - m, h - 220), accent, color="#D8DAEA", body=True, max_size=52, stroke=False)
        d = ImageDraw.Draw(im)
        if brand: d.text((m, h - 110), brand, font=_font(brand, 34, True), fill="#C8CAD8")
        n = len(slides)
        for k in range(n):      # page dots, drawn (the text fonts have no dot glyphs)
            cx = w - m - (n - 1 - k) * 30; r = 8
            d.ellipse((cx - r, h - 96 - r, cx + r, h - 96 + r), fill="#FFFFFF" if k == i else None, outline="#C8CAD8", width=2)
        p = outdir / f"slide_{i + 1:02d}.png"; im.save(p); made.append(str(p))
    return made


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[0] == "thumb":
        print(thumb(a[1], opt("--image"), opt("--title", ""), opt("--sub", ""), opt("--size", "youtube"), opt("--pos", "left"), opt("--accent", "#FFD400")))
    else:
        print(carousel(a[1], json.loads(pathlib.Path(opt("--slides")).read_text()), opt("--image"), opt("--accent", "#FFD400"), opt("--brand", "")))
