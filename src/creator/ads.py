"""Ad variations from ONE product shot: the same product placed in different scenes, with headline and call to action.

usage: python -m creator.ads product.png outdir [--name "Noor perfume"] [--headline "Wear the *night*"] [--cta "Shop now"]
       [--scenes marble,sunlit,festive,...] [--n 6] [--aspect 4:5|9:16|1:1|16:9] [--video]
Every variation is an EDIT of the product photo (the bottle, label and colours stay), never a fresh picture. The words
are set by code (creator.thumbs), so brand names are never misspelt. --video also renders a slow push-in clip of each
scene with LTX (about 90 s each, one at a time).
"""
import json, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from PIL import Image  # noqa: E402
from consistency import cfg, imagegen  # noqa: E402
from consistency.heavy import heavy  # noqa: E402
from creator import thumbs  # noqa: E402

KEEP = ("Keep the product exactly as it is: the same shape, proportions, colours and material, and exactly the markings it already has. "
        "Add no text, label, logo or engraving that is not already on it. Do not redraw or restyle the product. ")
ROOM = " Compose the picture with the product in the upper two thirds and calm empty space in the lower third."
SCENES = {
    "marble": "Place it on a white marble counter with soft morning window light and a gentle shadow, a few eucalyptus leaves out of focus behind it.",
    "sunlit": "Place it on a sunlit linen cloth by a window, warm golden-hour light, long soft shadows, a cup and an open book blurred in the background.",
    "dark_luxe": "Place it on black polished stone with a single hard spotlight from above, deep shadows, a thin rim of light on its edges, luxury advertising photograph.",
    "festive": "Place it among lit clay diyas, marigold petals and a brass tray on a wooden table at night, warm festive glow, bokeh lights behind.",
    "nature": "Place it on a mossy rock beside a clear stream in a green forest, dappled sunlight, fresh and natural.",
    "pastel": "Place it on a plain pastel peach backdrop with a matching arch and sphere props, soft even studio light, minimal modern set.",
    "splash": "Place it on wet dark slate with water splashing around its base, droplets frozen in the air, dramatic side light.",
    "lifestyle": "A hand holds it up in front of a softly blurred modern living room, natural daylight, candid lifestyle photograph.",
    "neon": "Place it on a glossy surface reflecting magenta and cyan neon light, night city bokeh behind, bold and modern.",
    "desk": "Place it on a tidy wooden desk beside a laptop and a small plant, soft daylight from the side, clean workspace look.",
}
SIZE = {"4:5": ("864x1088", "portrait"), "9:16": ("576x1024", "story"), "1:1": ("1024x1024", "square"), "16:9": ("1024x576", "youtube")}


def variations(product, outdir, scenes=None, n=6, aspect="4:5", name="", headline="", cta="", accent="#FFD400", video=False, log=print):
    product, outdir = pathlib.Path(product), pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    keys = (scenes or list(SCENES))[:n]; size, tsize = SIZE[aspect]; made = []
    for k in keys:
        raw = outdir / f"{k}.png"
        if not raw.exists():
            imagegen.edit([product], KEEP + SCENES.get(k, k) + (ROOM if (headline or cta or name) else "") + " Photorealistic commercial product photograph, sharp focus on the product.", raw, size=size, log=lambda *_: None)
        item = {"scene": k, "image": str(raw)}
        if headline or cta or name:
            W, H = thumbs.SIZES[tsize]; im = thumbs.scrim(thumbs.cover(Image.open(raw).convert("RGB"), W, H), "bottom", 0.82); m = round(W * 0.07)
            y = round(H * 0.70)
            if name: y = thumbs.draw_text(im, name, (m, y, W - m, y + round(H * 0.05)), accent, color="#E8E8F0", body=True, max_size=round(H * 0.032), stroke=False) + 6
            if headline: y = thumbs.draw_text(im, headline, (m, y, W - m, round(H * 0.90)), accent, upper=True, max_size=round(H * 0.075))
            if cta:
                from PIL import ImageDraw
                d = ImageDraw.Draw(im); f = thumbs._font(cta, round(H * 0.028), True); tw = d.textlength(cta, font=f); bx, by = m, round(H * 0.915)
                d.rounded_rectangle((bx, by, bx + tw + 56, by + round(H * 0.052)), radius=round(H * 0.026), fill=accent)
                d.text((bx + 28, by + round(H * 0.011)), cta, font=f, fill="#101018")
            ad = outdir / f"{k}_ad.png"; im.save(ad); item["ad"] = str(ad)
        if video:
            clip = outdir / f"{k}.mp4"; w, h = (int(v) for v in size.split("x"))
            if not clip.exists():
                still = outdir / f"{k}.first.png"; imagegen.fit(raw, still, w, h)
                cmd = ["uv", "run", "ltx-2-mlx", "generate", "--distilled", "--model", str(cfg.LTX_PACK), "--prompt",
                       "The camera slowly dollies in toward the product as the light glints softly across its surface; the background stays softly out of focus. Calm, premium commercial. Quiet room tone.",
                       "--height", str(h), "--width", str(w), "--frames", "73", "--frame-rate", "24", "--seed", "7", "-o", str(clip), "--image", str(still), "0", "1.0"]
                t = time.time()
                with heavy("ltx", log):
                    subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(outdir / f"{k}.ltx.log", "w"), stderr=subprocess.STDOUT)
                log(f"[ads] {k} clip rendered in {time.time() - t:.0f}s")
            item["video"] = str(clip)
        made.append(item); log(f"[ads] {k} ready")
    (outdir / "ads.json").write_text(json.dumps(made, indent=1))
    return made


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    sc = opt("--scenes"); r = variations(a[0], a[1], sc.split(",") if sc else None, int(opt("--n", 6)), opt("--aspect", "4:5"), opt("--name", ""), opt("--headline", ""), opt("--cta", ""), opt("--accent", "#FFD400"), "--video" in a)
    print(json.dumps(r, indent=1))
