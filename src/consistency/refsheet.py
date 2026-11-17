"""Reference sheet: one picture of everything a shot must keep, built from the locked bible.

For the Lightricks "LTX-2.5 22B IC-LoRA Ingredients" (reference-sheet control). The model reads a single composite
image, looped into a still video, and keeps the characters (face and clothes), props and place it shows.
Its card's rules, followed here: one clean panel per element on a black background, no text; each character as a face
close-up plus a body view; props as product-style pictures; one location panel; bigger panels carry over better.

  build(bible, chars={"NAINA": "night", "KABIR": "night"}, location="KIDROOM_DOOR/night", props=["PHONE"], out=...)
      -> (sheet.png, "Reference sheet: ..." text that describes the panels, for the first half of the prompt)
  loop(sheet.png, out.mp4, frames)   the sheet as a still video (at least 121 frames, 24 fps, the output size)

usage: python -m consistency.refsheet <film> OUT.png --chars NAINA/night KABIR/night [--loc KIDROOM_DOOR/night] [--props PHONE DOLL] [--size 1024x576]
"""
import pathlib, subprocess, sys
import numpy as np, cv2
from . import cfg, faces
from .bible import Bible, BibleError

GAP = 8


def _fit(img, w, h, fill=False):
    """Scale to fit inside w x h (or to cover it when fill=True, centre-cropped), on black."""
    H, W = img.shape[:2]; s = (max if fill else min)(w / W, h / H)
    r = cv2.resize(img, (max(1, int(round(W * s))), max(1, int(round(H * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    if fill:
        y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2; return r[y:y + h, x:x + w]
    out = np.zeros((h, w, 3), np.uint8); y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2; out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def _face_crop(img, grow=1.45):
    fs = [f for f in faces.detect(img) if f["det"] >= 0.5]
    if not fs: return img
    x0, y0, x1, y1 = max(fs, key=lambda f: f["w"])["box"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0) * grow / 2
    H, W = img.shape[:2]; a, b, c, d = int(max(0, cx - s)), int(max(0, cy - s * 1.1)), int(min(W, cx + s)), int(min(H, cy + s * 1.1))
    return img[b:d, a:c]


def _on_black(rgba_path):
    im = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if im is None: return None
    if im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255.0; im = (im[..., :3].astype(np.float32) * a).astype(np.uint8)
        ys, xs = np.where(a[..., 0] > 0.05)
        if len(ys): im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return im


def build(bible, chars, location=None, props=(), out="sheet.png", size=None):
    W, H = size or (cfg.W, cfg.H); sheet = np.zeros((H, W, 3), np.uint8); parts = []
    props = [p_ for p_ in props if (bible.M / "_prop" / f"{p_}.png").exists()]      # a prop that exists only in words has no panel
    n = max(1, len(chars)); has_bottom = bool(location or props)
    top_h = int(H * (0.64 if n <= 2 else 0.70)) if has_bottom else H
    bw = (W - GAP * (n + 1)) // n
    for k, (cid, cos) in enumerate(chars.items()):
        x0 = GAP + k * (bw + GAP); y0 = GAP; ph = top_h - 2 * GAP
        fw = int(bw * 0.40); sw = int(bw * 0.17); body_w = bw - fw - sw - 2 * GAP
        front = cv2.imread(str(bible.view(cid, "front"))) if bible.view(cid, "front").exists() else cv2.imread(str(bible.seed(cid)))
        sheet[y0:y0 + ph, x0:x0 + fw] = _fit(_face_crop(front, 1.45), fw, ph, fill=True)      # the face, not the clothes it was photographed in
        sides = [cv2.imread(str(bible.view(cid, v))) for v in ("left", "right") if bible.view(cid, v).exists()]
        for j, sv in enumerate(sides[:2]):
            hh = (ph - GAP) // 2; sheet[y0 + j * (hh + GAP):y0 + j * (hh + GAP) + hh, x0 + fw + GAP:x0 + fw + GAP + sw] = _fit(_face_crop(sv, 1.4), sw, hh, fill=True)
        body = None
        if cos:
            kp = bible.M / cid / f"key_{cos}.rgba.png"; body = _on_black(kp) if kp.exists() else cv2.imread(str(bible.costume(cid, cos)))
        if body is None: body = front
        sheet[y0:y0 + ph, x0 + fw + sw + 2 * GAP:x0 + fw + sw + 2 * GAP + body_w] = _fit(body, body_w, ph)
        c = bible.spec["characters"][cid]; cd = (c.get("costumes", {}).get(cos, {}) or {}).get("desc", "") if cos else ""
        parts.append(f"{'Top row' if has_bottom else 'The sheet'}, block {k + 1} of {n} (character): a face close-up, two smaller side views and a body view of {c.get('who', cid.lower())}, {c.get('look', '')}" + (f", wearing {cd}" if cd else "") + ".")
    if has_bottom:
        y0 = top_h; ph = H - top_h - GAP; x = GAP
        if location:
            lid, _, var = location.partition("/"); lw = int(ph * 16 / 9) if props else W - 2 * GAP; lw = min(lw, W - 2 * GAP - (len(props) * (ph + GAP) if props else 0))
            sheet[y0:y0 + ph, x:x + lw] = _fit(cv2.imread(str(bible.location(lid, var or "master"))), lw, ph, fill=True); x += lw + GAP
            parts.append(f"Bottom row left (setting): {bible.spec['locations'][lid].get('desc', lid.lower())}" + (f", {var.replace('_', ' ')}" if var and var != "master" else "") + ".")
        for pid in props:
            try: pim = cv2.imread(str(bible.prop(pid)))
            except BibleError: pim = None
            if pim is None: continue      # a prop that exists only in words has no panel
            pw = min(ph, W - GAP - x)
            if pw < 60: break
            sheet[y0:y0 + ph, x:x + pw] = _fit(pim, pw, ph); x += pw + GAP
            parts.append(f"Bottom row (prop): {bible.spec['props'][pid].get('desc', pid.lower())}.")
    out = pathlib.Path(out); out.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), sheet)
    return out, "Reference sheet: " + " ".join(parts)


def loop(sheet, out, frames=121, size=None):
    """The still sheet as a video: at least 121 frames (the model's reference bucket), 24 fps, the output size."""
    W, H = size or (cfg.W, cfg.H); n = max(121, int(frames))
    subprocess.run([cfg.FF, "-v", "error", "-y", "-loop", "1", "-i", str(sheet), "-vf", f"scale={W}:{H}:flags=lanczos,format=yuv420p", "-r", str(cfg.FPS), "-frames:v", str(n), "-c:v", "libx264", "-crf", "10", str(out)], check=True)
    return pathlib.Path(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or "--chars" not in a:
        print(__doc__); sys.exit(2)
    def after(k):
        if k not in a: return []
        i = a.index(k) + 1; j = i
        while j < len(a) and not a[j].startswith("--"): j += 1
        return a[i:j]
    size = tuple(int(x) for x in after("--size")[0].split("x")) if after("--size") else None
    chars = {c.partition("/")[0]: c.partition("/")[2] for c in after("--chars")}
    p, text = build(Bible(a[0]), chars, (after("--loc") or [None])[0], after("--props"), a[1], size)
    print(p); print(text)
