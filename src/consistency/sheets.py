"""Contact sheets for the per-scene review: masters on top, every shot in order with zoomed faces and hands.

The scene sheet is what a reviewer (Claude with vision, or a person) signs off before the edit is allowed to build.
Each row shows the shot's start still, five frames across the take, the master face next to the faces found in the
take, and zoomed hand crops, plus the automatic numbers and anything flagged.
"""
import json, pathlib
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from . import cfg, faces
from .shotqc import read_frames

BG = (18, 18, 20)


def font(n, deva=False):
    first = ("/System/Library/Fonts/Kohinoor.ttc", "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc") if deva else ()
    for f in first + ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except Exception:
            pass
    return ImageFont.load_default()


def pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fit(im, w, h):
    r = max(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def label(im, text, sub="", color=(255, 220, 90)):
    d = ImageDraw.Draw(im); w, h = im.size
    d.rectangle((0, h - 24, w, h), fill=(0, 0, 0))
    d.text((6, h - 21), text, fill=color, font=font(15))
    if sub:
        d.text((w - 6 - d.textlength(sub, font=font(14)), h - 20), sub, fill=(170, 230, 170), font=font(14))
    return im


def crop_box(bgr, box, grow, size):
    H, W = bgr.shape[:2]; x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * grow / 2
    a, b, c, d = int(max(0, cx - s)), int(max(0, cy - s)), int(min(W, cx + s)), int(min(H, cy + s))
    if c - a < 8 or d - b < 8:
        return Image.new("RGB", (size, size), (40, 40, 40))
    return fit(pil(bgr[b:d, a:c]), size, size)


def wrap(text, n):
    out, cur = [], ""
    for w in str(text).split():
        if len(cur) + len(w) + 1 > n:
            out.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + ([cur] if cur else [])


def master_face(scene, cid, size):
    im = faces.read(scene.bible.seed(cid)); f = faces.detect(im)
    return crop_box(im, f[0]["box"], 1.7, size) if f else Image.new("RGB", (size, size), (40, 40, 40))


def shot_row(scene, shot, W):
    """-> PIL image, one row for the scene sheet."""
    TW, TH, Z, LBL = 320, 180, 132, 330
    take, rec = scene.accepted(shot["id"])
    row = Image.new("RGB", (W, TH + Z + 14), BG); d = ImageDraw.Draw(row)
    status = (rec or {}).get("status", "not rendered"); qc = (rec or {}).get("qc", {})
    col = (120, 230, 120) if status == "accepted" and not qc.get("flags") else (255, 200, 80) if status == "accepted" else (255, 90, 90)
    d.text((8, 4), f"{shot['id']}  [{shot.get('kind', 'beat')}]", fill=(255, 255, 255), font=font(24))
    d.text((8, 34), status.upper() + (f"  take {rec['take']}" if take else ""), fill=col, font=font(15))
    chars = scene.shot_chars(shot); y = 56
    lines = [f"cast: " + ", ".join(f"{c}/{scene.cast.get(c, '?')}" + ("" if v.get("face", True) else " (no face)" if v.get("why") == "no face" else " (back)") for c, v in chars.items()) or "cast: none"]
    for c, v in qc.get("ids", {}).items():
        if "p20" in v:
            lines.append(f"id {c}: {v['p20']:.2f} (need {v['need']:.2f}) min {v['min']:.2f} margin {v['margin']:.2f}")
    if qc.get("motion"):
        lines.append(f"motion mean {qc['motion']['mean']} peak {qc['motion']['peak']}")
    if qc.get("words") is not None:
        lines.append(f"words {qc['words']:.2f}: {qc.get('heard', '')[:40]}")
    if qc.get("hands"):
        lines.append(f"hands/frame {qc['hands'].get('hands_per_frame')} conf {qc['hands'].get('conf_mean')}")
    for fl in qc.get("flags", []):
        lines.append("FLAG: " + fl)
    if status != "accepted":
        lines.append("WHY: " + str((rec or {}).get("why", "")))
    for ms in shot.get("must_see", []):
        lines.append("must see: " + ms)
    for ln in lines:
        for wl in wrap(ln, 46):
            if y > TH + Z - 6:
                break
            deva = any("\u0900" <= ch <= "\u097f" for ch in wl)
            d.text((8, y), wl, fill=(255, 170, 60) if ln.startswith(("FLAG", "WHY")) else (200, 200, 200), font=font(13, deva)); y += 16
    x = LBL
    sp = scene.still_path(shot["still"]) if shot.get("still") else None
    if sp and sp.exists():
        row.paste(label(fit(Image.open(sp).convert("RGB"), TW, TH), "start still"), (x, 0))
    elif sp and sp.with_name(sp.stem + ".rejected.png").exists():
        row.paste(label(fit(Image.open(sp.with_name(sp.stem + ".rejected.png")).convert("RGB"), TW, TH), "REJECTED still", color=(255, 90, 90)), (x, 0))
    x += TW + 6
    if take is None:
        return row
    frames = read_frames(take)
    if shot.get("use"):
        frames = frames[int(shot["use"][0] * cfg.FPS):int(shot["use"][1] * cfg.FPS) if shot["use"][1] else None]
    n = len(frames)
    pick = [int(v) for v in np.linspace(1, n - 2, 5)]
    for i in pick:
        row.paste(label(fit(pil(frames[i]), TW, TH), f"{i / cfg.FPS:.1f}s"), (x, 0)); x += TW + 4
    # zoom strip: master face | faces in take | hands
    zx = LBL; zy = TH + 8; g = scene.bible.gallery()
    for c, v in chars.items():
        if not v.get("face", True):
            continue
        row.paste(label(master_face(scene, c, Z), f"MASTER {c}", color=(120, 200, 255)), (zx, zy)); zx += Z + 4
        for i in [int(v2) for v2 in np.linspace(2, n - 3, 4)]:
            fs = faces.detect(frames[i]); got, _ = faces.assign(fs, g, [c])
            if got[c] is not None:
                row.paste(label(crop_box(frames[i], got[c]["box"], 1.7, Z), f"{i / cfg.FPS:.1f}s", f"{got[c]['sim']:.2f}"), (zx, zy))
            else:
                row.paste(label(Image.new("RGB", (Z, Z), (40, 40, 40)), "no face"), (zx, zy))
            zx += Z + 4
        zx += 10
    hb, hf = qc.get("hand_boxes", []), qc.get("hand_frames", [])
    shown = 0
    for boxes, fi in zip(hb, hf):
        for b in boxes:
            if shown >= 5 or zx + Z > W:
                break
            if 0 <= fi < n:
                row.paste(label(crop_box(frames[fi], b, 1.6, Z), f"hand {fi / cfg.FPS:.1f}s", color=(255, 160, 220)), (zx, zy)); zx += Z + 4; shown += 1
    return row


def join_row(scene, r, W):
    """Strip for one join: the last two frames of A, the first two of B, its class and any warning."""
    from . import cuts
    TW, TH = 224, 126; row = Image.new("RGB", (W, TH + 10), (28, 28, 34)); d = ImageDraw.Draw(row)
    col = {"continuous": (120, 230, 120), "match": (120, 230, 120), "cut": (200, 200, 200)}.get(r.get("class"), (255, 120, 90))
    if r.get("warn"): col = (255, 170, 60)
    d.text((8, 6), f"JOIN {r['a']} > {r['b']}", fill=(255, 255, 255), font=font(16)); d.text((8, 28), str(r.get("class", "")).upper(), fill=col, font=font(15))
    if "difference" in r: d.text((8, 50), f"difference {r['difference']}  (motion before {r['motion_before']})", fill=(190, 190, 190), font=font(12))
    y = 68
    for wl in [l for w in r.get("warn", []) for l in wrap("! " + w, 46)][:4]:
        d.text((8, y), wl, fill=(255, 170, 60), font=font(12)); y += 15
    A, B = cuts.used(scene, r["a"]), cuts.used(scene, r["b"])
    if A is not None and B is not None and "a_frame" in r:
        x = 330
        for lab, fr in ((f"{r['a']} -1", A[max(0, r["a_frame"] - 1)]), (f"{r['a']} out", A[r["a_frame"]]), (f"{r['b']} in", B[r["b_frame"]]), (f"{r['b']} +1", B[min(len(B) - 1, r["b_frame"] + 1)])):
            row.paste(label(fit(pil(fr), TW, TH), lab), (x, 5)); x += TW + (22 if lab.endswith("out") else 4)
    return row


def scene_sheet(scene, log=print):
    W = 330 + 6 * 326 + 8
    from . import cuts
    order = [s["id"] for s in scene.shots]; by = {s["id"]: s for s in scene.shots}      # shots in file order; joins of every edit are listed under their first shot
    cp = scene.D / "qc" / "cuts.json"; joins = {}
    for r in (json.loads(cp.read_text()) if cp.exists() else []):
        joins.setdefault(r["a"], []).append(r)
    rows = []
    for sid in order:
        rows.append(shot_row(scene, by[sid], W))
        for r in joins.get(sid, []):
            if r.get("class") != "missing":
                rows.append(join_row(scene, r, W))
    # reference strip
    TW, TH = 300, 169; refs = []
    for c, cos in scene.cast.items():
        refs.append((f"MASTER {c}/{cos}", scene.bible.costume(c, cos)))
    loc = scene.spec.get("location")
    if loc:
        lid, _, var = loc.partition("/")
        refs.append((f"LOCATION {loc}", scene.bible.location(lid, var or "master")))
    for extra in scene.spec.get("locations_extra", []):
        lid, _, var = extra.partition("/"); refs.append((f"LOCATION {extra}", scene.bible.location(lid, var or "master")))
    for p in scene.spec.get("props", []):
        pp = scene.bible.M / "_prop" / f"{p}.png"
        if pp.exists():
            refs.append((f"PROP {p}", pp))
    head = 70 + TH + 12
    sheet = Image.new("RGB", (W, head + sum(r.height + 6 for r in rows) + 8), BG); d = ImageDraw.Draw(sheet)
    lock = scene.lock
    d.text((8, 8), f"SCENE {scene.id}: {scene.spec.get('title', '')}", fill=(255, 255, 255), font=font(28))
    d.text((8, 44), f"bible locked {lock['locked_at']} by {lock['locked_by']} | approved by {lock.get('approved_by') or 'nobody yet'} | identity is measured against the masters below", fill=(170, 170, 170), font=font(14))
    x = 8
    for lab, p in refs:
        if x + TW > W:
            break
        sheet.paste(label(fit(Image.open(p).convert("RGB"), TW, TH), lab, color=(120, 200, 255)), (x, 70)); x += TW + 6
    y = head
    for r in rows:
        d.line((0, y - 3, W, y - 3), fill=(60, 60, 60)); sheet.paste(r, (0, y)); y += r.height + 6
    out = scene.D / "sheets" / f"{scene.id}_scene.jpg"
    sheet.save(out, quality=88); log(f"[sheet] {out}")
    return out


def shot_sheet(scene, shot, log=print):
    """12 frames of the accepted take at a readable size, for a close look at motion and anatomy."""
    take, rec = scene.accepted(shot["id"])
    if take is None:
        return None
    frames = read_frames(take); n = len(frames); TW, TH = 480, 270
    pick = [int(v) for v in np.linspace(0, n - 1, 12)]
    sheet = Image.new("RGB", (4 * (TW + 4) + 4, 3 * (TH + 4) + 44), BG); d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{scene.id} / {shot['id']}  take {rec['take']}  flags: {rec['qc'].get('flags') or 'none'}", fill=(255, 255, 255), font=font(20))
    for k, i in enumerate(pick):
        sheet.paste(label(fit(pil(frames[i]), TW, TH), f"frame {i}  {i / cfg.FPS:.2f}s"), (4 + (k % 4) * (TW + 4), 40 + (k // 4) * (TH + 4)))
    out = scene.D / "sheets" / f"{shot['id']}_take.jpg"; sheet.save(out, quality=88); log(f"[sheet] {out}")
    return out
