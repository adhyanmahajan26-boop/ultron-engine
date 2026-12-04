# product_qa.py VIDEO REGIONS.json OUTPREFIX
# Writes OUTPREFIX_contact.jpg, OUTPREFIX_stability.jpg, OUTPREFIX_ssim.json; prints the summary JSON.
# Gate (see docs/QUALITY_CHECKS.md): run it on the SOURCE/approved clip first for a baseline, then on each take.
# Product-stability QA for one take (or the source clip for a baseline).
#  - contact sheet, a frame every 0.5 s
#  - stability sheet: first / middle / last frame + 100% crops of each product region at those times
#  - masked SSIM over time per region: each frame is aligned to frame 0 with a homography fitted on the
#    product regions only (SIFT + RANSAC), then SSIM is taken inside each region, ignoring skin (hands)
#    and bright low-saturation water pixels that are not water in frame 0.
# REGIONS.json: {"W":1088,"H":1920,"regions":{"panel":[x0,y0,x1,y1],...}} in 1088x1920 coordinates.
import sys, json, cv2, numpy as np
from skimage.metrics import structural_similarity as ssim
from PIL import Image, ImageDraw, ImageFont

vid, rj, outp = sys.argv[1], sys.argv[2], sys.argv[3]
R = json.load(open(rj)); W, H = R["W"], R["H"]; regs = R["regions"]
cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    if f.shape[1] != W or f.shape[0] != H:
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_LANCZOS4)
    frames.append(f)
n = len(frames)
try: font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 34); fsm = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)  # macOS; falls back below
except Exception: font = fsm = ImageFont.load_default()

def pil(f): return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))

# --- contact sheet: every 0.5 s ---
idx = list(range(0, n, max(1, int(round(fps / 2)))))
tw, th = 272, 480; cols = min(8, len(idx)); rows = (len(idx) + cols - 1) // cols
cs = Image.new("RGB", (tw * cols, th * rows), "black")
for k, i in enumerate(idx):
    im = pil(frames[i]).resize((tw, th), Image.LANCZOS); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 120, 34], fill="black"); d.text((6, 4), f"{i / fps:.1f}s", fill="white", font=fsm)
    cs.paste(im, ((k % cols) * tw, (k // cols) * th))
cs.save(outp + "_contact.jpg", quality=88)

# --- product mask (union of regions) and alignment to frame 0 ---
pm = np.zeros((H, W), np.uint8)
for x0, y0, x1, y1 in regs.values(): pm[y0:y1, x0:x1] = 255
sift = cv2.SIFT_create(4000)
g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
k0, d0 = sift.detectAndCompute(g0, cv2.dilate(pm, np.ones((41, 41), np.uint8)))
bf = cv2.BFMatcher()
hsv0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2HSV)
def junk(hsv):  # skin (hands) or bright, unsaturated water
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = (h < 25) & (s > 40) & (s < 190) & (v > 70)
    water = (v > 185) & (s < 40)
    return skin, water
skin0, water0 = junk(hsv0)
# chained alignment: H_i maps frame i -> frame 0 coords, built from consecutive-frame homographies fitted on
# the product regions (carried along the chain), so strong push-ins still align.
def homog(ga, gb, mask_b):
    ka, da = sift.detectAndCompute(ga, None); kb, db = sift.detectAndCompute(gb, mask_b)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8: return None
    m = [a for a, b in bf.knnMatch(db, da, k=2) if a.distance < 0.75 * b.distance]
    if len(m) < 12: return None
    src = np.float32([ka[a.trainIdx].pt for a in m]); dst = np.float32([kb[a.queryIdx].pt for a in m])
    Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return Hm
Hs = [np.eye(3)]; grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
for i in range(1, n):
    # product mask in frame i-1 coords = warp of frame-0 mask by inverse chain
    Hinv = np.linalg.inv(Hs[-1]); mprev = cv2.warpPerspective(pm, Hinv, (W, H))
    mprev = cv2.dilate(mprev, np.ones((41, 41), np.uint8))
    h = homog(grays[i], grays[i - 1], mprev if mprev.sum() > 0 else None)   # maps frame i -> frame i-1
    Hs.append(Hs[-1] @ h if h is not None else Hs[-1])
res = {k: [] for k in regs}; step = {k: [] for k in regs}; K = max(1, int(round(fps * 0.2)))
warped = []
for i in range(n):
    wf = cv2.warpPerspective(frames[i], Hs[i], (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hs[i], (W, H)) > 0
    skin, water = junk(cv2.cvtColor(wf, cv2.COLOR_BGR2HSV))
    warped.append((cv2.cvtColor(wf, cv2.COLOR_BGR2GRAY), valid & ~skin & ~water))
for i in range(n):
    gw, ok = warped[i]
    for name, (x0, y0, x1, y1) in regs.items():
        for ref, store in ((0, res), (i - K, step)):
            if ref < 0: continue
            gr, okr = warped[ref]
            m = (ok & okr)[y0:y1, x0:x1]
            if m.mean() < 0.25: store[name].append(None); continue
            _, smap = ssim(gr[y0:y1, x0:x1], gw[y0:y1, x0:x1], full=True, data_range=255, gaussian_weights=True, sigma=1.5)
            store[name].append(float(smap[m].mean()))
summ = {}
for k, v in res.items():
    vv = [x for x in v if x is not None]
    st = [x for x in step[k] if x is not None]
    summ[k] = {"vs_first_median": round(float(np.median(vv)), 3) if vv else None, "vs_first_min": round(float(np.min(vv)), 3) if vv else None,
               "step02_median": round(float(np.median(st)), 3) if st else None, "step02_p5": round(float(np.percentile(st, 5)), 3) if st else None,
               "step02_min": round(float(np.min(st)), 3) if st else None, "covered": f"{len(vv)}/{n}"}
allv = [x for v in step.values() for x in v if x is not None]
summ["ALL"] = {"step02_median": round(float(np.median(allv)), 3), "step02_p5": round(float(np.percentile(allv, 5)), 3)}
json.dump({"video": vid, "frames": n, "fps": fps, "summary": summ, "vs_first": res, "step02": step}, open(outp + "_ssim.json", "w"))

# --- stability sheet: first / mid / last + 100% crops per region ---
ts = [0, n // 2, n - 1]
big = [pil(frames[i]).resize((W // 2, H // 2), Image.LANCZOS) for i in ts]
cw = 360  # crop tile width
crops = []
for name, (x0, y0, x1, y1) in regs.items():
    row = []
    for i in ts:
        # crop the same product region at 100% using the inverse of the alignment: simply crop frame 0 coords from the aligned frame
        row.append(None)
    crops.append(name)
# aligned crops (so morph shows as change, camera move does not)
def aligned(i): return cv2.warpPerspective(frames[i], Hs[i], (W, H))
al = [aligned(i) for i in ts]
rows_h = []
for name, (x0, y0, x1, y1) in regs.items():
    w, h = x1 - x0, y1 - y0; s = min(1.0, 520 / max(w, h))
    rows_h.append((name, (x0, y0, x1, y1), int(w * s), int(h * s)))
sheet_w = 3 * (W // 2) + 40; crop_h = sum(r[3] + 50 for r in rows_h)
sheet = Image.new("RGB", (max(sheet_w, 3 * max(r[2] for r in rows_h) + 40), H // 2 + 60 + crop_h), (24, 24, 24))
d = ImageDraw.Draw(sheet)
for j, (i, im) in enumerate(zip(ts, big)):
    sheet.paste(im, (j * (W // 2 + 20), 50)); d.text((j * (W // 2 + 20) + 8, 8), f"{['first', 'middle', 'last'][j]}  {i / fps:.2f}s", fill="white", font=font)
y = H // 2 + 60
for name, (x0, y0, x1, y1), cw_, ch_ in rows_h:
    sv = summ[name]
    d.text((8, y), f"{name} (aligned to frame 0, 100% crop{'' if cw_ >= x1 - x0 else ', scaled'})  SSIM 0.2s-step median {sv['step02_median']} p5 {sv['step02_p5']} | vs first median {sv['vs_first_median']}", fill=(120, 230, 255), font=fsm)
    for j, f in enumerate(al):
        c = pil(f[y0:y1, x0:x1]).resize((cw_, ch_), Image.LANCZOS)
        sheet.paste(c, (j * (W // 2 + 20), y + 34))
    y += ch_ + 50
sheet.save(outp + "_stability.jpg", quality=90)
print(json.dumps({"video": vid.split("/")[-1], "frames": n, **summ}))
