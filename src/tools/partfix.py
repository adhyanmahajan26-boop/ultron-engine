"""partfix.py SRC.png OUT.png SPRITE.png SPRITE_BOX CX TOP W BOTTOM [--frac 0.45] [--dark 100] [--desat 0.35]
Replace one wrongly drawn product part in a still with the correct part cut from another APPROVED still.
(First use: a shower panel's spray gun drawn as a round tube with a chrome band; replaced by the listing's square bar.)
  SPRITE.png + SPRITE_BOX x0,y0,x1,y1: where the correct part sits in the approved still (cut out as the largest dark blob
                                       below --dark luminance; set --desat 0 to keep its colour)
  CX TOP W BOTTOM: centre x, top, width and bottom of the part in SRC. The new part fades out over its lowest 18 %.
  --frac: how far down from TOP old pixels that stick out beside the new part are cleared (Telea inpaint).
Writes OUT.png and OUT_patch.png (mask of every changed pixel) to feed lockplate.py --force_plate or patchvideo.py.
Inpainting beat copying wall texture in from beside the part (that left visible rectangles)."""
import sys, argparse, numpy as np, cv2
ap = argparse.ArgumentParser()
for k in ('src', 'out', 'sprite', 'sprite_box'): ap.add_argument(k)
for k in ('cx', 'top', 'w', 'bottom'): ap.add_argument(k, type=int)
ap.add_argument('--frac', type=float, default=0.45); ap.add_argument('--dark', type=int, default=100); ap.add_argument('--desat', type=float, default=0.35)
A = ap.parse_args(); cx, top, w, bot = A.cx, A.top, A.w, A.bottom
sx0, sy0, sx1, sy1 = [int(v) for v in A.sprite_box.split(',')]
S = cv2.imread(A.sprite)[sy0:sy1, sx0:sx1].copy()
m = (cv2.cvtColor(S, cv2.COLOR_BGR2GRAY) < A.dark).astype(np.uint8) * 255; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); m = ((lab == k) * 255).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); m = cv2.erode(m, np.ones((5, 5), np.uint8))
if A.desat > 0:
    hsv = cv2.cvtColor(S, cv2.COLOR_BGR2HSV); hsv[..., 1] = (hsv[..., 1] * A.desat).astype(np.uint8); S = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
ys, xs = np.where(m > 0); S = S[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
h = int(round(S.shape[0] * w / S.shape[1])); S = cv2.resize(S, (w, h), interpolation=cv2.INTER_AREA); m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
H = bot - top
if h < H:  # extend the plain lower part of the sprite
    rows = int(h * 0.12); seg_s = S[h - rows:h - rows // 2]; seg_m = m[h - rows:h - rows // 2]
    while S.shape[0] < H: S = np.vstack([S, seg_s]); m = np.vstack([m, seg_m])
S, m = S[:H], m[:H]
img = cv2.imread(A.src); Hh, Ww = img.shape[:2]; x0 = cx - w // 2
old = img[top + int(H * 0.45):top + int(H * 0.75), cx - w // 6:cx + w // 6].astype(np.float32)
new = S[int(H * 0.45):int(H * 0.75), w // 3:2 * w // 3].astype(np.float32)
S = np.clip(S.astype(np.float32) * (old.mean((0, 1)) + 1) / (new.mean((0, 1)) + 1), 0, 255).astype(np.uint8)   # match this still's lighting
rect = np.zeros((Hh, Ww), np.uint8); pad = max(3, w // 12)
rect[max(top - pad, 0):top + int(H * A.frac), x0 - pad:x0 + w + pad] = 255
outer = cv2.dilate(rect, np.ones((15, 15), np.uint8)) - rect; wall = np.median(img[outer > 0], axis=0)
diff = np.abs(img.astype(np.float32) - wall).max(2) > 26
inp = cv2.dilate(cv2.bitwise_and(rect, (diff * 255).astype(np.uint8)), np.ones((3, 3), np.uint8))
place = np.zeros((Hh, Ww), np.uint8); place[top:top + H, x0:x0 + w] = m; inp[place > 128] = 0
img2 = cv2.inpaint(img, inp, 4, cv2.INPAINT_TELEA)
a = cv2.GaussianBlur(place.astype(np.float32) / 255, (0, 0), 0.8)
fade = np.ones((Hh, Ww), np.float32); fz = int(H * 0.18); fade[bot - fz:bot] = np.linspace(1, 0, fz)[:, None]; fade[bot:] = 0; a *= fade
canvas = img2.astype(np.float32).copy(); canvas[top:top + H, x0:x0 + w] = S
cv2.imwrite(A.out, (canvas * a[..., None] + img2.astype(np.float32) * (1 - a[..., None])).clip(0, 255).astype(np.uint8))
patch = np.maximum(a, cv2.GaussianBlur((inp > 0).astype(np.float32), (0, 0), 1.0))
cv2.imwrite(A.out.rsplit('.', 1)[0] + '_patch.png', (cv2.dilate(patch, np.ones((3, 3), np.uint8)) * 255).clip(0, 255).astype(np.uint8))
print({'out': A.out.split('/')[-1], 'part_wh': (w, H), 'inpainted_px': int((inp > 0).sum())})
