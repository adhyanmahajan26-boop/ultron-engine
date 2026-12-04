"""tracked_crop_sheet.py VIDEO OUT_PREFIX x,y,w,h [--ref-width 1280] [--every 1.0]
Two review sheets for a product take:
  OUT_PREFIX_contact.jpg  a frame every --every seconds
  OUT_PREFIX_detail2x.jpg the box (lever, logo, dial...) tracked through the take by template matching and shown at 2x,
                          so a part that morphs, a logo that smears or a lever that changes shape is easy to see.
The box is given in a --ref-width wide copy of the frame (default 1280) and scaled to the real size."""
import sys, cv2, numpy as np
a = sys.argv; vid, outp = a[1], a[2]
box = [int(v) for v in a[3].split(',')]
refw = float(a[a.index('--ref-width') + 1]) if '--ref-width' in a else 1280.0
every = float(a[a.index('--every') + 1]) if '--every' in a else 1.0
cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
H, W = frames[0].shape[:2]; s = W / refw
bx, by, bw, bh = [int(round(v * s)) for v in box]
idx = sorted(set(min(len(frames) - 1, int(round(t * fps))) for t in np.arange(0, len(frames) / fps + 1e-6, every)))
def label(img, txt):
    cv2.rectangle(img, (0, 0), (len(txt) * 11 + 12, 26), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); return img
def grid(tiles, cols=4):
    tiles = tiles + [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
tw = 480; th = int(H * tw / W)
cv2.imwrite(f"{outp}_contact.jpg", grid([label(cv2.resize(frames[i], (tw, th), interpolation=cv2.INTER_AREA), f"t={i / fps:.1f}s") for i in idx]),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
cx, cy = bx + bw // 2, by + bh // 2; tmpl = cv2.cvtColor(frames[0][by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY); crops = {}
for i, f in enumerate(frames):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if i > 0:
        R = int(40 * s); x0 = max(0, cx - bw // 2 - R); y0 = max(0, cy - bh // 2 - R); x1 = min(W, cx + bw // 2 + R); y1 = min(H, cy + bh // 2 + R)
        _, _, _, ml = cv2.minMaxLoc(cv2.matchTemplate(g[y0:y1, x0:x1], tmpl, cv2.TM_CCOEFF_NORMED))
        cx, cy = x0 + ml[0] + bw // 2, y0 + ml[1] + bh // 2
        nt = g[max(0, cy - bh // 2):cy - bh // 2 + bh, max(0, cx - bw // 2):cx - bw // 2 + bw]
        if nt.shape == tmpl.shape: tmpl = nt
    if i in idx:
        x0 = int(np.clip(cx - bw // 2, 0, W - bw)); y0 = int(np.clip(cy - bh // 2, 0, H - bh))
        crops[i] = label(cv2.resize(f[y0:y0 + bh, x0:x0 + bw], (int(bw / s * 2), int(bh / s * 2)), interpolation=cv2.INTER_CUBIC), f"t={i / fps:.1f}s")
cv2.imwrite(f"{outp}_detail2x.jpg", grid([crops[i] for i in idx]), [cv2.IMWRITE_JPEG_QUALITY, 92])
print(vid, len(frames), 'frames', W, 'x', H, round(fps, 3), 'fps')
