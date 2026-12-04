"""lockplate.py SRC.mp4 PLATE.png OUT.mp4 --static x0,y0,x1,y1[;...] [--to_plate] [--force_plate MASK.png] [--zoom z --cx a --cy b] [--thr 22] [--dil 25] [--size 768x1344]
"Locked plate + animated patch": stabilise an LTX take to its first frame, then rebuild every frame as
   PLATE (the correct, approved still) everywhere it is static, and the take's own pixels only where something really moves.
 1. per frame t: SIFT matches against frame 0 inside the --static rectangles (background/product only), RANSAC similarity -> A_t
 2. warp frame t into frame-0 geometry (combined with an optional crop/zoom window, one resample, output --size, default 768x1344;
    --static rectangles are in that output size)
 3. motion mask = pixels that differ from the plate (after per-frame colour match) in a temporally-smoothed way, cleaned + feathered
 4. out = plate where static, warped take where moving; --force_plate pixels (e.g. a corrected spray gun) always come from the plate
Audio is copied. Prints mean |A_t| drift so you can see how much the camera wandered."""
import sys, os, json, subprocess, numpy as np, cv2
a = sys.argv; src, plate_p, out = a[1], a[2], a[3]
def opt(k, d=None): return a[a.index(k) + 1] if k in a else d
rects = [[int(v) for v in r.split(',')] for r in opt('--static').split(';')]
force = opt('--force_plate'); z = float(opt('--zoom', 1)); cx = float(opt('--cx', 0.5)); cy = float(opt('--cy', 0.5)); thr = float(opt('--thr', 22))
dil = int(opt('--dil', 25))
cap = cv2.VideoCapture(src); fps = cap.get(5); W, H = [int(v) for v in opt('--size', '768x1344').split('x')]
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) if f.shape[:2] != (H, W) else f)
plate = cv2.resize(cv2.imread(plate_p), (W, H), interpolation=cv2.INTER_LANCZOS4)
sm = np.zeros((H, W), np.uint8)
for x0, y0, x1, y1 in rects: sm[y0:y1, x0:x1] = 255
sift = cv2.SIFT_create(3000); s = 0.5
g0 = cv2.resize(cv2.cvtColor(plate if '--to_plate' in a else frames[0], cv2.COLOR_BGR2GRAY), None, fx=s, fy=s); k0, d0 = sift.detectAndCompute(g0, cv2.resize(sm, None, fx=s, fy=s))
bf = cv2.BFMatcher(); A = []
for f in frames:
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s); k, d = sift.detectAndCompute(g, None)
    mt = bf.knnMatch(d, d0, k=2); good = [m for m, n in mt if m.distance < 0.75 * n.distance]
    M_, inl = cv2.estimateAffinePartial2D(np.float32([k[m.queryIdx].pt for m in good]) / s, np.float32([k0[m.trainIdx].pt for m in good]) / s, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    A.append(M_ if M_ is not None else (A[-1] if A else np.float32([[1, 0, 0], [0, 1, 0]])))
A = np.array(A)
# temporal smoothing of the transforms (removes jitter from per-frame estimates)
Asm = np.array([A[max(0, i - 2):i + 3].mean(0) for i in range(len(A))])
# crop/zoom window in frame-0 coords -> output
cw, ch = W / z, H / z; x0 = min(max(cx * W - cw / 2, 0), W - cw); y0 = min(max(cy * H - ch / 2, 0), H - ch)
C = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z], [0, 0, 1]])
def comb(M_): return (C @ np.vstack([M_, [0, 0, 1]]))[:2]
pl = cv2.warpAffine(plate, C[:2], (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
fm = None
if force: fm = cv2.warpAffine(cv2.resize(cv2.imread(force, 0), (W, H)).astype(np.float32) / 255, C[:2], (W, H))
warped, valid = [], []
for f, M_ in zip(frames, Asm):
    T = comb(M_); warped.append(cv2.warpAffine(f, T, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
    valid.append(cv2.warpAffine(np.ones((H, W), np.float32), T, (W, H)))
# per-frame colour match of the take to the plate on static pixels, then motion mask
stat = cv2.warpAffine(sm, C[:2], (W, H)) > 0
D = []
for i, w in enumerate(warped):
    wf = w.astype(np.float32); ok = stat & (valid[i] > 0.99)
    if ok.sum() > 1000:
        mu_w, mu_p = wf[ok].mean(0), pl.astype(np.float32)[ok].mean(0); wf = wf + (mu_p - mu_w)
    warped[i] = wf.clip(0, 255).astype(np.uint8)
    D.append(cv2.GaussianBlur(np.abs(wf - pl.astype(np.float32)).max(2), (0, 0), 3))
D = np.array(D); Dt = np.array([D[max(0, i - 3):i + 4].max(0) for i in range(len(D))])   # hold a little in time
masks = []
for i in range(len(D)):
    m = (Dt[i] > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = np.zeros_like(m)
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] > 600: keep[lab == j] = 1
    keep = cv2.dilate(keep, np.ones((dil, dil), np.uint8))
    mf = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 9)
    # outside the warped frame there is nothing to take; also never let the take override forced-plate pixels
    mf = mf * cv2.GaussianBlur((valid[i] > 0.99).astype(np.float32), (0, 0), 6)
    if fm is not None: mf = mf * (1 - fm)
    masks.append(mf)
tmp = out + '.v.mp4'
pr = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-crf', '12', '-preset', 'slow', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
cov = []
for w, m in zip(warped, masks):
    o = (w.astype(np.float32) * m[..., None] + pl.astype(np.float32) * (1 - m[..., None])).clip(0, 255).astype(np.uint8)
    pr.stdin.write(o.tobytes()); cov.append(float(m.mean()))
pr.stdin.close(); pr.wait()
subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', tmp, '-i', src, '-map', '0:v', '-map', '1:a?', '-c', 'copy', out]); os.remove(tmp)
sc = np.sqrt(A[:, 0, 0] ** 2 + A[:, 1, 0] ** 2)
print(json.dumps({'out': os.path.basename(out), 'frames': len(frames), 'cam_scale_range': [round(float(sc.min()), 3), round(float(sc.max()), 3)],
                  'cam_shift_max_px': round(float(np.abs(A[:, :, 2]).max()), 1), 'moving_area_mean': round(float(np.mean(cov)), 3)}))
