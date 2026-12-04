"""patchvideo.py SRC.mp4 PLATE.png PATCH.png OUT.mp4 --static rects -> keep the take as it is, but paste the plate's pixels inside PATCH
(e.g. the corrected spray gun) into every frame, warped to follow the camera (SIFT on --static rectangles, plate -> frame)."""
import sys, os, json, subprocess, numpy as np, cv2
a = sys.argv; src, plate_p, patch_p, out = a[1:5]
rects = [[int(v) for v in r.split(',')] for r in a[a.index('--static') + 1].split(';')]
cap = cv2.VideoCapture(src); fps = cap.get(5); fr = []
while True:
    ok, f = cap.read()
    if not ok: break
    fr.append(f)
H, W = fr[0].shape[:2]; plate = cv2.resize(cv2.imread(plate_p), (W, H)); pm = cv2.resize(cv2.imread(patch_p, 0), (W, H)).astype(np.float32) / 255
sm = np.zeros((H, W), np.uint8)
for x0, y0, x1, y1 in rects: sm[y0:y1, x0:x1] = 255
sift = cv2.SIFT_create(3000); kp, dp = sift.detectAndCompute(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), sm); bf = cv2.BFMatcher(); A = []
for f in fr:
    k, d = sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in bf.knnMatch(dp, d, k=2) if m.distance < 0.75 * n.distance]
    M_, _ = cv2.estimateAffinePartial2D(np.float32([kp[m.queryIdx].pt for m in good]), np.float32([k[m.trainIdx].pt for m in good]), method=cv2.RANSAC, ransacReprojThreshold=2.0)
    A.append(M_ if M_ is not None else A[-1])
A = np.array(A); A = np.array([A[max(0, i - 2):i + 3].mean(0) for i in range(len(A))])
tmp = out + '.v.mp4'
pr = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-crf', '12', '-preset', 'slow', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
for f, M_ in zip(fr, A):
    p = cv2.warpAffine(plate, M_, (W, H), flags=cv2.INTER_LANCZOS4); m = cv2.warpAffine(pm, M_, (W, H))[..., None]
    ring = (cv2.dilate((m[..., 0] > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (m[..., 0] < 0.05)
    p = p.astype(np.float32) + (f[ring].mean(0) - p[ring].mean(0)) if ring.any() else p.astype(np.float32)
    pr.stdin.write((p * m + f.astype(np.float32) * (1 - m)).clip(0, 255).astype(np.uint8).tobytes())
pr.stdin.close(); pr.wait()
subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', tmp, '-i', src, '-map', '0:v', '-map', '1:a?', '-c', 'copy', out]); os.remove(tmp)
sc = np.sqrt(A[:, 0, 0] ** 2 + A[:, 1, 0] ** 2); print(json.dumps({'out': os.path.basename(out), 'scale_range': [round(float(sc.min()), 3), round(float(sc.max()), 3)]}))
