"""facecrop.py SRC.mp4 OUT.mp4 --zoom z --fx a --fy b
Crop-stabilise a talking take on the speaker's face. LTX often walks a presenter toward the camera (face grows 1.3-1.8x
inside one line); this keeps one size and one place on screen without compositing (so no seams).
  z      framing at the first frame; must be >= the face growth or the window clamps (reported as clamped_frames).
         Good values: 1.3 medium, 1.65 medium-close, 1.9 punch-in.
  fx, fy where the face centre sits in the output (0..1), default 0.5 / 0.35.
Run patchvideo.py first if a product part in frame needs fixing; run face lock before this."""
import sys, os, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from faceapp import biggest_face

a = sys.argv; src, out = a[1], a[2]
def opt(k, d): return float(a[a.index(k) + 1]) if k in a else d
z, fx, fy = opt('--zoom', 1.5), opt('--fx', 0.5), opt('--fy', 0.35)
cap = cv2.VideoCapture(src); fps = cap.get(5); fr = []
while True:
    ok, f = cap.read()
    if not ok: break
    fr.append(f)
H, W = fr[0].shape[:2]; F = []
for f in fr:
    q = biggest_face(f)
    if q is None and not F: raise SystemExit("no face in the first frame")
    F.append(F[-1] if q is None else [(q.bbox[0] + q.bbox[2]) / 2, (q.bbox[1] + q.bbox[3]) / 2, q.bbox[2] - q.bbox[0]])
F = np.array(F); F = np.array([F[max(0, i - 4):i + 5].mean(0) for i in range(len(F))])
tmp = out + '.v.mp4'; clamp = 0
pr = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                       '-c:v', 'libx264', '-crf', '12', '-preset', 'slow', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
for f, (cx, cy, w) in zip(fr, F):
    g = w / F[0][2]; cw = W / z * g
    if cw > W: cw = W; clamp += 1
    ch = cw * H / W; x0 = min(max(cx - fx * cw, 0), W - cw); y0 = min(max(cy - fy * ch, 0), H - ch)
    M_ = np.float32([[W / cw, 0, -x0 * W / cw], [0, W / cw, -y0 * W / cw]])
    pr.stdin.write(cv2.warpAffine(f, M_, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).tobytes())
pr.stdin.close(); pr.wait()
subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', tmp, '-i', src, '-map', '0:v', '-map', '1:a?', '-c', 'copy', out]); os.remove(tmp)
print(json.dumps({'out': os.path.basename(out), 'face_growth': round(float(F[:, 2].max() / F[0][2]), 3), 'clamped_frames': clamp}))
