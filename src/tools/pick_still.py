"""pick_still.py SOURCE.mp4 [OUT.json] -> rank frames of real footage as the first frame for a talking clip.
Score = frontal pose (yaw, pitch, roll) + closed lips (inner-lip gap / face height) + face sharpness (Laplacian).
Prints the top 15. ALWAYS check the winners by eye: on C0656 the three top-scored frames had clasped hands in shot;
hands, mics and props in the first frame are carried into the clip."""
import sys, os, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from faceapp import face_app

src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + '_frames.json'
fa = face_app(); cap = cv2.VideoCapture(src); k = 0; rows = []
while True:
    ok, f = cap.read()
    if not ok: break
    sc = 960 / max(f.shape[:2]); s = cv2.resize(f, None, fx=sc, fy=sc) if sc < 1 else f; sc = min(sc, 1)
    fs = fa.get(s)
    if fs:
        F = max(fs, key=lambda x: x.bbox[2] - x.bbox[0]); x0, y0, x1, y1 = F.bbox; l3 = F.landmark_3d_68
        mo = float(np.linalg.norm(l3[66, :2] - l3[62, :2]) / (y1 - y0))      # inner lips: 62 upper, 66 lower
        pitch, yaw, roll = [float(v) for v in F.pose]
        crop = cv2.cvtColor(f[int(y0 / sc):int(y1 / sc), int(x0 / sc):int(x1 / sc)], cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0
        r = dict(frame=k, lip_gap=mo, yaw=yaw, pitch=pitch, roll=roll, sharp=sharp, det=float(F.det_score))
        r['score'] = -abs(yaw) - 0.5 * abs(pitch) - 0.5 * abs(roll) - 300 * mo + min(sharp, 400) / 40
        rows.append(r)
    k += 1
json.dump(rows, open(out, 'w'), indent=1)
for r in sorted(rows, key=lambda r: -r['score'])[:15]: print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
