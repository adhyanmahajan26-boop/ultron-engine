# pastecheck.py SOURCE_FRAME.png HD_STILL.png OUT.jpg -> source(lanczos) | HD still | |diff| heat (after downscale) + numbers
import sys, cv2, numpy as np
from skimage.metrics import structural_similarity as ssim
s = cv2.imread(sys.argv[1]); q = cv2.imread(sys.argv[2]); out = sys.argv[3]
h, w = s.shape[:2]
qd = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA)
gs, gq = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), cv2.cvtColor(qd, cv2.COLOR_BGR2GRAY)
sc, smap = ssim(gs, gq, full=True, data_range=255)
diff = cv2.absdiff(cv2.GaussianBlur(s, (5, 5), 0), cv2.GaussianBlur(qd, (5, 5), 0)).max(axis=2)
heat = cv2.applyColorMap(np.clip(diff * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
# global shift check (phase correlation)
(dx, dy), _ = cv2.phaseCorrelate(np.float32(gs), np.float32(gq))
mean_col = (qd.reshape(-1, 3).mean(0) - s.reshape(-1, 3).mean(0)).round(1)
H, W = q.shape[:2]
up = cv2.resize(s, (W, H), interpolation=cv2.INTER_LANCZOS4)
heatu = cv2.resize(heat, (W, H), interpolation=cv2.INTER_NEAREST)
row = np.hstack([up, q, heatu])
txt = f"SSIM(downscaled)={sc:.3f}  shift=({dx:.1f},{dy:.1f})px@{w}  mean BGR delta={mean_col.tolist()}  big-diff px={(diff > 40).mean() * 100:.2f}%"
cv2.putText(row, "source lanczos", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 4)
cv2.putText(row, "HD still", (W + 20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 4)
cv2.putText(row, "|diff| x4", (2 * W + 20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
cv2.putText(row, txt, (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
cv2.imwrite(out, cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(txt)
