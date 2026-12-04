# lockstill.py SOURCE_FRAME.png QWEN.png OUT.png [OUT_dbg.jpg]
# Make an HD first frame whose layout, colours and product pixels come from the SOURCE, with fine detail from Qwen
# only where Qwen agrees with the source:
#   1. register Qwen onto the lanczos-upscaled source (SIFT + RANSAC homography)
#   2. base = source upscaled (lanczos) ; detail = Qwen - blur(Qwen)
#   3. agreement mask: where blur(Qwen_registered) ~= blur(source_up) in colour (no invented LED, no changed icons)
#   4. out = base + detail*mask, colour of the base kept
import sys, cv2, numpy as np
s = cv2.imread(sys.argv[1]); q = cv2.imread(sys.argv[2]); out = sys.argv[3]
H, W = q.shape[:2]
up = cv2.resize(s, (W, H), interpolation=cv2.INTER_LANCZOS4)
sift = cv2.SIFT_create(8000)
ga, gb = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY), cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)
ka, da = sift.detectAndCompute(cv2.GaussianBlur(ga, (0, 0), 2), None)
kb, db = sift.detectAndCompute(cv2.GaussianBlur(gb, (0, 0), 2), None)
m = [a for a, b in cv2.BFMatcher().knnMatch(db, da, k=2) if a.distance < 0.7 * b.distance]
src = np.float32([kb[a.queryIdx].pt for a in m]); dst = np.float32([ka[a.trainIdx].pt for a in m])
Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
print(f"matches {len(m)} inliers {int(inl.sum())}")
qr = cv2.warpPerspective(q, Hm, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
valid = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (W, H)) > 0
f = lambda x, sg: cv2.GaussianBlur(x.astype(np.float32), (0, 0), sg)
lo_s, lo_q = f(up, 6), f(qr, 6)
d = np.abs(lo_s - lo_q).max(axis=2)
agree = np.clip(1.0 - (d - 10) / 20, 0, 1) * valid
agree = cv2.erode(agree, np.ones((9, 9), np.uint8)); agree = f(agree, 5)
detail = qr.astype(np.float32) - f(qr, 2.5)
base = up.astype(np.float32) - (up.astype(np.float32) - f(up, 2.5)) * 0.35   # soften lanczos ringing a little
res = np.clip(base + detail * agree[..., None], 0, 255).astype(np.uint8)
cv2.imwrite(out, res)
print(f"agree mean {agree.mean():.2f}  (share of frame that took Qwen detail)")
if len(sys.argv) > 4:
    a8 = cv2.cvtColor((agree * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    row = np.hstack([up, res, a8]); cv2.imwrite(sys.argv[4], cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
