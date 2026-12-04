"""before_after.py BEFORE.mp4 AFTER.mp4 OUT_PREFIX [--labels "Original 480p,Enhanced HD"] [--beats 0:82,82:113,...]
Client-facing comparison of the same cut before and after (upscale, remake, regrade). Writes:
  OUT_PREFIX_sbs.mp4   side by side, BEFORE left / AFTER right, labelled pills, thin divider (2W x H)
  OUT_PREFIX_wipe.mp4  one frame size; at the start of every beat a soft line sweeps right-to-left over 1 s revealing AFTER
BEFORE is scaled (Lanczos) to AFTER's size so the comparison is fair about framing, not about pixel count.
--beats start:length in frames (one per shot) sets when each wipe runs; without it one wipe runs every 3 s.
Audio is AFTER's mix. Both clips must be the same cut and frame rate (check the frame counts first)."""
import sys, os, json, argparse, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); ap.add_argument('before'); ap.add_argument('after'); ap.add_argument('out')
ap.add_argument('--labels', default='Original,Enhanced'); ap.add_argument('--beats')
A = ap.parse_args()
pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,r_frame_rate',
                                '-of', 'json', A.after], capture_output=True, text=True).stdout)['streams'][0]
W, H = pr['width'], pr['height']; num, den = pr['r_frame_rate'].split('/'); FPS = float(num) / float(den)
FONT = next((f for f in ('/System/Library/Fonts/SFNS.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf',
                         '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if os.path.exists(f)), None)
def pill(text, size=max(24, W // 27)):
    f = ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()
    tw = f.getbbox(text)[2]; pw, ph = tw + 56, int(size * 1.75)
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=ph // 2, fill=(0, 0, 0, 120), outline=(255, 255, 255, 70), width=2)
    d.text((pw // 2, ph // 2), text, font=f, fill=(255, 255, 255, 240), anchor="mm")
    a = np.array(im).astype(np.float32); return a[..., :3][..., ::-1].copy(), a[..., 3:] / 255.0
lb, la = A.labels.split(','); P_O, P_E = pill(lb), pill(la)
def put(frame, p, x, y):
    rgb, al = p; h, w = al.shape[:2]; x = int(max(0, min(frame.shape[1] - w, x))); y = int(y)
    roi = frame[y:y + h, x:x + w].astype(np.float32); frame[y:y + h, x:x + w] = (roi * (1 - al) + rgb * al).astype(np.uint8)
def reader(p):
    return subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", p, "-vf", f"scale={W}:{H}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE)
def writer(p, w, h):
    return subprocess.Popen(["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{FPS}",
                             "-i", "-", "-i", A.after, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "16",
                             "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", "-shortest", p], stdin=subprocess.PIPE)
beats = [tuple(int(v) for v in b.split(':')) for b in A.beats.split(',')] if A.beats else None
EDGE = int(W * 0.14)
def wipe_x(i):
    if beats:
        cur = next(((s, n) for s, n in beats if s <= i < s + n), None)
        if cur is None: return EDGE
        t = (i - cur[0] - int(0.3 * FPS)) / FPS
    else:
        t = ((i / FPS) % 3.0) - 0.3
    if t <= 0: return W
    if t >= 1: return EDGE
    e = t * t * (3 - 2 * t); return int(W + (EDGE - W) * e)
ro, rv = reader(A.before), reader(A.after)
ws, ww = writer(A.out + "_sbs.mp4", 2 * W, H), writer(A.out + "_wipe.mp4", W, H)
FS = W * H * 3; xs = np.arange(W)[None, :, None].astype(np.float32); i = 0; top = int(H * 0.025)
while True:
    a, b = ro.stdout.read(FS), rv.stdout.read(FS)
    if len(a) < FS or len(b) < FS: break
    o = np.frombuffer(a, np.uint8).reshape(H, W, 3).copy(); v = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
    sbs = np.hstack([o, v]); sbs[:, W - 2:W + 2] = (sbs[:, W - 2:W + 2].astype(np.float32) * 0.3 + 255 * 0.7).astype(np.uint8)
    put(sbs, P_O, W // 2 - P_O[1].shape[1] // 2, top); put(sbs, P_E, W + W // 2 - P_E[1].shape[1] // 2, top); ws.stdin.write(sbs.tobytes())
    x = wipe_x(i); m = np.clip((xs - x) / 10.0 + 0.5, 0, 1)
    f = o.astype(np.float32) * (1 - m) + v.astype(np.float32) * m
    if 0 < x < W:
        line = np.exp(-((xs - x) ** 2) / 8.0) * 0.85; f = f * (1 - line) + 255 * line
    f = f.astype(np.uint8)
    if x > P_O[1].shape[1] + 40: put(f, P_O, 20, top)
    if x < W - P_E[1].shape[1] - 40: put(f, P_E, W - P_E[1].shape[1] - 20, top)
    ww.stdin.write(f.tobytes()); i += 1
for p in (ws, ww): p.stdin.close(); p.wait()
print(json.dumps({'frames': i, 'size': [W, H], 'fps': FPS, 'out': [A.out + '_sbs.mp4', A.out + '_wipe.mp4']}))
