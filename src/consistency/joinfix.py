"""Carry the picture across a chained join in the edit, so that two takes play as one shot.

Chaining (B starts on A's frame) gives the same picture on both sides of a join. Three things still give the join away,
all measured on the kitchen scene:
  dip      the first frames a take plays back from its start frame are 3-10% darker than where it settles, and the take
           then settles at the brightness of the start frame it was given, not of the frames it follows
  tone     region by region the new take sits a little lighter or darker than the old one (a one-frame "pulse")
  onset    the new take moves at full speed from its first frame while the old one ended still (a jerk)
What this does, on the frames themselves, in YUV, with no colour conversion:
  level    a gain per frame for the first frames, easing into one gain for the whole take, so brightness runs straight on
  tone     the blurred difference between A's last frame and B's first, added back and faded out over half a second
  ease in  when B starts much faster than A ended, B's first frames are played slowed (flow-interpolated) and brought
           up to speed over about half a second; the take gets a few frames longer
Fast beats (a lunge, a flinch) get only the level gain: their snap is the point.
"""
import subprocess
import numpy as np, cv2
from . import cfg


def decode(src, f0, nf, w=None, h=None):
    """Frames f0 .. f0+nf-1 of a take as uint8 [n, 3, H, W] (Y, U, V at full resolution, exactly as stored)."""
    w, h = w or cfg.W, h or cfg.H
    raw = subprocess.run([cfg.FF, "-v", "error", "-i", str(src), "-vf", f"trim=start_frame={f0}:end_frame={f0 + nf},setpts=PTS-STARTPTS,scale={w}:{h}:flags=lanczos,format=yuv444p",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"], capture_output=True).stdout
    per = 3 * w * h
    return np.frombuffer(raw[:len(raw) // per * per], np.uint8).reshape(-1, 3, h, w).copy()


def luma(f):
    return float(f[0].mean()) - 16.0


def _small(f):
    return cv2.resize(f[0], (256, 144), interpolation=cv2.INTER_AREA).astype(np.float32)


def steps(fr):
    """Mean change between consecutive frames (the same measure the join checks use)."""
    s = [_small(f) for f in fr]
    return [float(np.abs(a - b).mean()) for a, b in zip(s, s[1:])]


def gain(f, g):
    out = f.astype(np.float32)
    out[0] = 16.0 + g * (out[0] - 16.0); out[1:] = 128.0 + g * (out[1:] - 128.0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _lap(y):
    return float(cv2.Laplacian(y, cv2.CV_64F).var())


def _detail_to(y, target):
    """Sharpen a luma plane until its fine detail reaches `target` (blending two frames averages their grain away)."""
    cur = _lap(y)
    if cur >= 0.97 * target: return y
    f = y.astype(np.float32); hi = f - cv2.GaussianBlur(f, (0, 0), 1.0); lo, up = 0.0, 4.0
    for _ in range(14):
        a = (lo + up) / 2
        if _lap(np.clip(f + a * hi, 0, 255).astype(np.uint8)) < target: lo = a
        else: up = a
    return np.clip(f + ((lo + up) / 2) * hi + 0.5, 0, 255).astype(np.uint8)


def interp(f0, f1, t):
    """The frame a fraction t of the way from f0 to f1 (flow-warped blend; the two frames must be neighbours). Its fine
    detail is brought back to the level of the two real frames."""
    if t <= 0.001: return f0
    if t >= 0.999: return f1
    fw = cv2.calcOpticalFlowFarneback(f0[0], f1[0], None, 0.5, 4, 25, 4, 7, 1.5, 0); bw = cv2.calcOpticalFlowFarneback(f1[0], f0[0], None, 0.5, 4, 25, 4, 7, 1.5, 0)
    h, w = f0[0].shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); out = np.empty_like(f0)
    for c in range(3):
        a = cv2.remap(f0[c], xx - t * fw[..., 0], yy - t * fw[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(f1[c], xx - (1 - t) * bw[..., 0], yy - (1 - t) * bw[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[c] = cv2.addWeighted(a, 1 - t, b, t, 0)
    out[0] = _detail_to(out[0], (1 - t) * _lap(f0[0]) + t * _lap(f1[0]))
    return out


def tail_state(fr):
    """What the next chained take has to match: A's brightness and speed at its end, and its last frame."""
    st = steps(fr[-7:]) if len(fr) >= 7 else [0.5]
    return {"level": float(np.mean([luma(f) for f in fr[-4:]])), "v": float(np.median(st)), "last": fr[-1]}


def carry_across(fr, carry, fast=False, ease=True):
    """fr: B's frames from its second frame on (the edit never shows B's frame 0). carry: tail_state of A as shown.
    -> (frames, info)."""
    info = {}; n = len(fr); a = max(carry["level"], 0.5)
    L = [max(luma(f), 0.5) for f in fr[:8]]
    # ---- level
    if fast or n < 12:
        c = float(np.clip(a / L[0], 0.7, 1.4)); g = [c] * n
    else:
        c = float(np.clip(a / float(np.median(L[3:7])), 0.7, 1.4)); g = []
        for k in range(n):
            w = min(1.0, k / 7.0); g.append(float(np.clip((1 - w) * a / L[k] + w * c, 0.6, 1.6)) if k < 7 else c)
    fr = np.stack([gain(f, g[k]) if abs(g[k] - 1) > 0.002 else f for k, f in enumerate(fr)])
    info["level"] = {"take": round(c, 3), "first_frames": [round(x, 3) for x in g[:7]]}
    if fast or n < 12:
        return fr, info
    # ---- tone: blurred difference at the join, faded out
    K = 12; D = [cv2.GaussianBlur(carry["last"][c_].astype(np.float32) - fr[0][c_].astype(np.float32), (0, 0), 12) for c_ in range(3)]
    info["tone"] = round(float(np.abs(D[0]).mean()), 2)
    for k in range(min(K, n)):
        t = k / K; w = 1 - t * t * (3 - 2 * t)
        fr[k] = np.clip(fr[k].astype(np.float32) + w * np.stack(D) + 0.5, 0, 255).astype(np.uint8)
    # ---- ease in: B starts much faster than A ended
    vb = float(np.median(steps(fr[:8]))); va = max(carry["v"], 0.35)
    if ease and vb > 2.0 * va and n > 40:
        R = 14; s0 = float(np.clip(va / vb, 0.15, 1.0)); x = (np.arange(R) + 1) / R; s = s0 + (1 - s0) * x * x * (3 - 2 * x)
        T = max(2, int(round(s.sum()))); s = s * T / s.sum(); pos = -1.0 + np.cumsum(s)      # position 0 = fr[0]; -1 = A's last frame
        seq = [carry["last"]] + list(fr[:T + 1]); head = []
        for p in pos:
            q = p + 1.0; i = int(np.floor(q + 1e-6)); i = min(i, len(seq) - 2); head.append(interp(seq[i], seq[i + 1], float(q - i)))
        fr = np.concatenate([np.stack(head), fr[T:]]); info["ease_in"] = {"from_speed": round(s0, 2), "over_frames": R, "added_frames": R - T, "b_speed": round(vb, 2), "a_speed": round(carry["v"], 2)}
    return fr, info


def encode(fr, out, vf, enc, w=None, h=None):
    w, h = w or cfg.W, h or cfg.H
    p = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}", "-r", str(cfg.FPS), "-i", "-", "-vf", vf, *enc], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(fr).tobytes()); p.stdin.close()
    if p.wait() != 0:
        raise SystemExit(f"EDIT STOPPED: encoding {out} failed")
