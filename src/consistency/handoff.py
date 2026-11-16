"""Hand-off between chained takes: keep detail and brightness the same on both sides of a join.

(Detail only. Brightness, tone and a jerky start are carried across in the edit: see joinfix.py.)

What goes wrong. Shot B starts on a frame of shot A. That frame goes through the video file and the model's image
encoder, and what the model plays back from it is softer and a little darker than what went in. Measured on the kitchen
scene: the first frames of B held about 70% of the fine detail of A's last frames and about 96% of the brightness.
One such hand-off is a visible pop at the join. Six in a row turn a 30-second take to mush.

The fix is a closed loop, not a filter on the finished picture:
  1. the start frame is pre-compensated (sharpened and lifted) before the model sees it;
  2. the rendered take is measured against A's last frames (`step`);
  3. if the step is still outside tolerance the compensation is corrected by the measured error (`retune`) and the
     same seed is rendered again.
Frame 0 of B, the compensated picture itself, is never shown: the edit goes from A's frame n-2 to B's frame 1.
"""
import numpy as np, cv2

DEFAULT = {"sharp": 1.35, "luma": 1.0}      # starting point; every chained still carries its own tuned detail value
# Brightness is NOT pre-compensated. A take settles at the brightness of the start frame it was given; only its first
# 3-6 frames dip. Lifting the start frame (tried first: x1.04 to x1.17) cured the dip on average and left the rest of
# the take that much too bright. The dip is levelled in the edit instead (joinfix), frame by frame.
SETTLED = slice(4, 8)      # the frames of B that are compared with A's last frames: after the dip, before the action


def _y(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb)


def lap(gray):
    return float(cv2.Laplacian(gray if gray.dtype == np.uint8 else gray.astype(np.float64), cv2.CV_64F).var())


def stats(frames):
    """Median detail, brightness, contrast and colour of a few frames."""
    yc = [_y(f).astype(np.float32) for f in frames]
    return {"sharp": float(np.median([lap(y[..., 0]) for y in yc])), "luma": float(np.median([y[..., 0].mean() for y in yc])),
            "contrast": float(np.median([y[..., 0].std() for y in yc])), "cr": float(np.median([y[..., 1].mean() for y in yc])),
            "cb": float(np.median([y[..., 2].mean() for y in yc]))}


def step(a_end, b_start):
    """How B's first frames differ from A's last frames. Ratios for detail / brightness / contrast (1.0 = same),
    differences in levels for the two colour channels."""
    a, b = stats(a_end), stats(b_start)
    return {"sharp": round(b["sharp"] / max(a["sharp"], 1e-6), 3), "luma": round(b["luma"] / max(a["luma"], 1e-6), 3),
            "contrast": round(b["contrast"] / max(a["contrast"], 1e-6), 3), "cr": round(b["cr"] - a["cr"], 2), "cb": round(b["cb"] - a["cb"], 2)}


def judge(st, T):
    """-> list of problems (empty = the join carries across)."""
    out = []; (s0, s1), (l0, l1) = T["handoff_sharp"], T["handoff_luma"]
    if not s0 <= st["sharp"] <= s1:
        out.append(f"detail step at the chained start: x{st['sharp']:.2f} of the previous shot's last frames (allowed {s0}-{s1})")
    if not l0 <= st["luma"] <= l1:
        out.append(f"brightness step at the chained start: x{st['luma']:.3f} (allowed {l0}-{l1})")
    if max(abs(st["cr"]), abs(st["cb"])) > T["handoff_chroma"]:
        out.append(f"colour step at the chained start: {st['cr']:+.1f} / {st['cb']:+.1f} levels (allowed {T['handoff_chroma']})")
    return out


def sharpen_to(img, gain, sigma=1.0):
    """Unsharp-mask `img` until its detail measure is `gain` times what it was (gain < 1 softens)."""
    if abs(gain - 1.0) < 0.01:
        return img
    f = img.astype(np.float32); hi = f - cv2.GaussianBlur(f, (0, 0), sigma); base = lap(_y(img)[..., 0])
    lo_a, hi_a = (-0.95, 0.0) if gain < 1 else (0.0, 6.0)
    for _ in range(18):
        a = (lo_a + hi_a) / 2
        out = np.clip(f + a * hi, 0, 255).astype(np.uint8)
        if lap(_y(out)[..., 0]) / max(base, 1e-6) < gain: lo_a = a
        else: hi_a = a
    return np.clip(f + ((lo_a + hi_a) / 2) * hi, 0, 255).astype(np.uint8)


def compensate(img, comp):
    """The start frame as the model should see it so that what it plays back matches the previous shot."""
    out = sharpen_to(img, float(comp.get("sharp", 1.0)))
    g = float(comp.get("luma", 1.0))
    if abs(g - 1.0) > 0.002:
        out = np.clip(out.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return out


def retune(comp, st):
    """Correct the compensation by the measured error (multiplicative, clamped so it cannot run away)."""
    return {"sharp": round(float(np.clip(comp.get("sharp", 1.0) / max(st["sharp"], 0.2), 0.7, 3.2)), 3), "luma": float(comp.get("luma", 1.0))}
