"""Grades: another time of day made from a plate by plain image maths, so nothing in the room can move.

Why: a night version made by an image EDIT of the day plate came out sunlit, with sun patches on the floor and a window
drawn into a door (Flat 1104, 17 Nov 2026). A grade cannot add or move anything: every pixel keeps its place, only its
brightness and colour change. The "night" numbers are the ones measured from the hand-graded Flat 1104 night plates
(night = 0.38 x day ^ 2.13 in brightness, a cold blue cast).

  apply(src, dst, "night")                      a preset by name
  apply(src, dst, {"gamma": 2.13, "gain": 0.38, "tint": [1.26, 1.04, 0.84], "keep_colour": 0.3})   (tint is B, G, R)
"""
import numpy as np, cv2

PRESETS = {
    "night": {"gamma": 2.13, "gain": 0.38, "tint": [1.26, 1.04, 0.84], "keep_colour": 0.30},
    "dusk": {"gamma": 1.45, "gain": 0.62, "tint": [1.10, 1.00, 0.95], "keep_colour": 0.55},
    "dim": {"gamma": 1.25, "gain": 0.55, "tint": [1.0, 1.0, 1.0], "keep_colour": 1.0},
}


def spec_of(g):
    """A preset name or a dict (missing fields come from "night")."""
    if isinstance(g, str):
        if g not in PRESETS: raise ValueError(f"no grade called {g} (grades: {sorted(PRESETS)})")
        return dict(PRESETS[g])
    return dict(PRESETS["night"], **g)


def grade(img, g):
    """img: BGR uint8 -> BGR uint8, graded. Brightness goes through gain x Y ^ gamma; colour is the tint, with
    keep_colour of the picture's own colour left in."""
    g = spec_of(g); im = img.astype(np.float32) / 255.0; y = 0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]
    yn = float(g["gain"]) * np.power(np.clip(y, 0, 1), float(g["gamma"])); own = im / np.maximum(y, 1e-3)[..., None]      # the picture's own colour, as channel over brightness
    k = float(g.get("keep_colour", 0.3)); col = np.array(g["tint"], np.float32)[None, None] * ((1 - k) + k * np.clip(own, 0.0, 3.0))
    return np.clip(yn[..., None] * col * 255.0, 0, 255).astype(np.uint8)


def apply(src, dst, g):
    im = cv2.imread(str(src))
    if im is None: raise ValueError(f"cannot read {src}")
    cv2.imwrite(str(dst), grade(im, g)); return dst
