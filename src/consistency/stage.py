"""Stage: people put into a real room picture at their true size, drawn in place.

The room stays the photo it is. Its camera is calibrated (consistency.calib: horizon and camera height), which gives
the exact size of a person at any point of its floor. Each person is then DRAWN IN PLACE by the image edit model, in a
crop of the plate cut so that the figure should fill it, with the character's full-length master as the reference for
who they are and what they wear. The figure that comes back is MEASURED against the size the calibration demands at
the spot where its feet actually are; if it is off, the crop is re-cut by exactly that factor and the person is drawn
again. Then the master face is swapped on, the crop's exposure is brought back to the plate's (the model always shifts
it), and only the figure, with the soft shadow round it, is laid onto the untouched plate.

Why this and not pasting or grey dummies (Flat 1104, 17-18 Nov 2026): a pasted cut-out stands in a room like a paper
doll; a grey dummy handed to an edit over the whole frame came back an adult where a child sat, or twice, or not at
all, because nothing measured what came back. Here the edit model does what it is good at (a person who belongs in
the light, sits with weight, casts a shadow) and arithmetic does what it is bad at (size).

A still in the scene file:
  "BED_NIGHT": {"recipe": "stage", "plate": "loc:BEDROOM/night_lamp",
     "light": "night: warm light from the bedside lamp on the right, cool dim light from the window on the left",
     "people": [
       {"char": "NAINA", "at": [0.50, 0.905], "posture": "sitting", "on": "the foot end of the bed", "seat_m": 0.5, "facing": "camera", "doing": "her hands rest on her knees"},
       {"char": "KABIR", "at": [0.84, 0.80], "posture": "standing", "facing": "left", "doing": "he looks down at her"},
       {"char": "ISHAAN", "at": [0.16, 0.84], "posture": "standing", "facing": "camera", "holds": "DOLL"}]}
"at" is where the feet touch the floor in the picture (x, y as shares of width and height; y may be over 1 when the
feet are below the frame). Postures: standing, sitting (on an edge, feet on the floor; "seat_m" is the height of the
seat; "feet": "off" for a seat the feet do not reach the ground from: a high wall, a bicycle, a car seat, and then "at"
is the point on the ground straight below the seat, not the feet, and the size is read from the head only), sitting_floor,
kneeling, walking, running, crouching, leaning (against "on"), free ("pose" in words and "tall_m", see below). Someone IN bed (lying, sitting up under covers) is
refused: see NOT_IN_BED below and docs/STAGE.md. People are drawn far ones first.

Places that are not rooms (18 Nov 2026): the geometry was always a ground plane and a camera height, only the words
assumed a home. A location in bible.json may say what people stand on there ("ground": "pavement", default "floor")
and what the place is ("place": "street", default "room"); a still may override either. Outside a room nobody sits on
"the edge of the bed": a sitter or a leaner without "on" is refused. "level_m" on a person: their feet (or the base of
their seat) are that many metres above the calibrated ground (a step, a kerb, a low stage; negative below); "at" stays
where the feet are in the picture, and the ground straight below them is found from the calibration (ground_row).
Without any of these every word and number is what it was before (a changed prompt redraws a finished film).

No readable face, animals, free poses (18 Nov 2026). Someone whose face the network cannot read in the costume worn
(bible.json "face": false on the character or the costume, or "kind": "animal") is drawn and sized like anyone, and
their clothes are checked like anyone's, but their face is not locked or scored, nobody is rejected for "two faces" on
their account, the still's cast says {"face": false, "why": "no face"} and the still is flagged for the eye. Any person
may take "posture": "free" with "pose" (words) and "tall_m" (metres from the ground to the top of the figure in that
pose), optionally "wide_m" (how far it reaches across the picture, metres): "{Subj} {pose}, {facing}."; fitted like the
ground postures, nothing posture-specific checked. An animal may
only be "free"; its reference is its side master when it faces left, right or in profile (mirrored for the right),
and its words say "looks exactly as in the second picture" for "wears exactly the clothes".

usage: python -m consistency.stage <film> <SCENE> <STILL> [--dry]      --dry: only the guide picture with each person's target box
"""
import json, pathlib, sys, time
import numpy as np, cv2
from . import cfg, calib as calib_mod, compose, continuity

ROOM_KEPT = 0.35        # the room's light-and-dark pattern in the edit against the cut's: under this the edit painted a new room and the try is thrown away
MIN_SIDE = 220          # px of a 1024-wide plate: the smallest cut handed to the edit (a 160 px cut blown up six times was re-imagined every time; 300 px was kept as it is)
GATE = (0.92, 1.09)      # a drawn figure against the size the calibration demands: inside this it is accepted
LIMIT = (0.86, 1.16)     # the best of all tries outside this: the person failed, the still fails
CONTACT_FULL_M = 0.25   # the drawn shadow is kept in full up to this height above where the person touches the room (feet, or a seat): a contact shadow
CONTACT_ZERO_M = 0.60   # and none from this height up: higher, the "darkening" is the edit repainting the room beside the person (A01_FAMILY: frame, mullion, glass beside KABIR)
SHADOWS = (True, False, "all")      # person["shadow"]: the contact band (default), none, or the map at every height (someone against a wall under a hard light)
POSTURE = {      # how high the top of the figure is above its base, as (base raise, own height) in terms of seat and the person's height h
    "standing": lambda h, seat: (0.0, h), "sitting": lambda h, seat: (0.0, seat + 0.52 * h), "sitting_floor": lambda h, seat: (0.0, 0.55 * h),
    "kneeling": lambda h, seat: (0.0, 0.74 * h),
    # walking, running, crouching, leaning: estimates from body proportions (18 Nov 2026), not yet checked on real stills
    "walking": lambda h, seat: (0.0, 0.97 * h), "running": lambda h, seat: (0.0, 0.93 * h), "crouching": lambda h, seat: (0.0, 0.60 * h), "leaning": lambda h, seat: (0.0, 0.97 * h),
}
WORDS = {"standing": "stands", "sitting": "sits on {on}, feet on the {ground}", "sitting_floor": "sits on the {ground}", "kneeling": "kneels on the {ground}, upright",
         "walking": "walks, in mid-stride", "running": "runs, in full stride", "crouching": "crouches low, knees deeply bent, feet on the {ground}", "leaning": "stands leaning against {on}"}
FEET_OFF = "sits on {on}"      # "sitting" with "feet": "off": a seat the feet do not reach the ground from (a high wall, a bicycle, a car seat, a swing); the target is sitting's, "at" is the ground below the seat, the size is read from the head (_ratio)
EYE_DROP = 0.064      # the top of the head down to the eyes, in the person's height (standing eyes 0.936 h): eye_height()
LEVEL_MIN = 0.15      # |1 - level / camera height| under this: the feet are at about the camera's height, where the ground row below them cannot be read (it runs off to the horizon)
# Where the drawn feet land against where "at" puts them, as a share of the target's height: e = (drawn lowest row -
# target bottom) / target height. Measured 18 Nov 2026: the eleven good figures of Flat 1104 +0.03 to +0.14 (toes and
# shoes reach below the contact point), the lab's good ones -0.03 to +0.16; FOREST NAINA +0.37 (drawn far nearer than
# placed, and kept as best of four because her size was read where her feet landed).
BAND = (-0.10, 0.20)
FEET_REACH = 0.06       # a fitted figure's lowest row goes this far below the target bottom (the median of the good stills)
# A fit may shrink to FIT_DOWN (18 Nov 2026; 0.40 before): a figure drawn four times too large and scaled down is still
# sharp, and the cap it set on a grown cut stopped FOREST_SIT's crouching boy (148 px on bare path) at a 383 px cut
# while the room kept was rising with the cut (0.06, 0.19, 0.33).
FIT_DOWN = 0.25
FIT_S = (FIT_DOWN, 1.12)    # the fit's scale: shrinking is harmless, enlarging softens
# Up to FIT_UP when the figure still ends up no larger than the edit drew it (18 Nov 2026): s x (cut in the plate / edit
# picture) <= 1, since a figure drawn at 1024 px is scaled DOWN into a cut of 220 to 500 plate px. The boy beside adults
# comes back small on the first tries every time and each try cost an edit: A01 ISHAAN 0.82 and 0.79 (the old run 0.74
# and 0.78), B02 0.83 and 0.86, A04 0.91, FOREST 0.73. Where the cut is nearly as large as the edit (product over 1
# below 1.12), the old limit 1.12 still holds: no try that was fitted before stops being fitted.
FIT_UP = 1.35
FIT_SHIFT = 0.75        # the fit moves the feet at most this many target heights, or half the side of the cut the figure was drawn in when that is more (18 Nov 2026: in the 495 and 615 px cuts a 148 px boy is now drawn in, his feet may be 95 px below his mark at the plate's bottom edge, and drawn 60 px off centre as well the move passes 0.75 x 148 = 111 px; the fitted figure must stay inside its cut anyway)
FEET_ROWS = 0.06        # the figure's lowest rows (share of its height) whose centre is "where the feet are" across
# Sitters (18 Nov 2026, round 2): anyone who sits on something is sized by the HEAD over the floor point "at" (under the
# front of the seat), as feet-off sitters were: a table hid NAINA's legs in CAFE_TWO, her figure ended at the tabletop
# and a good drawing read x4.77 "feet 230 px above" on all four tries. The place check is across only: the figure's
# centre within SIT_X x the target's width of "at". The gate is wider (seat heights are estimates and people slouch:
# FOREST_SIT's NAINA on the bench read 0.90 and 0.905, good, and was redrawn twice); no fit. The cut always holds the
# target box and the floor point (CAFE_TWO tries 1 and 3 had their bottom edge 60 px above "at").
SIT_GATE = (0.88, 1.12); SIT_X = 0.6
SAME_CUT_PX = 4         # cuts that differ by this much or less on every edge are the same cut (FOREST_SIT tries 0 and 1: 2 px apart, both paid for)
GROW = 1.5; GROW_MIN_FIT = 0.28      # after "the edit painted a new place": the next cut's side x1.5, but never so large that the fit would shrink the figure below 0.28 (about span / (0.86 x side), a little over FIT_DOWN; 0.45 with a 0.40 fit until 18 Nov 2026); FOREST_SIT_B's boy was kept only in a 584 px cut (x0.765)
GROUNDED = ("standing", "walking", "running", "leaning", "crouching", "kneeling", "sitting_floor", "free")      # people who touch the ground: fitted; a sitter's place is fixed by the seat (checked only), a feet-off sitter's feet hang anywhere
# Free poses (18 Nov 2026), for animals and for people: "posture": "free" with "pose" (words: "stands on all four legs",
# "crawls on hands and knees") and "tall_m" (metres from the ground to the top of the figure in that pose). The top is
# tall_m above the ground point "at"; the fit applies as for the other ground postures; nothing posture-specific is
# checked (no standing-width check, no seat). An animal ("kind": "animal" in bible.json) may only be "free".
# "wide_m" (18 Nov 2026, optional): how far the figure reaches across the picture in metres (a dog side-on 0.9, a
# crawling man 1.2); the target's width comes from it (default half of tall_m, as before), the cut holds both (its side
# is the larger of the height and the width it needs, _crop_for), and the size is still read by height.
FREE = "free"
FREE_EXAMPLE = "\"posture\": \"free\", \"pose\": \"stands on all four legs\", \"tall_m\": 0.75, \"wide_m\": 1.0 for a medium dog side-on"      # tall_m to the top of the HEAD (round 3: 0.6 made a small dog; a medium dog's back is about 0.5)


def _obj(subj):
    """The object pronoun for a subject pronoun: her, it, him (as before 18 Nov 2026 for everyone who is not "she" or "it")."""
    return "her" if subj == "she" else "it" if subj == "it" else "him"


def free_problem(person, kind="person"):
    """What is wrong with a person's posture for their kind, in words, or None: an animal is only "free"; "free" needs
    "pose" and a positive "tall_m"."""
    who = person.get("char", "someone"); posture = person.get("posture", "standing")
    if kind == "animal" and posture != FREE:
        return f"{who} is an animal: an animal's posture is \"free\", with the pose in words and its height in that pose, for example {FREE_EXAMPLE} (not \"{posture}\")"
    if "wide_m" in person and posture != FREE: return f"{who}: \"wide_m\" is only for \"posture\": \"free\" (the other postures have their own width)"
    if posture != FREE: return None
    wide = person.get("wide_m")
    if wide is not None and not (isinstance(wide, (int, float)) and not isinstance(wide, bool) and wide > 0): return f"{who}: \"wide_m\" is {wide!r}; it is how far the figure reaches across the picture in metres, over 0 (a dog side-on 0.9, a crawling man 1.2), or left out (half of \"tall_m\")"
    tall = person.get("tall_m"); ok_tall = isinstance(tall, (int, float)) and not isinstance(tall, bool) and tall > 0
    if not str(person.get("pose") or "").strip() or not ok_tall:
        return (f"{who} is \"posture\": \"free\" without " + " and ".join(x for x in ("\"pose\"" if not str(person.get("pose") or "").strip() else "", "a \"tall_m\" over 0" if not ok_tall else "") if x)
                + f": write \"pose\": what the body does, in words, and \"tall_m\": metres from the ground to the top of the head (or the highest point) in that pose, for example {FREE_EXAMPLE}, or \"pose\": \"crawls on hands and knees\", \"tall_m\": 0.5")
    return None
# Clothes: colour signatures of two bands of the figure's own mask (shares of its height from the top of the hair):
# below the head and above the feet, so back views (no face) work too. continuity._hist / dist, as cfg "costume_dist".
TORSO, LEGS = (0.22, 0.50), (0.55, 0.92)
# Alone by default (18 Nov 2026): every person after the first is drawn into the cut of the room with NOBODY in it. In
# the rebuilt FOREST_TWO the boy's T-shirt was his own and his shorts took the woman's mustard (legs 0.69 to his own
# master, 0.66 to hers), and no clothes rule separates that without also rejecting his navy shorts beside KABIR's dark
# trousers (0.40 to 0.54 own, 0.40 to 0.47 KABIR): the leak is stopped at the source. Only someone whose target box
# overlaps a drawn person's by more than CLOSE of its own area sees them (two people that close must not be drawn
# through one another); the clothes check guards those, and a clothes rejection switches to alone.
CLOSE = 0.15
# Brightness in dark places (18 Nov 2026): median of the figure against the plate in a ring round it (0.6 figure-heights,
# other people grown by 20 px and pixels over 235 left out): daylight figures 0.16 to 0.79 of the ring's 75th percentile,
# FOREST NAINA 3.1, ISHAAN 2.5, KITCHEN MAAJI 6.9, Flat 1104 night B02 4.1, B01 1.8, B03 1.8, B04 1.7. The old cap (3 x the
# 90th percentile of all the surroundings + 12) is far too loose where a window or the sky is bright.
# Contact shadow (18 Nov 2026, round 2): figures the edit drew no shadow under read as stickers (STREET_TWO, STREET_WALK,
# A01_FAMILY, FOREST_SIT_B); a soft ellipse under the feet, tried by picture maths on those stills, grounds them without
# looking painted. Only where the plate is darkened there by less than CS_MIN already (contact_shadow).
CS_ROWS = 0.06; CS_LIFT = 0.01; CS_HALF_W = 0.62; CS_MIN_W = 8; CS_HALF_H = 0.03; CS_MIN_H = 3; CS_SIGMA = 0.018; CS_MIN_SIG = 2.0; CS_MIN = 0.12; CS_DEPTH = 0.22
RING = 0.6; RING_OTHERS_PX = 20; RING_HOT = 235; CAP_K = 1.8; CAP_ADD = 12.0
# No colour from the plate (18 Nov 2026): an ambient Lab tint (a = 0.35 x darkness toward the ring's median a, b) was
# tried and dropped: in B04_TURN and B02_WINDOW it turned the boy's blue pyjamas grey-green, because a dark room's ring
# is neutral (median a, b 126 / 127), and a ring weighted toward its bright pixels turned them teal. A costume's colour
# must not depend on the plate; only the brightness is held to it.
FACING = {"camera": "facing the camera","left": "turned a little toward the left of the picture, a three-quarter view with both eyes visible", "right": "turned a little toward the right of the picture, a three-quarter view with both eyes visible",
          "profile_left": "in profile, facing the left of the picture", "profile_right": "in profile, facing the right of the picture", "away": "seen from behind, back to the camera",
          "away_left": "seen from behind, turned a little to the left", "away_right": "seen from behind, turned a little to the right"}


def level_of(person):
    """person["level_m"]: how far above the calibrated ground their feet (or the base of their seat) are, metres."""
    return float(person.get("level_m") or 0.0)


def ground_row(cal, y, level):
    """The row of the calibrated ground straight below a point `level` metres above it that the picture shows at row y
    (rows as shares of the height). A point L above the ground row g is at g - L * (g - yh) / hc, so
    g = (y - L * yh / hc) / (1 - L / hc). With no level it is y itself. Refused where 1 - L / hc is near 0: feet at
    about the camera's height all lie on the horizon whatever their distance, so their row says nothing about size."""
    if not level: return y
    k = 1.0 - level / cal.hc
    if abs(k) < LEVEL_MIN: raise ValueError(f"\"level_m\": {level} puts the feet at about the camera's height ({cal.hc:.2f} m above the ground): there the picture shows every distance on the same row, so the size cannot be read from the ground. Stage the person on the ground, or calibrate a camera that stands clearly higher or lower than their feet")
    return (y - level * cal.yh / cal.hc) / k


def target(person, cal, plan_h, W, H, ipd_m=None):
    """Where a person's figure must be, from the calibration. -> {"top", "bottom" (rows, px), "cx", "span" (px),
    "width" (px), "top_m" (metres the figure rises above its base), "raise_m" (the base above the calibrated ground:
    the posture's raise plus the level), "level_m", "ground_y" (the ground row below the feet, share of H), "ipd_px"
    (eye distance the face must have, px of the picture W x H)}. ipd_m: the character's own eye distance in metres
    (scale.ipd_for, from their full-length master); without it the textbook 63 mm (55 mm under 1.4 m). A person with
    "level_m" is sized at the ground row below their feet (ground_row), with the base raised by the level."""
    h = float(person.get("height_m") or plan_h); posture = person.get("posture", "standing"); seat = float(person.get("seat_m", 0.45)); lv = level_of(person)
    raise_m, own = (0.0, float(person["tall_m"])) if posture == FREE else POSTURE[posture](h, seat); x, y = person["at"]      # free: the top is tall_m above the ground point
    if lv: y = ground_row(cal, y, lv); raise_m += lv
    top = cal.top(own, y, raise_m) * H; bottom = cal.row(y, raise_m) * H; span = bottom - top
    wide = {"standing": 0.42, "sitting": 0.62, "kneeling": 0.5, "sitting_floor": 0.95, "walking": 0.55, "running": 0.80, "crouching": 0.80, "leaning": 0.50}.get(posture, 0.5)      # the new four: estimates, 18 Nov 2026
    if posture == FREE and person.get("wide_m"): wide = float(person["wide_m"]) / own      # free with "wide_m": the width it gives, in the height's own pixels per metre (18 Nov 2026)
    width = span * wide; ipd = (ipd_m or (0.063 if h >= 1.4 else 0.055)) * cal.ppm(y) * H
    return {"top": top, "bottom": bottom, "cx": x * W, "span": span, "width": width, "top_m": own, "raise_m": raise_m, "posture": posture, "height_m": h, "ipd_px": ipd, "level_m": lv, "ground_y": y,
            "feet_off": posture == "sitting" and person.get("feet") == "off"}


def eye_height(t):
    """The eyes' height above the calibrated ground, metres, one rule for every posture: level + the posture's base
    raise + its own height - EYE_DROP h. Standing gives 0.936 h and sitting seat + 0.456 h, as scale.eye_m; before 18 Nov
    2026 sitting_floor and kneeling were given the sitting eye height (a kneeling 1.78 m man 1.26 m instead of 1.20,
    someone sitting on the floor 1.26 m instead of 0.87)."""
    return t["raise_m"] + (t["top_m"] - EYE_DROP * t["height_m"])


def _crop_for(t, W, H, scale=1.0):
    """The part of the plate the person is drawn in: cut so that the figure should fill it (head just under the top
    edge, feet just above the bottom edge). scale: the correction factor from an earlier try. W, H: the picture the
    person is staged on (the plate at film size, or the whole plate enlarged for a closer "frame": see canvas())."""
    side = max(t["span"] / 0.86, t["width"] / 0.8) * scale; cy = (t["top"] + t["bottom"]) / 2
    if t["posture"] == "sitting": side = max(side, max(t["span"], t["width"]) * 1.04)      # a sitter's cut holds the whole target box and the floor point "at", whatever a size correction says (18 Nov 2026)
    side = max(side, MIN_SIDE * W / cfg.W)      # never a cut so small that it is a blur when blown up: the edit paints a new room over a blur (MIN_SIDE is px of a 1024-wide plate, so it grows with an enlarged plate)
    x0, y0, x1, y1 = t["cx"] - side / 2, cy - side / 2, t["cx"] + side / 2, cy + side / 2
    X0, Y0, X1, Y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    return [X0, Y0, X1, Y1], {"top": y0 < -2, "bottom": y1 > H + 2, "left": x0 < -2, "right": x1 > W + 2}


def same_cut(b1, b2):
    """Two cuts within SAME_CUT_PX on every edge: the same picture to the edit."""
    return max(abs(u - v) for u, v in zip(b1, b2)) <= SAME_CUT_PX


def grown(t, W, scale_k):
    """The cut factor after "the edit painted a new place" (18 Nov 2026): the side x GROW about the target, at most
    span / (0.86 x GROW_MIN_FIT) so the fit stays at or above GROW_MIN_FIT. -> the new scale for _crop_for, or None
    when the cut cannot grow."""
    base_side = max(t["span"] / 0.86, t["width"] / 0.8); cur = max(base_side * scale_k, MIN_SIDE * W / cfg.W); new = min(GROW * cur, t["span"] / (0.86 * GROW_MIN_FIT))
    return None if new <= cur + SAME_CUT_PX else new / base_side


def _size(w, h, long=1024):
    """An edit size with the crop's shape, sides in steps of 64."""
    k = long / max(w, h); return max(384, int(round(w * k / 64)) * 64), max(384, int(round(h * k / 64)) * 64)


def _cut_words(t, cal, H, pos):
    """What the bottom edge of the picture cuts the figure at, in words (a foreground person whose feet are below the
    plate's own bottom edge). A free pose (an animal, someone crawling) has no body part at a known height: the words
    say only that its lowest part is below the picture (18 Nov 2026)."""
    if t["bottom"] <= H + 2: return ""
    if t["posture"] == FREE: return f" The bottom edge of the picture cuts across {pos} figure: the lowest part of {pos} figure is not in the picture."
    up = (t["bottom"] - H) / max(1e-6, t["span"]) * t["top_m"]      # metres above the base where the frame ends
    part = "ankles" if up < 0.25 else "knees" if up < 0.62 else "hips" if up < 0.95 else "waist" if up < 1.15 else "chest"
    return f" The bottom edge of the picture cuts {pos} off at the {part}: nothing below the {part} is in the picture."


def words_for(bible, spec):
    """What people stand on and what the place is, for a staged still: the still's own "ground" / "place", else its
    plate's location in bible.json (a "loc:" plate only), else "floor" and "room". A leading "the " is dropped, since
    the words put their own ("on the {ground}"): "the wooden deck" is a natural way to write it. -> (ground, place)"""
    plate = str(spec.get("plate", "")); lid = plate[4:].partition("/")[0] if plate.startswith("loc:") else None
    bare = lambda w: w[4:] if w.lower().startswith("the ") else w
    return bare(spec.get("ground") or (bible.ground(lid) if lid else "floor")), bare(spec.get("place") or (bible.place(lid) if lid else "room"))


def pose_words(person, posture, ground="floor", place="room"):
    """The posture in words. "on" is what they sit on or lean against; only in a room may a sitter go without it (the
    edge of the bed, as before 18 Nov 2026). A ValueError says what to write."""
    who = person.get("char", "someone"); feet = person.get("feet")
    if posture == FREE:      # the pose in the scene's own words (free_problem has checked it is there)
        if feet is not None: raise ValueError(f"{who}: \"feet\": {feet!r} is only for \"posture\": \"sitting\", as \"feet\": \"off\" (a seat the feet do not reach the ground from)")
        return str(person["pose"]).strip().rstrip(".")
    if feet is not None and not (feet == "off" and posture == "sitting"): raise ValueError(f"{who}: \"feet\": {feet!r} is only for \"posture\": \"sitting\", as \"feet\": \"off\" (a seat the feet do not reach the ground from)")
    if not person.get("on") and (posture == "leaning" or (posture == "sitting" and place != "room")):
        what = 'they lean against, e.g. "on": "the wall"' if posture == "leaning" else 'they sit on, e.g. "on": "the bench"'
        raise ValueError(f"{who} is \"{posture}\" in a {place} without \"on\": say what {what}" + (" (only a sitter in a room is on the edge of the bed by default)" if posture == "sitting" else ""))
    return (FEET_OFF if feet == "off" else WORDS[posture]).format(on=person.get("on", "the edge of the bed"), ground=ground)


def prompt_for(bible, person, t, cut, light, style, n_refs, others, ground="floor", place="room", costume=None):
    c = bible.chars[person["char"]]; who, pos, subj = c["who"], c["pos"], c["subj"]; posture = t["posture"]; animal = bible.kind(person["char"]) == "animal"
    hid = bible.hidden(person["char"], costume or person.get("costume")); hid = f" {hid}" if hid else ""      # a person whose face is hidden: what hides it, a sentence of its own after the facing (18 Nov 2026)
    pose = pose_words(person, posture, ground, place)
    face = FACING.get(person.get("facing", "camera"), person.get("facing", "facing the camera"))
    frame = (f"{pos.capitalize()} whole figure is in the picture: the top of {pos} head just under the top edge" + (f", {pos} feet just above the bottom edge." if not (cut or t.get("feet_off")) else ".") + cut)      # feet off: the cut reaches down to the ground under the seat, so the feet are not at its bottom edge
    holds = f" {subj.capitalize()} holds {bible.spec['props'][person['holds']].get('desc', 'the ' + person['holds'].lower())} from the third picture in {pos} hands, exactly as it looks there." if person.get("holds") else ""
    doing = (" " + person["doing"].strip().rstrip(".") + ".") if person.get("doing") else ""
    keep = ("Keep everything else in the first picture exactly as it is: the room, the furniture, the light" if place == "room" else f"Keep everything else in the first picture exactly as it is: the {place} and everything in it, the light") + (", and the people already there" if others else "") + "."
    wears = f"{subj.capitalize()} looks exactly as in the second picture." if animal else f"{subj.capitalize()} wears exactly the clothes of the second picture."      # an animal's costume is its coat (18 Nov 2026)
    return (f"Add {who} from the second picture into the first picture. {subj.capitalize()} {pose}, {face}.{hid}{doing} {frame} {wears}{holds} "
            f"{('It is ' + light.strip().rstrip('.') + '. The same light falls on ' + _obj(subj) + '.') if light else 'The light of the ' + place + ' falls on ' + _obj(subj) + '.'} {keep} {style}").replace("  ", " ")


def _gain(before, after, keep):
    """The exposure and colour shift the edit gave the whole crop, as one gain per channel, read where nothing was drawn
    (keep: 1 where the picture should be unchanged). after * gain is back in the plate's exposure."""
    k = keep > 0
    if k.sum() < 500: return np.ones(3, np.float32)
    return np.array([float(np.clip(np.median((before[..., c][k].astype(np.float32) + 6.0) / (after[..., c][k].astype(np.float32) + 6.0)), 0.4, 2.5)) for c in range(3)], np.float32)


def measure(before, after, t_in_crop, taken=None, whole=False):
    """The figure the edit drew. The segmentation matte finds whole people (dark trousers on a dark floor included,
    which a before/after difference loses: first night test, 18 Nov 2026, measured a man as head-to-hips and shrank
    him); the difference only says which matte area is NEW. before, after: BGR at the same size. t_in_crop: the
    target box in these pixels. taken: 1 where people drawn earlier are (they are not the new figure). whole: also every
    other new part that overlaps the target and lies below the chosen one (a sitter cut in two by a tabletop: CAFE_TWO,
    18 Nov 2026, NAINA's torso and her lap and legs were two parts, and only the torso was laid: a figure floating
    behind the table over an empty chair). -> {"box", "mask" (uint8, the whole figure), "soft" (the matte, 0..1)} or None"""
    m = compose.matte(after)
    if m is None: return None
    solid = (m > 0.5).astype(np.uint8)
    if taken is not None: solid &= (cv2.dilate(taken, np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)
    g = _gain(before, after, 1 - cv2.dilate(solid, np.ones((41, 41), np.uint8)))
    diff = np.abs(np.clip(after.astype(np.float32) * g, 0, 255) - before.astype(np.float32)).mean(2); changed = cv2.GaussianBlur(diff, (0, 0), 3) > 10
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid); best = None
    for k in range(1, n):
        x, y, w, h, a = [int(v) for v in st[k]]
        if a < 0.006 * solid.size: continue
        if changed[lab == k].mean() < 0.2: continue      # it was there before (a lamp, a pillow): not somebody new
        ox = min(x + w, t_in_crop[2]) - max(x, t_in_crop[0]); oy = min(y + h, t_in_crop[3]) - max(y, t_in_crop[1]); score = max(0, ox) * max(0, oy)
        if best is None or score > best[0]: best = (score, k, [x, y, x + w, y + h])
    if best is None or best[0] <= 0: return None
    mask = (lab == best[1]).astype(np.uint8)
    if whole:
        for k in range(1, n):
            x, y, w, h, a = [int(v) for v in st[k]]
            if k == best[1] or a < 0.006 * solid.size or changed[lab == k].mean() < 0.2 or y < best[2][1]: continue
            if min(x + w, t_in_crop[2]) - max(x, t_in_crop[0]) > 0 and min(y + h, t_in_crop[3]) - max(y, t_in_crop[1]) > 0:
                mask |= (lab == k).astype(np.uint8); b_ = best[2]; best = (best[0], best[1], [min(b_[0], x), min(b_[1], y), max(b_[2], x + w), max(b_[3], y + h)])
    # Is the room still the room? Away from every figure, the light-and-dark pattern of the edit against the cut's
    # (measured: 0.57 to 0.87 where the edit added a person to the room, 0.04 where it painted a new room).
    away = (cv2.dilate(solid, np.ones((61, 61), np.uint8)) == 0)
    if taken is not None: away &= (cv2.dilate(taken, np.ones((31, 31), np.uint8)) == 0)
    kept = 1.0
    if away.sum() > 2000:
        ga = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)[away]; gb = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)[away]
        kept = float(np.corrcoef(ga, gb)[0, 1]) if (ga.std() > 0.5 and gb.std() > 0.5) else 1.0
    return {"box": best[2], "mask": mask, "soft": m * cv2.dilate(mask, np.ones((7, 7), np.uint8)), "gain": g, "changed": changed, "room_kept": kept}


def tone_back(before, after, figure):
    """The edit model shifts the exposure and colour of the whole crop. Bring it back to the plate's: one gain per
    channel read where the figure is NOT (white balance and exposure), then the slow left-over difference in
    brightness only, kept small (slow_ratio). Per-channel local ratios in dark rooms tinted people purple (first night
    test)."""
    bg = (cv2.dilate(figure, np.ones((41, 41), np.uint8)) == 0).astype(np.float32); g = _gain(before, after, bg)
    out = np.clip(after.astype(np.float32) * g, 0, 255)
    return np.clip(out * slow_ratio(before, out.astype(np.uint8), bg)[..., None], 0, 255).astype(np.uint8)


def slow_ratio(before, out, bg):
    """The slow brightness correction, one factor per pixel (0.75 to 1.33): the plate's luminance over the gained
    edit's, both blurred over the room only (bg: 1 where the figure is not). Read at scale s where enough room is
    within reach, else at 4 s, else one number for the whole cut, blended smoothly by how much room each scale sees.
    It switched to exactly 1.0 where no room was within s, and deep inside a large figure that left a pale patch with
    a hard edge in the middle of the clothes: an oval on NAINA's kurta in V2_NIGHT1 B03_DOORWAY, a patch on the boy's
    back in B04_TURN (largest step between neighbouring pixels inside the figure 0.25 and 0.265; 7.6 and 12.4 percent
    of the figure in the 1.0 island; 18 Nov 2026)."""
    s = max(15.0, 0.06 * max(before.shape[:2])); Lb = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32); La = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def at(sig):      # the ratio read from the room within reach at this scale, and how much room that is
        w = cv2.GaussianBlur(bg, (0, 0), sig)
        return np.clip((cv2.GaussianBlur(Lb * bg, (0, 0), sig) / (w + 1e-3) + 8.0) / (cv2.GaussianBlur(La * bg, (0, 0), sig) / (w + 1e-3) + 8.0), 0.75, 1.33), w
    r1, w1 = at(s); r2, w2 = at(4 * s); k = bg > 0
    rg = float(np.clip((np.median(Lb[k]) + 8.0) / (np.median(La[k]) + 8.0), 0.75, 1.33)) if k.sum() >= 500 else 1.0      # the whole cut's
    t1 = np.clip(w1 / 0.2, 0, 1); t2 = np.clip(w2 / 0.2, 0, 1)
    return t1 * r1 + (1 - t1) * (t2 * r2 + (1 - t2) * rg)


def shadow_of(before, toned, figure):
    """What the person darkens around them (the shadow on the floor and the wall the edit drew): a soft map, 1 = no
    change, down to 0.5, fading out away from the figure. Multiplied into the plate, so the person stands IN the room.
    Both pictures are blurred over the ROOM's pixels only (outside the figure grown by 3 px; a normalised blur), so the
    figure's own darkness is never spread outward: blurred over everything, dark hair against a pale wall pulled the
    ratio down in a 5 px band round the silhouette and drew a dark glow round NAINA's head in A02_MOTHER_SON (the ring
    1 to 4 px outside her upper body -16 grey levels against the room, on a wall with no shadow; 18 Nov 2026).
    The map covers every height; draw_person keeps it only near where the person touches the room (contact_band)
    unless the person says "shadow": "all"."""
    w = (cv2.dilate(figure, np.ones((7, 7), np.uint8)) == 0).astype(np.float32); wb = cv2.GaussianBlur(w, (0, 0), 5)
    room_blur = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) * w, (0, 0), 5) / np.maximum(wb, 1e-3)
    lb = room_blur(before) + 6.0; la = room_blur(toned) + 6.0
    r = np.clip(la / lb, 0.5, 1.0); r = np.where(r > 0.93, 1.0, r); r = np.where(wb > 0.05, r, 1.0)      # only real darkening; where hardly any room is near, too little to trust: no shadow
    ys, xs = np.nonzero(figure); reach = max(12, int(0.22 * (ys.max() - ys.min() + 1))) | 1
    near = cv2.GaussianBlur(cv2.dilate(figure, np.ones((reach, reach), np.uint8)).astype(np.float32), (0, 0), reach / 3.0)
    return cv2.GaussianBlur(1.0 - (1.0 - r) * near, (0, 0), 2)


def shadow_mode(person):
    """person["shadow"], checked: True (the default: kept where the person touches the room), False (none), "all"."""
    v = person.get("shadow", True)
    if not (v is True or v is False or v == "all"): raise ValueError(f"{person.get('char', 'someone')}: \"shadow\" is {v!r}; it is true (where the person touches the room, the default), false (none) or \"all\" (at every height)")
    return v


def contact_band(rows, feet_row, px_per_m, lift=0.0):
    """How much of the drawn shadow is kept on each row of the cut: 1 up to CONTACT_FULL_M above the contact row
    (feet_row, minus `lift` metres for a seat), falling to 0 at CONTACT_ZERO_M, none above. Metres through the
    calibration, so a child and an adult get the same band. Above it the plate stays as photographed: there the map
    only kept what the edit repainted beside the person (A01_FAMILY, 18 Nov 2026: a white line along KABIR's sleeve
    and greyer glass beside him; without the map the edge was clean). -> float32 (rows, 1)"""
    y = np.arange(rows, dtype=np.float32)[:, None]; full = feet_row - (lift + CONTACT_FULL_M) * px_per_m; zero = feet_row - (lift + CONTACT_ZERO_M) * px_per_m
    return np.clip((y - zero) / max(1e-6, full - zero), 0.0, 1.0).astype(np.float32)


def _face_of(dets, fig_box, want_ipd):
    """The new person's own face among the faces found in the crop: inside the figure, of a believable size for it
    (not the doll in their hands, not somebody behind), the largest of those."""
    ok = []
    for d in dets:
        ex, ey = (d["kps"][0] + d["kps"][1]) / 2; ipd = float(np.linalg.norm(d["kps"][1] - d["kps"][0])); size = max(ipd, 0.95 * float(np.linalg.norm((d["kps"][3] + d["kps"][4]) / 2 - (d["kps"][0] + d["kps"][1]) / 2)))
        if not (fig_box[0] <= ex <= fig_box[2] and fig_box[1] <= ey <= fig_box[1] + 0.45 * (fig_box[3] - fig_box[1])): continue
        if not 0.55 <= size / max(1.0, want_ipd) <= 1.9: continue
        ok.append((size, d))
    return max(ok, key=lambda q: q[0])[1] if ok else None


def _ratio(got, t, person, cal, box, k, clipped, H, eh):
    """A drawn figure against the size the calibration demands. -> (ratio, figure box in the picture [x0, top, x1, bottom])"""
    X0, Y0 = box[0], box[1]; kx, ky = k; gx0, gy0, gx1, gy1 = got["box"]; top_f, bot_f = Y0 + gy0 / ky, Y0 + gy1 / ky
    cut_bottom = clipped["bottom"] and gy1 >= eh - 4 and t["bottom"] > H      # only when the feet SHOULD be below the plate: a cut that merely runs out of plate below feet that are inside it (AT_WINDOW: 42 px) still measures the whole figure
    figbox = [round(X0 + gx0 / kx), round(top_f), round(X0 + gx1 / kx), round(bot_f)]
    if t.get("feet_off") or t["posture"] == "sitting":      # every sitter since 18 Nov 2026 (the furniture hides legs); feet that do not reach the ground hang anywhere (a bicycle 0.15 m, a 1.2 m wall 0.65 m, a car seat hides them): the head's height above the known ground point below the seat is the size. Read from the lowest drawn point a figure drawn exactly right read x1.21 on a 1.2 m wall (18 Nov 2026)
        return float((t["bottom"] - top_f) / max(1.0, t["bottom"] - t["top"])), figbox
    if cut_bottom:      # the feet are below the plate's own bottom edge: the head's height above that edge is all that can be compared (weak: the edit may squeeze the whole figure in)
        return float((H - top_f) / max(1.0, H - t["top"])), figbox
    # the size the calibration demands WHERE THE FEET ACTUALLY ARE (a figure drawn a little nearer must be a little larger)
    # (fy is the GROUND row: for someone on a level, the one below where their drawn feet are; with no level it is the drawn feet's row, as before)
    lv = t.get("level_m", 0.0); fy = ground_row(cal, bot_f / H, lv) if t["raise_m"] == lv else t.get("ground_y", person["at"][1]); want = (cal.row(fy, t["raise_m"]) - cal.top(t["top_m"], fy, t["raise_m"])) * H
    return float((bot_f - top_f) / max(1.0, want)), figbox


def costume_of(scene, person):
    """The costume a person of a staged still wears: their own "costume", else the scene cast's."""
    cid = person["char"]; return person.get("costume") or (scene.cast.get(cid) if isinstance(scene.cast.get(cid), str) else None)


def clothes_sig(bgr, mask):
    """The clothes of a figure: continuity's colour histogram (chroma 12 x 12, lightness 4 at a quarter weight) of the
    torso band and of the legs band of its own mask (TORSO, LEGS: shares of the figure's height from its top row, so
    the head and the feet are left out and a back view needs no face). -> {"torso": hist, "legs": hist} or None"""
    ys = np.nonzero(mask)[0]
    if len(ys) < 200: return None
    y0, h = int(ys.min()), int(ys.max()) - int(ys.min()) + 1; lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB); out = {}
    for k, (a, b) in (("torso", TORSO), ("legs", LEGS)):
        band = np.zeros(mask.shape, np.uint8); band[y0 + int(a * h):y0 + int(b * h)] = 1; out[k] = continuity._hist(lab, (mask > 0).astype(np.uint8) & band)
    return out


def ref_clothes(path):
    """clothes_sig of a full-length master through its cut-out (body_*.rgba.png). -> sig or None"""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path else None
    if im is None or im.ndim != 3 or im.shape[2] != 4: return None
    return clothes_sig(np.ascontiguousarray(im[..., :3]), (im[..., 3] > 128).astype(np.uint8))


def clothes_dist(a, b):
    """The mean of the two bands' distances (continuity.dist: 0 the same, 1 nothing in common); a band missing on
    either side is left out. -> float or None"""
    if a is None or b is None: return None
    d = [continuity.dist(a[k], b[k]) for k in ("torso", "legs") if a.get(k) is not None and b.get(k) is not None]
    return float(np.mean(d)) if d else None


def target_box(t):
    """A target as a box [x0, top, x1, bottom], picture px."""
    return [t["cx"] - t["width"] / 2, t["top"], t["cx"] + t["width"] / 2, t["bottom"]]


def overlap_share(a, b):
    """How much of box a box b covers, as a share of a's area."""
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return float(max(0.0, w) * max(0.0, h) / max(1e-6, (a[2] - a[0]) * (a[3] - a[1])))


def body_ref(bible, cid, costume, back, side=False):
    """The cut-out a figure's clothes are compared with: the back master for a back view when there is one (an
    animal's side master for a side view), else the front."""
    return (bible.body(cid, costume, side=True) if side else None) or (bible.body(cid, costume, True) if back else None) or bible.body(cid, costume, False)


def _fit(got, t, person, cal, box, k, clipped, H, eh):
    """Size and place by arithmetic (18 Nov 2026): one similarity transform (uniform scale s about the feet, then a
    shift). Feet inside BAND: they stay where they were drawn and only s is solved. Moving them to target bottom + 0.06
    raised the size wanted: beside the kids' room's 0.75 m camera A04 try 0 (x0.914 at e 0.00) needed x1.21 and could
    not be fitted. Feet outside BAND: the lowest row goes to target bottom + FEET_REACH x target height and the centre of
    its lowest FEET_ROWS rows to the target's cx when it was more than half the target's width off (else x stays).
    Either way the size read by _ratio at the new place is 1.00 (s by bisection on _ratio, no second formula).
    -> {"scale", "shift_px", "move", "ratio_before", "e_before", "ratio_after", "figure" (the box after), "ok", "why",
    "_a", "_b" (the feet point before and after, picture px)}"""
    X0, Y0 = box[0], box[1]; kx, ky = k; gx0, gy0, gx1, gy1 = got["box"]; ys, xs = np.nonzero(got["mask"])
    low = ys >= ys.max() - FEET_ROWS * (ys.max() - ys.min() + 1); fx = X0 + float(xs[low].mean()) / kx; fb = Y0 + gy1 / ky
    r0, _ = _ratio(got, t, person, cal, box, k, clipped, H, eh); e0 = (fb - t["bottom"]) / max(1.0, t["span"])
    if BAND[0] <= e0 <= BAND[1]: tx, tb = fx, fb      # in the band: scale about the feet only
    else: tb = t["bottom"] + FEET_REACH * t["span"]; tx = t["cx"] if abs(fx - t["cx"]) > 0.5 * t["width"] else fx
    mp = lambda s, x, y: (tx + s * (x - fx), tb + s * (y - fb))

    def at(s):
        (a0, b0), (a1, b1) = mp(s, X0 + gx0 / kx, Y0 + gy0 / ky), mp(s, X0 + gx1 / kx, Y0 + gy1 / ky)
        return _ratio(dict(got, box=[(a0 - X0) * kx, (b0 - Y0) * ky, (a1 - X0) * kx, (b1 - Y0) * ky]), t, person, cal, box, k, clipped, H, eh)
    lo, hi = 0.05, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if at(mid)[0] < 1.0: lo = mid
        else: hi = mid
    s = (lo + hi) / 2; r1, fig = at(s); shift = float(np.hypot(tx - fx, tb - fb)); up = min(FIT_UP, max(FIT_S[1], min(kx, ky))); prod = s / min(kx, ky)
    f = {"scale": round(s, 4), "shift_px": round(shift, 1), "move": [round(tx - fx, 1), round(tb - fb, 1)], "ratio_before": round(r0, 3), "e_before": round(e0, 3), "ratio_after": round(r1, 3), "figure": fig, "_a": (fx, fb), "_b": (tx, tb), "drawn_x": round(prod, 3)}
    inside = fig[0] >= box[0] - 1 and fig[1] >= box[1] - 1 and fig[2] <= box[2] + 1 and fig[3] <= box[3] + 1      # the fitted figure stays inside the cut it was drawn in
    why = (f"it needs x{s:.2f} and the fit may scale only {FIT_S[0]:.2f} to {up:.2f} here (larger than the edit drew it beyond x{min(kx, ky):.2f})" if not FIT_S[0] <= s <= up else
           f"its feet would move {shift:.0f} px, more than {FIT_SHIFT} x its target height or half its cut ({max(FIT_SHIFT * t['span'], 0.5 * max(box[2] - box[0], box[3] - box[1])):.0f} px)" if shift > max(FIT_SHIFT * t["span"], 0.5 * max(box[2] - box[0], box[3] - box[1])) else
           f"fitted it would reach outside its cut ({fig} against {list(box)})" if not inside else "")
    return dict(f, ok=not why, why=why)


def ring_light(room, mask, taken, view=None):
    """The plate's light round a figure (18 Nov 2026): luminance of the room with nobody in it, in a ring
    RING figure-heights wide round the figure's mask (picture px), other people's pixels grown by RING_OTHERS_PX and
    pixels over RING_HOT (lamps, sky) left out. view: (x0, y0, w, h), the part of `room` the still shows (a closer
    "frame"): the ring is what is seen round the figure; on the whole enlarged plate B04_TURN's ring reached the dark
    room outside the frame (75th percentile 28 against 64 inside it). -> {"p50", "p75", "cap", "ring_px"} or None"""
    ys = np.nonzero(mask)[0]
    if len(ys) < 50: return None
    d = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5); L = cv2.cvtColor(room, cv2.COLOR_BGR2GRAY)
    ring = (d > 0) & (d <= RING * (ys.max() - ys.min() + 1)) & (L <= RING_HOT)
    if view is not None: win = np.zeros(ring.shape, bool); win[view[1]:view[1] + view[3], view[0]:view[0] + view[2]] = True; ring &= win
    if taken is not None and taken.any(): ring &= cv2.dilate(taken, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_OTHERS_PX + 1,) * 2)) == 0
    if ring.sum() < 200: return None
    p50, p75 = [float(np.percentile(L[ring], q)) for q in (50, 75)]
    return {"p50": round(p50, 1), "p75": round(p75, 1), "cap": CAP_K * (p50 + p75) / 2 + CAP_ADD, "ring_px": int(ring.sum())}


class ReplayError(Exception):
    """A replayed staging (build(replay=...)) met a picture to edit that the earlier staging never sent."""


def _edit(scene, sent, pic, refs, prompt, out, size, replay=None):
    """The picture `pic` written to `sent` and edited into `out` (refs: what goes to the edit, `sent` first). With replay
    (the _work folder of an earlier staging) the answer kept there is used instead, when that staging sent this very
    picture; an edit that failed then fails now. -> None; ReplayError when the picture was never sent"""
    if replay is None:
        cv2.imwrite(str(sent), pic); imagegen_edit(scene, refs, prompt, out, size); return
    old_in, old_out = pathlib.Path(replay) / sent.name, pathlib.Path(replay) / out.name; prev = cv2.imread(str(old_in)) if old_in.exists() else None
    if prev is None: raise ReplayError(f"replay: {old_in} was never sent: the still cannot be rebuilt without the image model")
    d = int(np.abs(prev.astype(np.int16) - pic.astype(np.int16)).max()) if prev.shape == pic.shape else None
    if d is None or d > 0: raise ReplayError(f"replay: the picture sent as {sent.name} differs from the one sent then ({'size ' + str(prev.shape[:2]) + ' against ' + str(pic.shape[:2]) if d is None else f'up to {d} grey levels'}): the still cannot be rebuilt without the image model")
    cv2.imwrite(str(sent), pic)
    if not old_out.exists(): raise RuntimeError("the edit failed then")      # as the earlier staging: the try is counted as a failed edit
    import shutil; shutil.copyfile(old_out, out)


def imagegen_edit(scene, refs, prompt, out, size):
    from . import imagegen
    imagegen.edit(refs, prompt, out, size=size, log=lambda *_: None, model=scene.bible.edit_model)


def draw_person(scene, base, person, cal, light, style, work, log=print, tries=4, others=False, taken=None, ground="floor", place="room", room=None, cast=(), view=None, drawn=(), replay=None):
    """One person drawn into the picture `base` (BGR: the plate at film size, or for a closer "frame" the whole plate
    enlarged so that the frame is film size, see canvas()). person["at"] and cal are the plate's (shares of base).
    taken: uint8 mask of base's size of the people already drawn. ground, place: the words for the place (words_for).
    Everything sized from the calibration is read at the ground row below the feet (target()["ground_y"]: "at" itself
    unless the person has a "level_m"). -> (new picture, record, the new person's mask at
    base's size); every pixel place in the record is in base's pixels. record["ok"] is False when no try came inside
    LIMIT (the picture is then returned unchanged). room: `base` with nobody in it (what a person drawn alone is drawn
    on, and what the brightness of a figure is read against); cast: [(char, costume)] of everyone in the still (the
    clothes check); view: (x0, y0, w, h) of `base` that the still shows (ring_light); drawn: [(char, target box)] of
    the people already in `base` (alone by default unless this target overlaps one by more than CLOSE). Each try's record says what was sent (prompt, cut, alone) and what came back (room_kept, clothes,
    size_x, e, fit) and why it was kept or thrown away ("why")."""
    from . import imagegen, facefix as ff, faces, scale
    b = scene.bible; H, W = base.shape[:2]; cid = person["char"]; plan = scale.load_plan(scene.P) or {}; c = b.chars[cid]
    h = scale.height_of(plan, cid) or float(person.get("height_m") or 1.65); cos = costume_of(scene, person)
    t = target(person, cal, h, W, H, ipd_m=scale.ipd_for(b, plan, cid, cos, h))      # the face size the character's own master has: it feeds the two-people check and _face_of
    back = person.get("facing", "camera").startswith("away"); ref = b.M / cid / f"body_{cos}{'_back' if back else ''}.png"
    # An animal is mostly seen side-on (18 Nov 2026): facing left, right or in profile it is drawn from its side master
    # (which faces the left of the picture); facing to the right the reference is that master mirrored left to right
    # (cv2.flip about the vertical axis, written to the work folder), and the prompt says the direction in words anyway.
    animal = b.kind(cid) == "animal"; reads = b.reads_face(cid, cos); fc = person.get("facing", "camera"); side = animal and fc in ("profile_left", "profile_right", "left", "right"); mirrored = False
    if side and (b.M / cid / f"body_{cos}_side.png").exists():
        ref = b.M / cid / f"body_{cos}_side.png"
        if fc in ("profile_right", "right"): mp_ = work / f"{cid}.body_{cos}_side.mirrored.png"; cv2.imwrite(str(mp_), cv2.flip(cv2.imread(str(ref)), 1)); ref = mp_; mirrored = True
    want_v = "side" if side else "back" if back else "front"      # the view this person is drawn from; a missing one is replaced by the nearest that exists, and that is SAID (18 Nov 2026, round 3: a profile dog was drawn from the front master silently)
    if not ref.exists(): ref = b.M / cid / f"body_{cos}.png"
    if not ref.exists(): ref = b.M / cid / f"costume_{cos}.png" if cos and (b.M / cid / f"costume_{cos}.png").exists() else b.seed(cid)
    got_v = "side" if ref.name.startswith(f"body_{cos}_side") or ref.name.startswith(f"{cid}.body_{cos}_side") else "back" if ref.name == f"body_{cos}_back.png" else "front" if ref.name == f"body_{cos}.png" else "costume" if ref.name.startswith("costume_") else "seed"
    fallback = None if got_v == want_v else f"no {want_v} master, the {got_v} master was used" if got_v in ("front", "back", "side") else f"no {want_v} master, the {'costume master' if got_v == 'costume' else 'seed picture'} was used"
    rec = {"char": cid, "posture": t["posture"], "target": {k: round(float(t[k]), 1) for k in ("top", "bottom", "cx", "span", "width")}, "tries": [], "ok": False, "ref": ref.name, **({"ref_mirrored": True} if mirrored else {}), **({"ref_fallback": fallback} if fallback else {})}
    hidp = b.hides_person_face(cid, cos)      # a person whose face is hidden in this costume: the one place the face network looks at them, for a face showing (18 Nov 2026)
    if person["at"][1] > 1.0: rec["measured_by"] = "the head's height above the bottom edge"      # the feet are below the plate itself: nothing shows where they are (see _ratio)
    scale_k = 1.0; best = None; taken = taken if taken is not None else np.zeros((H, W), np.uint8); room = base if room is None else room
    # Clothes (18 Nov 2026, FOREST_TWO): the boy drawn second wore the woman's mustard kurta and white leggings, already in
    # the cut, on two of three tries, and nothing checked. Every other person of the still is a reference his clothes
    # must NOT be nearer to than his own master's. A single-person still has nothing to compare with. Measured on all 43
    # saved figures of Flat 1104 and the lab: every correct one nearer its own (margin at least 0.06, B02 at night from
    # behind), the two copied tries nearer NAINA's (0.59 / 0.85, 0.44 / 0.81). The bands are averaged, so half a costume
    # copied passes: the rebuilt FOREST_TWO boy in his own T-shirt and NAINA's mustard for his navy shorts read own 0.55,
    # NAINA 0.81 (legs alone 0.69 / 0.66; but legs alone also put his own navy shorts nearer KABIR's trousers, A03 / A04).
    mates = [(o, oc) for o, oc in cast if o != cid]; sig_own = ref_clothes(body_ref(b, cid, cos, back, side)) if mates else None
    sig_mates = {o: ref_clothes(body_ref(b, o, oc, back)) for o, oc in mates} if sig_own is not None else {}
    sig_mates = {o: s_ for o, s_ in sig_mates.items() if s_ is not None}
    if mates and not sig_mates: rec["clothes_check"] = "no full-length master cut-out of " + (cid if sig_own is None else "the others") + ": not checked"
    closest = max(((overlap_share(target_box(t), b_), o) for o, b_ in drawn), default=(0.0, None))
    alone = bool(others and closest[0] <= CLOSE); sent = []; seated = t["posture"] == "sitting"; fittable = t["posture"] in GROUNDED; gate = SIT_GATE if seated else GATE
    alone_why = ("" if not others else f"alone: nobody already drawn is close (largest overlap of the target boxes {closest[0]:.0%}" + (f", {closest[1]})" if closest[1] else ")") if alone
                 else f"with the people already drawn: its target box overlaps {closest[1]}'s by {closest[0]:.0%} (over {CLOSE:.0%})")
    rec["drawn_with_others"] = bool(others and not alone); rec["alone_why"] = alone_why
    for n in range(tries):
        box, clipped = _crop_for(t, W, H, scale_k); X0, Y0, X1, Y1 = box; cw, ch = X1 - X0, Y1 - Y0
        if cw < 48 or ch < 48: rec["problem"] = f"{cid} would be too small or outside the picture here"; break
        if any(a_ == alone and same_cut(b_, box) for b_, a_ in sent):      # the edit is deterministic: the same cut is the same picture again (STREET_TWO, FOREST_TWO: four tries, one picture), and one a few px off nearly so (FOREST_SIT: 2 px)
            rec["tries"].append({"n": n, "crop": box, "alone": alone, "not_sent": True, "why": f"the same cut as an earlier try (within {SAME_CUT_PX} px on every edge): the edit would return the same picture"}); log(f"[stage] {cid} try {n}: the same cut as an earlier try, not sent again"); break
        sent.append((list(box), alone))
        # Alone: after a try in someone else's clothes the edit gets the cut of the room with NOBODY in it, and the
        # prompt does not ask to keep the people already there; the figure is laid in as always (far ones first).
        ew, eh = _size(cw, ch); before = cv2.resize((room if alone else base)[Y0:Y1, X0:X1], (ew, eh), interpolation=cv2.INTER_LANCZOS4); kx, ky = ew / cw, eh / ch
        bp = work / f"{cid}.try{n}.in.png"; ap = work / f"{cid}.try{n}.out.png"
        cut = _cut_words(t, cal, H, c["pos"]); pr = prompt_for(b, dict(person, holds=None), t, cut, light, style, 2, others and not alone, ground, place, costume=cos) + ("" if n < 2 else " Natural, unretouched photograph." if animal else " Natural unretouched skin.")
        q = {"n": n, "crop": box, "alone": alone, **({"alone_why": alone_why} if alone_why else {}), "prompt": pr}; rec["tries"].append(q)
        try: _edit(scene, bp, before, [bp, ref], pr, ap, f"{ew}x{eh}", replay)
        except ReplayError: raise
        except Exception as e:
            q.update(error=str(e)[:160], why="the edit failed"); sent.pop(); continue      # nothing came back: the same cut may be sent again
        after = cv2.resize(cv2.imread(str(ap)), (ew, eh)); tin = [(t["cx"] - t["width"] / 2 - X0) * kx, (t["top"] - Y0) * ky, (t["cx"] + t["width"] / 2 - X0) * kx, (t["bottom"] - Y0) * ky]
        tk = cv2.resize(taken[Y0:Y1, X0:X1], (ew, eh), interpolation=cv2.INTER_NEAREST); tkm = np.zeros_like(tk) if alone else tk      # alone: nobody else is in this cut
        got = measure(before, after, tin, tkm, whole=seated)
        if got is None:
            q.update(found=False, why="nobody new was found in the edit"); log(f"[stage] {cid} try {n}: nobody new found in the edit"); continue
        q["room_kept"] = round(got.get("room_kept", 1.0), 2)
        if got.get("room_kept", 1.0) < ROOM_KEPT:      # a person in a room that is not this room cannot be laid onto this room
            q["why"] = f"the edit painted a new room instead of adding to this one (room kept {got['room_kept']:.2f})"; log(f"[stage] {cid} try {n}: the edit painted a new room instead of adding to this one (room kept {got['room_kept']:.2f}): thrown away, the next cut is wider")
            # S3: the next cut is LARGER (each edge outward, the side x1.5 about the target), up to where the fit would
            # still keep the figure at GROW_MIN_FIT or more; a cut that cannot grow is the end
            g_ = grown(t, W, scale_k)
            if g_ is None: q["why"] += ": the cut cannot grow further"; break
            scale_k = g_; continue
        if hidp:      # her face is hidden in this costume: a face on the new figure (detection 0.6, at least 12 px in the cut) means the edit uncovered it (18 Nov 2026)
            try:
                gx0, gy0, gx1, gy1 = got["box"]
                shown = [d for d in ff.detect_kps(after) if d.get("det", 1.0) >= 0.6 and d["box"][2] - d["box"][0] >= 12 and gx0 <= (d["kps"][0][0] + d["kps"][1][0]) / 2 <= gx1 and gy0 <= (d["kps"][0][1] + d["kps"][1][1]) / 2 <= gy1
                         and tkm[int(min(eh - 1, max(0, (d["kps"][0][1] + d["kps"][1][1]) / 2))), int(min(ew - 1, max(0, (d["kps"][0][0] + d["kps"][1][0]) / 2)))] == 0]
            except Exception as e_: shown = None; q["face_check"] = f"not run ({type(e_).__name__}: {e_})"; rec["face_check"] = "the face network did not run: whether the face is showing is checked by eye"
            if shown:
                q.update(face_showing=True, why=f"{c['pos']} face is showing: it is hidden in this costume"); log(f"[stage] {cid} try {n}: {q['why']}: thrown away"); scale_k *= 0.94; continue
        try:      # one person was asked for: two faces in the new figure means the edit drew two. Not for someone with no readable face (18 Nov 2026): the face network is not asked
            if not reads: raise LookupError("no readable face")
            gx0, gy0, gx1, gy1 = got["box"]; mx_, my_ = 0.06 * (gx1 - gx0), 0.06 * (gy1 - gy0); want_f = t["ipd_px"] * ky
            twice = [d for d in ff.detect_kps(after) if gx0 - mx_ <= (d["kps"][0][0] + d["kps"][1][0]) / 2 <= gx1 + mx_ and gy0 - my_ <= (d["kps"][0][1] + d["kps"][1][1]) / 2 <= gy1 + my_
                     and tkm[int(min(eh - 1, max(0, (d["kps"][0][1] + d["kps"][1][1]) / 2))), int(min(ew - 1, max(0, (d["kps"][0][0] + d["kps"][1][0]) / 2)))] == 0 and ff.face_size(d) >= 0.45 * want_f]
        except Exception: twice = []
        if t["posture"] == "standing" and not animal and (got["box"][2] - got["box"][0]) > 0.66 * (got["box"][3] - got["box"][1]) and not (clipped["bottom"] and t["bottom"] > H):      # two boys from behind stood in one accepted try
            q.update(too_wide=True, why="the figure is too wide for one standing person (two people, or something attached)"); log(f"[stage] {cid} try {n}: the figure is too wide for one standing person (two people, or something attached): thrown away"); scale_k *= 0.94; continue
        if len(twice) >= 2:
            q.update(two_people=True, why="the edit drew two people where one was asked for"); log(f"[stage] {cid} try {n}: the edit drew two people where one was asked for: thrown away"); scale_k *= 0.94; continue
        ratio, figbox = _ratio(got, t, person, cal, box, (kx, ky), clipped, H, eh)
        e = (Y0 + got["box"][3] / ky - t["bottom"]) / max(1.0, t["span"]); in_band = BAND[0] <= e <= BAND[1]; in_gate = gate[0] <= ratio <= gate[1]
        dx = (figbox[0] + figbox[2]) / 2 - t["cx"]; across = abs(dx) <= SIT_X * t["width"]      # a sitter: where the figure is across, not its lowest row
        cut_off = clipped["bottom"] and (t["bottom"] > H or got["box"][3] >= eh - 4)      # the plate's own bottom edge cuts the figure: its lowest row says nothing, today's logic
        q.update(size=f"{ew}x{eh}", figure=figbox, size_x=round(ratio, 3), e=round(e, 3))
        if sig_mates:
            fs = clothes_sig(after, got["mask"]); d_own = clothes_dist(fs, sig_own); d_m = {o: clothes_dist(fs, s_) for o, s_ in sig_mates.items()}
            q["clothes"] = {cid: None if d_own is None else round(d_own, 3), **{o: None if v is None else round(v, 3) for o, v in d_m.items()}}
            near = min(((v, o) for o, v in d_m.items() if v is not None), default=None)
            if d_own is not None and near is not None and near[0] < d_own:
                q["why"] = f"{c['subj']} wears {near[1]}'s clothes, not {c['pos']} own (clothes distance {near[0]:.2f} to {near[1]}'s master against {d_own:.2f} to {c['pos']} own): the next try draws {_obj(c['subj'])} alone"
                log(f"[stage] {cid} try {n}: figure x{ratio:.2f}, but in {near[1]}'s clothes ({near[0]:.2f} against own {d_own:.2f}): thrown away, the next try is drawn alone"); alone = True; alone_why = f"alone: try {n} was in {near[1]}'s clothes"
                if not in_gate: scale_k *= float(np.clip(1.0 / ratio, 0.6, 1.7))
                continue
        if seated:      # a sitter (18 Nov 2026): sized by the head, placed across, never fitted
            if not across:
                q["why"] = f"not seated where \"at\" says ({abs(dx):.0f} px to the {'right' if dx > 0 else 'left'})"; log(f"[stage] {cid} try {n}: {q['why']}: thrown away")
                scale_k *= float(np.clip(1.0 / ratio, 0.6, 1.7)); continue
            if in_gate:
                q["why"] = f"accepted: the head's height over \"at\" is inside {gate[0]} to {gate[1]} and the figure is where \"at\" says across"; log(f"[stage] {cid} try {n}: figure x{ratio:.2f} the size the room demands (accepted)")
                best = (ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox, None); break
            q["why"] = f"x{ratio:.2f}: outside {gate[0]} to {gate[1]}"; log(f"[stage] {cid} try {n}: figure x{ratio:.2f} the size the room demands")
            if best is None or abs(np.log(ratio)) < abs(np.log(best[0])): best = (ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox, None)
            scale_k *= float(np.clip(1.0 / ratio, 0.6, 1.7)); continue
        if in_gate and (in_band or not (fittable and not cut_off)):      # as before 18 Nov 2026, to the byte
            q["why"] = "accepted: the size is inside the gate" + (f" and the feet where \"at\" puts them (e {e:+.2f})" if not cut_off else ""); log(f"[stage] {cid} try {n}: figure x{ratio:.2f} the size the room demands (accepted)")
            best = (ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox, None); break
        log(f"[stage] {cid} try {n}: figure x{ratio:.2f} the size the room demands, feet {e:+.2f} of its height from \"at\"")
        if fittable and not cut_off:
            f = _fit(got, t, person, cal, box, (kx, ky), clipped, H, eh); q["fit"] = {k_: f[k_] for k_ in ("scale", "shift_px", "ratio_before", "e_before", "ratio_after", "drawn_x")}
            if f["ok"]:
                q["why"] = f"fitted: x{ratio:.2f} with the feet {e:+.2f} of its height from \"at\", scaled x{f['scale']:.2f} and moved {f['shift_px']:.0f} px"; log(f"[stage] {cid} try {n}: fitted, scale {f['scale']:.3f}, feet moved {f['shift_px']:.0f} px, size x{f['ratio_after']:.2f} (accepted)")
                best = (f["ratio_after"], before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, f["figure"], f); break
            q["why"] = f"x{ratio:.2f} with the feet {e:+.2f} of its height from \"at\", and no fit: {f['why']}"; log(f"[stage] {cid} try {n}: no fit ({f['why']})")
        else: q["why"] = f"x{ratio:.2f}: outside {GATE[0]} to {GATE[1]}"
        if (in_band or cut_off or not fittable) and (best is None or abs(np.log(ratio)) < abs(np.log(best[0]))): best = (ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox, None)      # a figure drawn away from "at" is never kept as the best of the tries
        scale_k *= float(np.clip(1.0 / ratio, 0.6, 1.7))      # too large by x: a crop larger by x makes the same drawing that much smaller in the room
    if best is None or not LIMIT[0] <= best[0] <= LIMIT[1]:
        small = max(t["span"] / 0.86, t["width"] / 0.8) < MIN_SIDE * W / cfg.W; nsent = sum(1 for q in rec["tries"] if not q.get("not_sent"))
        nface = sum(1 for q in rec["tries"] if q.get("face_showing"))      # 18 Nov 2026, HALL_GHOST: four good drawings, each with her face showing, were reported as "was not drawn by the edit". Facing the camera her face showed in 8 tries of 8 (hidden words; head bowed); from behind she was accepted on the first try
        rec["problem"] = rec.get("problem") or ((f"{cid}: {c['pos']} face showed in {nface} of {nsent} tries although it is hidden in this costume (the picture model draws a face on anyone who faces the camera, whatever the words say, a bowed head included: stage {_obj(c['subj'])} from behind with \"facing\": \"away\")" if nface and not best else f"{cid} could not be drawn at the right size in {nsent} tries (best x{best[0]:.2f})" if best else f"no try of {cid} could be kept ({nsent} sent)" if any("size_x" in q for q in rec["tries"]) else f"{cid} was not drawn by the edit in {nsent} tries")
                                                 + (f": at about {t['span']:.0f} px tall {c['subj']} is too small in this picture to be drawn in place. Stage {_obj(c['subj'])} nearer the camera or use a closer \"frame\"" if small else ""))
        rec["problem"] += ". " + "; ".join(f"try {q['n']}: {q.get('why', '?')}" for q in rec["tries"])
        if seated and any(q.get("why", "").startswith("not seated") for q in rec["tries"]):
            rec["problem"] += f". Put \"at\" at the floor point under the front of the seat {c['subj']} sits on, and look at the --dry guide"
        return base, rec, None
    ratio, before, after, got, box, (kx, ky), n, clipped, (ew, eh), tk, figbox, fit = best; X0, Y0, X1, Y1 = box
    # ---- the thing in their hands. Its own master picture, cut out, is laid on the person at its real size and in the
    # light the person stands in: described in words a 35 cm doll came out 60 cm three times, and with its master as a
    # second picture (or its description in the prompt) the doll's plaits grew on the boy.
    prop_cut = None
    if person.get("holds"):
        pid = person["holds"]; pspec = b.spec["props"][pid]; desc = pspec.get("desc", "the " + pid.lower()); pname = pspec.get("name", "the " + pid.lower().replace("_", " ")); where = person.get("holds_at", "chest")
        size_m = float(pspec.get("size_m") or 0.26 * h); px_per_m = cal.ppm(t["ground_y"]) * H * ky; ys, xs = np.nonzero(got["mask"]); y0f, y1f = int(ys.min()), int(ys.max()); hf = y1f - y0f + 1; done = None
        try: fd = _face_of(ff.detect_kps(after), got["box"], t["ipd_px"] * ky) if reads else None      # no readable face: the hands zone from the figure's proportions (18 Nov 2026)
        except Exception: fd = None
        ztop = int(fd["box"][3] + 0.35 * (fd["box"][3] - fd["box"][1])) if fd is not None else int(y0f + 0.24 * hf); zbot = int(y0f + 0.86 * hf)
        zone = np.zeros(after.shape[:2], np.float32); zone[ztop:zbot] = 1.0; zone = cv2.GaussianBlur(zone, (0, 0), max(4.0, 0.025 * hf))      # only hands and trunk may change: the head, the hair and the feet stay the accepted drawing
        pm = cv2.imread(str(b.prop(pid))); pa = compose.matte(pm)
        if pa is None or not (pa > 0.5).any():
            rec["holds"] = {"prop": pid, "ok": False}; rec["prop_problem"] = f"{cid}: the {pid.lower()} could not be cut out of its master picture"
        else:
            pys, pxs = np.nonzero(pa > 0.5); px0, px1, py0, py1 = pxs.min(), pxs.max() + 1, pys.min(), pys.max() + 1; kk = size_m * px_per_m / max(py1 - py0, px1 - px0)
            cut = cv2.resize(pm[py0:py1, px0:px1], None, fx=kk, fy=kk, interpolation=cv2.INTER_AREA).astype(np.float32); ca = np.clip((cv2.resize(pa[py0:py1, px0:px1], (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_AREA) - 0.3) / 0.5, 0, 1); ph_, pw_ = cut.shape[:2]
            # the light of the room, read off the person: how the drawn figure differs from their studio-lit master, per colour
            gn = np.full(3, 0.6, np.float32)
            try:
                bm = b.body(cid, cos, back); mm = cv2.imread(str(bm), cv2.IMREAD_UNCHANGED) if bm else None
                if mm is not None and mm.shape[2] == 4: gn = np.array([float(np.clip((np.median(after[..., c_][got["mask"] > 0]) + 2.0) / (np.median(mm[..., c_][mm[..., 3] > 128]) + 2.0), 0.03, 1.5)) for c_ in range(3)], np.float32)
            except Exception: pass
            lit = np.clip(cut * gn, 0, 255)

            def lay(k):
                """The prop laid onto the picture. -> (picture, its box)"""
                if where in ("side", "left", "right"):      # hanging from one hand beside the body: the hand is about half way down a standing figure
                    ty = int(y0f + (0.48 + 0.02 * k) * hf); rows_ = (ys >= ty) & (ys <= ty + max(4, ph_ // 3)); bx0, bx1 = (int(xs[rows_].min()), int(xs[rows_].max())) if rows_.any() else (int(got["box"][0]), int(got["box"][2]))
                    tx = int(bx0 - 0.68 * pw_) if where == "left" else int(bx1 - 0.32 * pw_)
                else:
                    fx_ = xs[(ys >= ztop) & (ys <= zbot)]; ty = int(min(ztop + (0.02 + 0.05 * k) * hf, y0f + 0.62 * hf - ph_)); tx = int((np.median(fx_) if len(fx_) else (got["box"][0] + got["box"][2]) / 2) - pw_ / 2)
                ty = max(0, min(ty, after.shape[0] - ph_)); tx = max(0, min(tx, after.shape[1] - pw_)); pic = after.copy().astype(np.float32)
                pic[ty:ty + ph_, tx:tx + pw_] = pic[ty:ty + ph_, tx:tx + pw_] * (1 - ca[..., None]) + lit * ca[..., None]; return pic, (tx, ty)

            if where in ("side", "left", "right"):
                # Beside the body nothing has to be drawn at all: the prop goes BEHIND the person, whose own hand and hip
                # stay in front of it. No edit touches it, so it is the master's prop in every shot.
                pic, (tx, ty) = lay(0); pa_ = np.clip(got["soft"], 0, 1)[..., None]; mix = np.clip(pic * (1 - pa_) + after.astype(np.float32) * pa_, 0, 255).astype(np.uint8)
                full = np.zeros(after.shape[:2], np.float32); full[ty:ty + ph_, tx:tx + pw_] = ca; got = dict(got, mask=cv2.bitwise_or(got["mask"], (full > 0.5).astype(np.uint8)), soft=np.maximum(got["soft"], full))
                after = mix; rec["holds"] = {"prop": pid, "ok": True, "how": "laid behind the hand, no edit"}; rec["prop_tries"] = [{"n": 0, "prop_m": round(size_m, 2), "kept": 1.0}]
                prop_cut = (full > 0.5) & (pa_[..., 0] < 0.5)      # where the prop shows (not behind the hand): the prop check follows it through takes (consistency.props)
                log(f"[stage] {cid}: {pid.lower()} at {c['pos']} side, {size_m:.2f} m, as its master (no edit)")
            else:
                pp_in = work / f"{cid}.prop.in.png"; cv2.imwrite(str(pp_in), after)
                for k in range(3):
                    pic, (tx, ty) = lay(k); hint = np.clip(pic, 0, 255).astype(np.uint8); src_p = work / f"{cid}.prop{k}.in.png"; pp_out = work / f"{cid}.prop{k}.out.png"
                    # Only the picture with the prop already on it goes to the edit, and the prop is called by its plain name.
                    pr = (f"{c['who'].capitalize()} holds {pname} that is in front of {c['pos']} chest with both hands. Draw only {c['pos']} hands and forearms round {pname} so that {c['subj']} really holds it against {c['pos']} body. "
                          f"Keep {pname} exactly as it is: the same place, the same size, the same look. Change nothing else: the same {c['who'].replace('the ', '')}, the same face, the same hair, the same clothes, in the same place at the same size, the same room and the same light. {style}")
                    try: _edit(scene, src_p, hint, [src_p], pr, pp_out, f"{ew}x{eh}", replay)
                    except ReplayError: raise
                    except Exception as e:
                        rec.setdefault("prop_tries", []).append({"n": k, "error": str(e)[:160]}); continue
                    a2 = cv2.resize(cv2.imread(str(pp_out)), (ew, eh)); a2 = np.clip(a2.astype(np.float32) * _gain(after, a2, (cv2.dilate(got["mask"], np.ones((41, 41), np.uint8)) == 0).astype(np.uint8)), 0, 255).astype(np.uint8)
                    # is the prop still the prop that was laid on? Its pattern, not its brightness (the edit may relight it): correlation of the two inside its outline
                    solid_ = ca > 0.6; ga = cv2.GaussianBlur(cv2.cvtColor(a2, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)[ty:ty + ph_, tx:tx + pw_][solid_]; gh = cv2.GaussianBlur(cv2.cvtColor(hint, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)[ty:ty + ph_, tx:tx + pw_][solid_]
                    kept = float(np.corrcoef(ga, gh)[0, 1]) if len(ga) > 50 and ga.std() > 1 and gh.std() > 1 else 0.0
                    d = cv2.GaussianBlur(np.abs(a2.astype(np.float32) - after.astype(np.float32)).mean(2), (0, 0), 2) * zone * cv2.dilate(got["mask"], np.ones((31, 31), np.uint8)); ch = d > 18; m_ = int(0.2 * max(pw_, ph_))
                    ch[max(0, ty - m_):ty + ph_ + m_, max(0, tx - m_):tx + pw_ + m_] = False; spill = float(ch.sum() / max(1, solid_.sum()))      # what changed beyond the prop's own place: hands and forearms may, a second prop may not
                    mix = (after.astype(np.float32) * (1 - zone[..., None]) + a2.astype(np.float32) * zone[..., None]).astype(np.uint8)
                    try: stays = measure(before, mix, got["box"], tk)
                    except Exception: stays = None
                    r2 = _ratio(stays, t, person, cal, box, (kx, ky), clipped, H, eh) if stays else None
                    rec.setdefault("prop_tries", []).append({"n": k, "size_x": round(r2[0], 3) if r2 else None, "prop_m": round(size_m, 2), "kept": round(kept, 2), "spill": round(spill, 2)})
                    log((f"[stage] {cid}: {pid.lower()} try {k}: {size_m:.2f} m, its pattern kept {kept:.2f}, {spill:.1f}x its area changed around it, the figure x{r2[0]:.2f}") if r2 else f"[stage] {cid}: {pid.lower()} try {k}: the figure was lost")
                    if r2 is not None and GATE[0] - 0.03 <= (r2[0] / fit["ratio_before"] if fit else r2[0]) <= GATE[1] + 0.03 and kept >= 0.5 and spill <= 2.5:      # a fitted figure: its size must not change through the hands edit, read against its size before the fit
                        if fit:      # and the fit is made again on the figure with the prop
                            f2 = _fit(stays, t, person, cal, box, (kx, ky), clipped, H, eh); rec["prop_tries"][-1]["refit"] = f2["why"] or round(f2["scale"], 3)
                            if not f2["ok"]: continue
                            done = (mix, stays, (f2["ratio_after"], f2["figure"]), f2); break
                        done = (mix, stays, r2, None); break
                rec["holds"] = {"prop": pid, "ok": done is not None}
                if done is not None: prop_cut = np.zeros(after.shape[:2], bool); prop_cut[ty:ty + ph_, tx:tx + pw_] = ca > 0.5
                if done is not None: after, got, (ratio, figbox), fit = done[0], done[1], done[2], done[3]
                else: rec["prop_problem"] = f"{cid}: the {pid.lower()} could not be put in {c['pos']} hands as it is without changing {c['pos']} own size ({len(rec.get('prop_tries', []))} tries)"
    fig = got["mask"]; want_ipd = t["ipd_px"] * ky; swapped = False      # want_ipd: the character's own face size (scale.ipd_for), as the layout record and the two-people check use it
    if not reads: rec["face"] = "no readable face in this costume: not locked, not scored"      # 18 Nov 2026: the face network is not asked
    elif not back:      # the master face, and how like the master it is, measured here where the face is large
        try:
            g = b.gallery(); f = _face_of(ff.detect_kps(after), got["box"], want_ipd)
            if f is not None and cid in g.mean:
                # Detail carried over from the drawn face brings the drawn face's features back with it (measured on this
                # scene: 0.68 without, 0.40 with 0.8). The swap is 256 px, so a face under about 200 px needs none.
                # Which swap: every candidate (hyperswap from the gallery mean and from the front master view, inswapper
                # from both when the face is under 110 px wide in the finished still) is tried, and the one the
                # independent scorer rates highest is kept (facefix.lock_face; 18 Nov 2026, the child ISHAAN in A02: 0.45
                # from the gallery mean, 0.87 with inswapper). face_px is the face's width in the still, not in the cut.
                detail = 0.0 if (f["box"][2] - f["box"][0]) <= 200 else 0.35
                after, lk = ff.lock_face(after, f, cid, g, b, (f["box"][2] - f["box"][0]) / ky, detail, 40.0); swapped = lk["model"] is not None; rec["face_lock"] = lk
                f2 = _face_of(ff.detect_kps(after), got["box"], want_ipd)
                if f2 is not None:
                    k_ = f2["kps"]; ipd_ = float(np.linalg.norm(k_[1] - k_[0])) + 1e-6; rec["identity"] = round(float(g.sim(f2["emb"], cid)), 3); rec["face_px_in_crop"] = round(float(f2["box"][2] - f2["box"][0]))
                    rec["yaw"] = round(float((k_[2][0] - (k_[0][0] + k_[1][0]) / 2) / ipd_), 2); rec["face_readable"] = bool(abs(rec["yaw"]) <= scene.T["yaw_max"])
                    others = {o: round(float(g.sim(f2["emb"], o)), 3) for o in g.mean if o != cid}; rec["next_best"] = max(others.values()) if others else None
        except Exception as e: rec["face_note"] = f"face not locked ({type(e).__name__}: {e})"
    toned = tone_back(before, after, cv2.bitwise_or(fig, tk)); cw, ch = X1 - X0, Y1 - Y0
    mask = np.zeros((H, W), np.uint8)
    if fit is None: mask[Y0:Y1, X0:X1] = (cv2.resize(fig, (cw, ch), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    else:      # the fit: everything of the figure is scaled about its feet and moved, together, in ONE resampling from the edit's own picture to its size in the plate (by area), then laid at a whole pixel (<= 0.5 px off, no second interpolation)
        s_ = fit["scale"]; (ax, ay), (bx, by) = fit["_a"], fit["_b"]; sw, sh_h = max(1, int(round(cw * s_))), max(1, int(round(ch * s_))); sx, sy = sw / cw, sh_h / ch
        ox, oy = float(np.round(bx + sx * (X0 - ax))), float(np.round(by + sy * (Y0 - ay))); U0, V0, U1, V1 = max(0, int(np.floor(ox))), max(0, int(np.floor(oy))), min(W, int(np.ceil(ox + sw))), min(H, int(np.ceil(oy + sh_h)))
        Mf = np.float32([[1, 0, ox - U0], [0, 1, oy - V0]])
        warp = lambda im_, fill: cv2.warpAffine(cv2.resize(im_, (sw, sh_h), interpolation=cv2.INTER_AREA), Mf, (U1 - U0, V1 - V0), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)      # a whole-pixel shift: a copy
        mask[V0:V1, U0:U1] = (warp(fig.astype(np.float32), 0) > 1e-3).astype(np.uint8)
    if prop_cut is not None:      # the prop in the plate, the way the figure was laid (19 Nov 2026): kept beside the work files, cut to the still's frame by build()
        pm_ = np.zeros((H, W), np.uint8)
        if fit is None: pm_[Y0:Y1, X0:X1] = (cv2.resize(prop_cut.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        else: pm_[V0:V1, U0:U1] = (warp(prop_cut.astype(np.float32), 0) > 0.5).astype(np.uint8)
        cv2.imwrite(str(work / f"{cid}.prop_mask.png"), pm_ * 255); rec["holds"]["mask"] = f"{cid}.prop_mask.png"
    # In a dark place the edit still draws a well-exposed person: a boy in pale pyjamas glowing at the foot of a bed that
    # moonlight barely reaches. Old rule: nobody is three times as bright as the brightest tenth of the cut round them.
    # New rule (18 Nov 2026): 1.8 x the mean of the 50th and 75th percentile of the PLATE in a ring round the figure,
    # + 12 (ring_light); the lower of the two is applied, so nobody gets brighter than before. "exposure" on the person
    # overrides both. Only the figure is laid onto the plate, so only the figure is changed by this, and the shadow is
    # read from the figure's picture BEFORE it: read after, a figure darkened to 0.55 darkened the floor round the feet
    # by up to 45 percent as if it were a shadow.
    lit = toned; ring = None
    try:
        lum_ = lambda im_: cv2.cvtColor(im_, cv2.COLOR_BGR2GRAY).astype(np.float32); figm = fig > 0; room_ = cv2.dilate(cv2.bitwise_or(fig, tk), np.ones((41, 41), np.uint8)) == 0
        fm_ = float(np.median(lum_(toned)[figm])) if figm.sum() > 0 else None; ex_old = ex_new = None
        if figm.sum() > 200 and room_.sum() > 2000:
            cap_ = 3.0 * float(np.percentile(lum_(before)[room_], 90)) + 12.0; ex_old = min(1.0, cap_ / max(1.0, fm_))
        ring = ring_light(room, mask, taken, view)
        if ring is not None and fm_ is not None: ex_new = min(1.0, ring["cap"] / max(1.0, fm_))
        rec["exposure_rules"] = {"old": None if ex_old is None else round(ex_old, 3), "new": None if ex_new is None else round(ex_new, 3), "figure_median": None if fm_ is None else round(fm_, 1), **({"ring_p50": ring["p50"], "ring_p75": ring["p75"], "cap_new": round(ring["cap"], 1)} if ring else {})}
        ex = float(person["exposure"]) if person.get("exposure") else min([v for v in (ex_old, ex_new) if v is not None], default=1.0)
        if ex < 0.97 or person.get("exposure"):
            lit = np.clip(toned.astype(np.float32) * ex, 0, 255).astype(np.uint8); rec["exposure"] = round(ex, 2)
    except Exception as e: rec["exposure_note"] = f"{type(e).__name__}: {e}"
    alpha = np.maximum(got["soft"], cv2.GaussianBlur(cv2.erode(fig, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)); alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), 1.2), 0, 1)
    mode = shadow_mode(person); sh = shadow_of(before, toned, fig) if mode is not False else np.ones(fig.shape, np.float32)
    if mode is True:      # the shadow is kept where the person touches the room: the floor under the feet (and the seat of a sitter)
        fys = np.nonzero(fig)[0]; feet_row = (t["bottom"] - Y0) * ky if ((clipped["bottom"] and t["bottom"] > H) or t["feet_off"] or t["posture"] == "sitting") else float(fys.max())      # feet below the plate: the band may lie below the cut, and then there is no shadow at all. Feet off: the ground below the seat, lifted by the seat (kept from just above the seat down)
        sh = 1.0 - (1.0 - sh) * contact_band(sh.shape[0], feet_row, cal.ppm(t["ground_y"]) * H * ky, float(person.get("seat_m", 0.45)) if t["posture"] == "sitting" else 0.0)
    edge = np.zeros(fig.shape, np.float32); m_ = max(8, int(0.07 * min(fig.shape))); edge[m_:-m_, m_:-m_] = 1.0; edge = cv2.GaussianBlur(edge, (0, 0), m_ / 2.0); sh = 1.0 - (1.0 - sh) * edge      # no shadow reaches the edge of the cut
    ys, xs = np.nonzero(fig); top_rows = ys <= ys.min() + 0.13 * (ys.max() - ys.min() + 1); head_x = float(X0 + xs[top_rows].mean() / kx)
    out = base.astype(np.float32)
    if fit is None:
        small = cv2.resize(lit, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32); al = cv2.resize(alpha, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]; sh = cv2.resize(sh, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
        free = (1.0 - cv2.resize(np.clip(cv2.GaussianBlur(cv2.dilate(tk, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 8) * 2.0, 0, 1), (cw, ch)))[..., None]      # nobody's shadow is painted over a person who is already there, fading out softly: the hard hole left a pale band 1 px outside them and a dip at 2 px (KABIR's right shoulder in A01: 141 then 126)
        reg_box = [X0, Y0, X1, Y1]
    else:
        small = warp(lit.astype(np.float32), 0); al = warp(alpha, 0)[..., None]; sh = warp(sh.astype(np.float32), 1.0)[..., None]; d_ = max(1, int(round(5 / kx))) | 1
        free = (1.0 - np.clip(cv2.GaussianBlur(cv2.dilate(taken[V0:V1, U0:U1], np.ones((d_, d_), np.uint8)).astype(np.float32), (0, 0), max(0.5, 8 / kx)) * 2.0, 0, 1))[..., None]
        reg_box = [U0, V0, U1, V1]; head_x = bx + s_ * (head_x - ax); rec["fit"] = {k_: fit[k_] for k_ in ("scale", "shift_px", "move", "ratio_before", "e_before", "drawn_x")}
    cs = contact_shadow(mask, taken, t, sh[..., 0], free[..., 0], reg_box, kx, view) if (mode is not False and not t["feet_off"]) else None
    if cs is not None:
        rec["contact_shadow"] = {"added": cs["added"], "was": cs["was"], **({"why": cs["why"]} if cs.get("why") else {})}
        if cs["added"]: small, al, sh, free, reg_box = cs["small_al_sh_free"](small, al, sh, free)
    else: rec["contact_shadow"] = {"added": False, "was": None, "why": "\"shadow\": false" if mode is False else "feet off the ground"}
    x0r, y0r, x1r, y1r = reg_box; reg = out[y0r:y1r, x0r:x1r]; reg = reg * (1 - free * (1 - sh)); out[y0r:y1r, x0r:x1r] = reg * (1 - al) + small * al
    rec["head_x"] = round(head_x, 1); rec["room_kept"] = next((q.get("room_kept") for q in rec["tries"] if q["n"] == n), None)
    rec.update(ok=True, size_x=round(ratio, 3), used_try=n, face_swapped=bool(swapped), figure=figbox, crop=box)
    if rec.get("prop_problem"): rec["problem"] = rec["prop_problem"]
    return np.clip(out, 0, 255).astype(np.uint8), rec, mask


def contact_shadow(mask, taken, t, sh, free, reg_box, kx, view=None):
    """A minimum contact shadow (18 Nov 2026; round 2: STREET_TWO, STREET_WALK, A01_FAMILY and FOREST_SIT_B stood
    without one where the edit drew none, and read as stickers). In picture px: an ellipse under the feet (the centre
    of the figure's lowest CS_ROWS rows, at its lowest row minus CS_LIFT of its height; half-width CS_HALF_W x the width
    of those rows, half-height CS_HALF_H of its height; a sitter whose legs are hidden: at the floor point "at"). If
    the plate is darkened there by less than CS_MIN on average (the person's own shadow map, after the contact band),
    a soft ellipse of that shape (Gaussian edge, sigma CS_SIGMA of the height) darkens the PLATE by up to CS_DEPTH at
    its centre: under the figure's own alpha (so never the figure) and never over another person (free). Not for feet
    outside the picture. mask: the figure's mask in the picture; sh, free: the layer laid at reg_box. -> None when not
    applicable, else {"added", "was", "why", "small_al_sh_free": (small, al, sh, free) -> the same grown to the
    ellipse, with the shadow in sh, and the new box}"""
    H, W = mask.shape; ys, xs = np.nonzero(mask)
    if len(ys) < 50: return {"added": False, "was": None, "why": "no figure"}
    vb = (view[1] + view[3]) if view is not None else H
    if t["bottom"] > min(H, vb) + 2 or ys.max() >= H - 2: return {"added": False, "was": None, "why": "feet outside the picture"}
    fh = float(ys.max() - ys.min() + 1); low = ys >= ys.max() - CS_ROWS * fh; wl = float(xs[low].max() - xs[low].min() + 1)
    hidden = t["posture"] == "sitting" and ys.max() < t["bottom"] - (-BAND[0]) * t["span"]      # a sitter whose legs the furniture hides: under the floor point
    cx, cy = (t["cx"], t["bottom"]) if hidden else (float(xs[low].mean()), float(ys.max()) - CS_LIFT * fh)
    a, b_ = max(CS_MIN_W, CS_HALF_W * wl), max(CS_MIN_H, CS_HALF_H * fh); sig = max(CS_MIN_SIG, CS_SIGMA * fh); pad = int(np.ceil(3 * sig))
    U = [int(max(0, min(reg_box[0], cx - a - pad))), int(max(0, min(reg_box[1], cy - b_ - pad))), int(min(W, max(reg_box[2], cx + a + pad + 1))), int(min(H, max(reg_box[3], cy + b_ + pad + 1)))]
    yy, xx = np.mgrid[U[1]:U[3], U[0]:U[2]].astype(np.float32); ell = (((xx - cx) / a) ** 2 + ((yy - cy) / b_) ** 2) <= 1.0
    sub = lambda m_: m_[U[1]:U[3], U[0]:U[2]]
    def pad_to(arr, fill):
        o_ = np.full((U[3] - U[1], U[2] - U[0]) + arr.shape[2:], fill, np.float32); o_[reg_box[1] - U[1]:reg_box[3] - U[1], reg_box[0] - U[0]:reg_box[2] - U[0]] = arr; return o_
    d_ = max(1, int(round(5 / kx))) | 1
    free_plate = 1.0 - np.clip(cv2.GaussianBlur(cv2.dilate(sub(taken), np.ones((d_, d_), np.uint8)).astype(np.float32), (0, 0), max(0.5, 8 / kx)) * 2.0, 0, 1)      # outside the laid layer: as the fit path makes it
    inl = np.zeros(ell.shape, bool); inl[reg_box[1] - U[1]:reg_box[3] - U[1], reg_box[0] - U[0]:reg_box[2] - U[0]] = True
    fr = np.where(inl, pad_to(free, 1.0), free_plate); dark = fr * (1.0 - pad_to(sh, 1.0))
    look = ell & (sub(mask) == 0) & (sub(taken) == 0)
    if look.sum() < 10: return {"added": False, "was": None, "why": "the ellipse under the feet is covered"}
    was = float(dark[look].mean())
    if was >= CS_MIN: return {"added": False, "was": round(was, 3)}
    g = cv2.GaussianBlur(ell.astype(np.float32), (0, 0), sig); g /= max(1e-6, float(g.max())); g *= (sub(taken) == 0)      # never on another person's own pixels (their soft "free" edge would let 4 percent through)

    def grow(small, al, sh2, free2):
        sm = pad_to(small, 0.0); al_ = pad_to(al, 0.0); sh_ = pad_to(sh2, 1.0); fr_ = np.where(inl, pad_to(free2[..., 0], 1.0), free_plate)[..., None]
        return sm, al_, sh_ * (1.0 - CS_DEPTH * g)[..., None], fr_, U
    return {"added": True, "was": round(was, 3), "small_al_sh_free": grow}


def sidecar(people, recs, cal, plan, W, H, bottom=None, scene=None):
    """The staged still as a layout record, in the form the size checks read (the same as a blockout's projection
    file): where each person's head, eyes and feet are and how large the face must be. The place is where the figure
    was actually drawn; the SIZE is what the calibration demands there. No lens is known, so "cam" is empty.
    people, recs, cal: in the still's own picture (W x H). bottom: the row (px of the still) of the bottom edge of the
    picture the people were drawn on (the plate's own bottom edge; below H for a closer "frame"); a figure that reaches
    it has its feet cut off there. scene: the face size ("ipd_px") is then the character's own, as their full-length
    master has it (scale.ipd_for), and "mouth_ratio" is the master's eye-to-mouth distance in eye distances (what the
    layout check calls a face square to us, scale._facing); without it the textbook 63 / 56 mm and no mouth_ratio."""
    from . import scale
    out = {"size": [W, H], "source": "stage", "calib": {"horizon_y": cal.yh, "cam_height_m": cal.hc}, "people": {}, "frames": {"0": {"cam": None, "people": {}}}}
    for p, r in zip(people, recs):
        if not r.get("ok"): continue
        cid = p["char"]; h = scale.height_of(plan, cid) or float(p.get("height_m") or 1.65); t = target(p, cal, h, W, H); posture = t["posture"]; lv = t["level_m"]; off = t["feet_off"] or posture == "sitting"      # every sitter as a feet-off one since 18 Nov 2026: "at" is the floor point (ground_y), feet_y the drawn extent (the furniture may hide the legs)
        x0, top, x1, bot = r["figure"]; cut = bot >= (H if bottom is None else bottom) - 3
        fp = p["at"][1] if ((t["raise_m"] - lv) or cut or off) else bot / H      # the row of the feet in the picture (the floor row the person stands on when there is no level); feet off: "at", the ground below the seat
        low = bot / H if (off and not cut) else fp      # the lowest row of the figure: feet_y. A feet-off sitter's figure ends where it was drawn (scale._wanted / bodies compare top_y to feet_y with the figure found in the picture); the ground below the seat is kept as "ground_y"
        fy = ground_row(cal, fp, lv)      # the calibrated ground row below the feet, where the size is read: feet_y stays the feet's own row, top_y and eye are where the figure really is, eye_m includes the level
        top_y = cal.top(t["top_m"], fy, t["raise_m"]); k = cal.ppm(fy)
        out["people"][cid] = {"height_m": h}; mr = scale.mouth_for(scene.bible, cid, costume_of(scene, p)) if scene is not None else None
        out["frames"]["0"]["people"][cid] = {"in_front": True, "posture": posture, "top_y": round(top_y, 4), "feet_y": round(low, 4), "feet": [round((x0 + x1) / 2 / W, 4), round(low, 4)], **({"ground_y": round(fp, 4)} if off else {}),
                                             "eye": [round(r.get("head_x", (x0 + x1) / 2) / W, 4), round(top_y + 0.06 * h * k, 4)], "eye_m": round(eye_height(t), 3),
                                             "ipd_px": round((scale.ipd_for(scene.bible, plan, cid, costume_of(scene, p), h) if scene is not None else scale.ipd_m(h)) * k * H, 2),
                                             **({"mouth_ratio": round(mr, 4)} if mr else {}), "drawn": {"figure": r["figure"], "size_x": r["size_x"]}}
    return out


def guide(plate, cal, people, plan, out):
    """The plate with each person's target box: where the calibration puts them, before anything is drawn."""
    from . import scale
    im = cv2.imread(str(plate)) if not isinstance(plate, np.ndarray) else plate.copy(); H, W = im.shape[:2]
    if im.mean() < 60: im = np.clip(im.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
    for p in people:
        t = target(p, cal, scale.height_of(plan, p["char"]) or 1.65, W, H); x0, x1 = int(t["cx"] - t["width"] / 2), int(t["cx"] + t["width"] / 2)
        cv2.rectangle(im, (x0, int(t["top"])), (x1, int(t["bottom"])), (0, 255, 255), 2); cv2.circle(im, (int(p["at"][0] * W), int(min(H - 2, p["at"][1] * H))), 4, (0, 80, 255), -1)
        cv2.putText(im, f"{p['char']} {t['posture']} {(t['top_m'] if t['posture'] == FREE else t['height_m']):.2f} m", (x0, max(12, int(t["top"]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); return out


def canvas(scene, spec, name="still"):
    """The picture the people of a staged still are drawn on. Without "frame": the plate at the film size. With a
    "frame" (a closer framing from the same camera, a part of the plate [x0, y0, x1, y1], shares): the WHOLE plate,
    enlarged so that the frame is exactly the film size; the frame is cut out of it at the end. Staged on the cut frame,
    someone whose feet the frame cuts off was measured by the head's height above the frame's bottom edge only, and the
    edit squeezed a woman into the frame at 0.63 of her size that was accepted as 0.94 (AT_WINDOW, 18 Nov 2026); her
    feet were inside the plate. -> (BGR picture, the frame as used or None, (ox, oy): the frame's top left corner in
    the picture, px)"""
    from .stills import resolve
    im = cv2.imread(str(resolve(scene, spec["plate"])[0])); Wc, Hc, fr, (ox, oy) = frame_geom(spec, name)
    if fr is None: return cv2.resize(im, (cfg.W, cfg.H), interpolation=cv2.INTER_AREA), None, (0, 0)
    return cv2.resize(im, (Wc, Hc), interpolation=cv2.INTER_LANCZOS4), fr, (ox, oy)


def frame_geom(spec, name="still"):
    """Where a still's picture lies in the picture its people are drawn on (canvas()), from the spec alone: no file is
    read. -> (Wc, Hc: that picture's size, the frame as used or None, (ox, oy): the frame's top left corner in it, px)"""
    if not spec.get("frame"): return cfg.W, cfg.H, None, (0, 0)
    x0, y0, x1, y1 = [float(v) for v in spec["frame"]]; y1 = min(1.0, y0 + (x1 - x0))      # the same shape as the plate (shares of width and height, so equal spans)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or (x1 - x0) < 0.45:
        raise ValueError(f"still {name}: \"frame\" {spec['frame']} must lie inside the plate and be at least 0.45 of its width (closer than that the room goes soft; a close-up of one face is the compose recipe)")
    fw = x1 - x0; Wc, Hc = int(round(cfg.W / fw)), int(round(cfg.H / fw))
    ox, oy = min(max(0, int(round(x0 * Wc))), Wc - cfg.W), min(max(0, int(round(y0 * Hc))), Hc - cfg.H)
    if abs(ox - x0 * Wc) > 1 or abs(oy - y0 * Hc) > 1:      # a frame that runs off the plate's bottom (y1 was cut to 1 above) is moved up to lie inside it, and the frame as used says so
        x0, y0 = round(ox / Wc, 4), round(oy / Hc, 4); x1, y1 = round(x0 + fw, 4), round(y0 + fw, 4)
    return Wc, Hc, [x0, y0, x1, y1], (ox, oy)


def alive_of(scene, spec, shot=None):
    """What is alive in a staged still's picture (bible.alive_value): the shot's own "alive", else the still's, else its
    plate's location in bible.json. Writing "alive": false (or []) on a shot or a still switches off what it would
    inherit. -> "all", boxes as shares of the plate, or None"""
    from .bible import alive_value
    for src, where in ((shot, f"shot {(shot or {}).get('id')}"), (spec, "still")):
        if src is not None and "alive" in src: return alive_value(src["alive"], where)
    plate = str(spec.get("plate", "")); lid = plate[4:].partition("/")[0] if plate.startswith("loc:") else None
    return scene.bible.alive(lid) if lid else None


def _alive_canvas(decl, Wc, Hc):
    """The living parts drawn on the picture people are drawn on (Wc x Hc, the plate's own shares): uint8 0 / 255."""
    m = np.zeros((Hc, Wc), np.uint8)
    if decl == "all": m[:] = 255
    else:
        for x0, y0, x1, y1 in decl or []: m[int(np.floor(y0 * Hc)):int(np.ceil(y1 * Hc)), int(np.floor(x0 * Wc)):int(np.ceil(x1 * Wc))] = 255
    return m


def alive(scene, spec, name="still", shot=None):
    """The living parts of a staged still's picture (alive_of), cut and scaled to the still's frame exactly as its room
    and people pictures are: uint8 0 / 255 at the film size, or None when nothing alive lies in the picture."""
    decl = alive_of(scene, spec, shot)
    if decl is None: return None
    Wc, Hc, _, (ox, oy) = frame_geom(spec, name); m = _alive_canvas(decl, Wc, Hc)[oy:oy + cfg.H, ox:ox + cfg.W].copy()
    return m if m.any() else None


def horizon_of(scene, spec, name="still"):
    """The horizon of a staged still as a share of its height: its plate's calibration ("calib" on the still, else the
    location's), carried through the still's "frame" as build() carries it. -> (row, where it came from), or (None,
    why) when the plate has no calibration"""
    lid = str(spec.get("plate", "")).replace("loc:", "").partition("/")[0]
    try: cal = calib_mod.Calib(**spec["calib"]) if spec.get("calib") else calib_mod.load(scene.P, lid)
    except Exception as e: return None, f"the calibration of {lid} could not be read ({type(e).__name__}: {e})"
    if cal is None: return None, f"{lid} has no calibration"
    _, _, fr, _ = frame_geom(spec, name)
    return ((cal.yh - fr[1]) / (fr[3] - fr[1]) if fr else cal.yh), f"the calibration of {lid}" + (f", through the still's frame {fr}" if fr else "")


def room(scene, spec, name="still"):
    """The room of a staged still with nobody in it, at the film size: the plate, or for a closer "frame" that part of
    it ("at" then means that picture), cut from the same enlarged plate the people are drawn on (canvas()).
    -> (BGR picture, the frame as used or None)"""
    big, fr, (ox, oy) = canvas(scene, spec, name)
    return big[oy:oy + cfg.H, ox:ox + cfg.W].copy(), fr


def _to_frame(rec, ox, oy):
    """A person's record from the enlarged plate they were drawn on to the frame cut out of it: every pixel place moved
    by the frame's corner (it may then lie outside the frame: feet below it, a cut that reaches past it)."""
    box = lambda b: [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy]
    r = dict(rec, tries=[dict(q, **{k: box(q[k]) for k in ("figure", "crop") if k in q}) for q in rec.get("tries", [])])
    tg = r["target"]; r["target"] = dict(tg, top=round(tg["top"] - oy, 1), bottom=round(tg["bottom"] - oy, 1), cx=round(tg["cx"] - ox, 1))
    for k in ("figure", "crop"):
        if k in r: r[k] = box(r[k])
    if "head_x" in r: r["head_x"] = round(r["head_x"] - ox, 1)
    return r


IN_BED = ("lying", "sitting_up")
NOT_IN_BED = ("{who} is \"{posture}\": someone in bed cannot be staged into a wide room picture. Tried three ways on 18 Nov 2026 (a cut filled by the body, a cut "
              "showing the bed, the whole picture): where the bed is small the picture model paints a new room, draws the person twice or as large as the bed, and "
              "ignores the covers. Make this still a closer shot of the bed with the edit recipe (the plate, cut to the bed with \"frame\"-like framing, as the first "
              "picture and the character's master as the second), where the person is large and belongs to their own bed; keep the wide for people on their feet, on "
              "the floor or on the edge of the bed. See docs/STAGE.md, 'People in bed'.")


def build(scene, name, spec, out, log=print, dry=False, replay=None):
    """A staged still. -> report {"ok", "problems", "people": [records], "chars", "calib", "plate", "guide"}
    A still with a "frame" also keeps the whole staged picture it was cut from, people and all (_overscan/<name>.canvas.png
    beside `out`, with <name>.canvas_people.png and <name>.canvas.json): a held take may be rendered on a wider cut of
    it and cropped back to the frame (consistency.overscan, 19 Nov 2026).
    replay: the _work/<name> folder of an earlier staging of this still. Every picture edit is answered from it
    (<who>.try<n>.out.png) when the picture sent now is, pixel for pixel, the one sent then (<who>.try<n>.in.png);
    nothing goes to the image model, and a picture that differs stops the build (ReplayError). It rebuilds the staged
    picture of a still made before that picture was kept."""
    ground, place = words_for(scene.bible, spec)
    for p_ in spec.get("people", []):
        try: kind = scene.bible.kind(p_["char"]) if p_.get("char") in scene.bible.chars else "person"
        except Exception as e: raise ValueError(f"still {name}: {e}")
        fp_ = free_problem(p_, kind)      # an animal is only "free"; "free" needs "pose" and "tall_m" (18 Nov 2026)
        if fp_: raise ValueError(f"still {name}: {fp_}")
        try: scene.bible.hidden(p_["char"], costume_of(scene, p_)) if p_.get("char") in scene.bible.chars else None      # a hidden face must be said: refused here, before anything is drawn (18 Nov 2026)
        except Exception as e: raise ValueError(f"still {name}: {e}")
        if kind == "animal" and p_.get("holds"): raise ValueError(f"still {name}: {p_['char']} is an animal and \"holds\" puts a prop in a person's hands (\"in front of the chest with both hands\"): leave \"holds\" out, or make the prop part of the animal's own look")
        if p_.get("posture", "standing") in IN_BED: raise ValueError(NOT_IN_BED.format(who=p_.get("char", "someone"), posture=p_["posture"]))
        shadow_mode(p_)
        if p_.get("posture", "standing") not in POSTURE and p_.get("posture") != FREE: raise ValueError(f"still {name}: {p_.get('char')} has posture \"{p_['posture']}\"; the postures are {', '.join(POSTURE)}, or \"free\" with \"pose\" and \"tall_m\"")
        pose_words(p_, p_.get("posture", "standing"), ground, place)      # a sitter outside a room, or a leaner, without "on" is refused here, before anything is drawn
    from .stills import resolve
    from . import scale
    plate_p, prov = resolve(scene, spec["plate"]); lid = spec["plate"].replace("loc:", "").partition("/")[0]
    cal = calib_mod.load(scene.P, lid) if not spec.get("calib") else calib_mod.Calib(**spec["calib"])
    if cal is None:
        raise ValueError(f"the plate {spec['plate']} is not calibrated: python -m consistency.calib <film> solve {lid} --ref what:height_m:floor_y:top_y (two things of known height on its floor), see docs/STAGE.md")
    for p_ in spec.get("people", []):
        try: ground_row(cal, 1.0, level_of(p_))      # feet at about camera height: refused before anything is drawn
        except ValueError as e: raise ValueError(f"still {name}: {p_.get('char')}: {e}")
    # People are staged on the whole plate (for a closer "frame" enlarged so that the frame is the film size) with the
    # plate's own calibration, and the frame is cut out at the end: someone whose feet the frame cuts off but the plate
    # shows is measured in full. Everything reported (records, layout record, guide) is in the frame's picture.
    base, fr_, (ox, oy) = canvas(scene, spec, name); Hc, Wc = base.shape[:2]; H, W = cfg.H, cfg.W; plan = scale.load_plan(scene.P) or {}
    cal_f = calib_mod.Calib((cal.yh - fr_[1]) / (fr_[3] - fr_[1]), cal.hc, **dict(cal.info, frame=fr_)) if fr_ else cal      # the calibration, carried over to the closer framing
    win = lambda im: im[oy:oy + H, ox:ox + W].copy()      # the frame's part of the enlarged plate
    cv2.imwrite(str(pathlib.Path(out).parent / f"{name}.room.png"), win(base))      # the room of this still with nobody in it: what a take on it is held to (consistency.hold)
    decl = alive_of(scene, spec); al = win(_alive_canvas(decl, Wc, Hc)) if decl is not None else None      # the living parts (leaves, water, a fire): a take held on this still keeps their own movement
    if al is not None and al.any(): cv2.imwrite(str(pathlib.Path(out).parent / f"{name}.alive.png"), al)
    work = pathlib.Path(out).parent / "_work" / name; work.mkdir(parents=True, exist_ok=True); people_f = sorted(spec.get("people", []), key=lambda p: p["at"][1])      # far ones first
    # "at" is given in the frame's shares (may be over 1); on the whole plate it is that point in the plate's shares (copies: the scene's spec is not changed)
    people = [dict(p, at=[fr_[0] + p["at"][0] * (fr_[2] - fr_[0]), fr_[1] + p["at"][1] * (fr_[3] - fr_[1])]) if fr_ else dict(p) for p in people_f]
    g = guide(win(base), cal_f, people_f, plan, work / "guide.jpg"); rep = {"name": name, "plate": str(plate_p), "plate_ref": prov, "calib": cal_f.as_dict(), "guide": str(g), "people": [], "problems": [], "flags": [], "chars": {}}
    if dry:
        rep["ok"] = True; return rep
    style = scene.bible.spec.get("style", ""); light = spec.get("light", "")
    taken = np.zeros((Hc, Wc), np.uint8); T = scene.T; room0 = base.copy(); drawn = []; cast = [(p["char"], costume_of(scene, p)) for p in people]
    for k, p in enumerate(people):
        base, rec, mask = draw_person(scene, base, p, cal, light, style, work, log, tries=int(spec.get("tries", 4)), others=k > 0, taken=taken, ground=ground, place=place, room=room0, cast=cast, view=(ox, oy, W, H) if fr_ else None, drawn=drawn, replay=replay); rep["people"].append(rec)
        if mask is not None: taken |= mask; tg = rec["target"]; drawn.append((p["char"], [tg["cx"] - tg["width"] / 2, tg["top"], tg["cx"] + tg["width"] / 2, tg["bottom"]]))
        if not rec["ok"] or rec.get("problem"): rep["problems"].append(rec.get("problem", f"{p['char']} failed"))
        if rec.get("measured_by"): rep["flags"].append(f"{p['char']}: feet below the plate's own bottom edge, so the size was measured by the head's height only: look at the still")
        cos_ = costume_of(scene, p)
        if rec.get("ref_fallback"): rep["flags"].append(f"{p['char']}: {rec['ref_fallback']}")      # the nearest master stood in, said (18 Nov 2026)
        if rec.get("face_check"): rep["flags"].append(f"{p['char']}: {rec['face_check']}")
        if not scene.bible.reads_face(p["char"], cos_):      # no readable face in this costume (18 Nov 2026): no face lock, no identity, said for the eye; the clothes check ran as for anyone
            rep["flags"].append(f"{p['char']}: no readable face in this costume: who it is, is checked by eye")
            rep["chars"][p["char"]] = {"face": False, "why": "no face", "posture": p.get("posture", "standing"), **({"level_m": level_of(p)} if level_of(p) else {}), **({"costume": cos_} if cos_ else {})}
            continue
        if rec.get("identity") is not None and rec.get("face_readable"):      # a face turned to us must be the master's: under the bar for takes it fails, under the bar for stills it is said
            if round(rec["identity"], 2) < T["id_medium"]: rep["problems"].append(f"{p['char']}: identity {rec['identity']:.2f} < {T['id_medium']:.2f} against the master, measured in the staged crop")
            elif round(rec["identity"], 2) < T["still_id"]: rep["flags"].append(f"{p['char']}: identity {rec['identity']:.2f} in the staged crop is under the still bar {T['still_id']:.2f} (night light, small face): look at the still")
            if rec.get("next_best") is not None and rec["identity"] - rec["next_best"] < T["id_margin"]: rep["problems"].append(f"{p['char']}: looks as much like another cast member ({rec['next_best']:.2f}) as like the master ({rec['identity']:.2f})")
        if rec.get("identity") is not None and rec.get("face_readable"): pass
        elif rec.get("ok") and not p.get("facing", "camera").startswith("away"):
            rep["flags"].append(f"{p['char']}: face turned or lowered too far to measure in the staged crop" + (f" (reads {rec['identity']:.2f})" if rec.get("identity") is not None else "") + ": checked by eye")
        ipd = scale.ipd_for(scene.bible, plan, p["char"], costume_of(scene, p), scale.height_of(plan, p["char"]) or float(p.get("height_m") or 1.65)) * cal.ppm(ground_row(cal, p["at"][1], level_of(p))) * Hc; front = not p.get("facing", "camera").startswith(("away", "profile")); big = ipd >= 20
        rep["chars"][p["char"]] = {"face": bool(big and front), "posture": p.get("posture", "standing"), **({"level_m": level_of(p)} if level_of(p) else {}), **({"costume": cos_} if cos_ and scene.bible.hides_face(p["char"]) else {}),      # on a level: left out of the eye-line comparison (scale.people). The costume only for someone whose face some costume hides (Scene.face_of reads it)
                                   **({} if (big and front) else {"why": "turned away from the camera" if not front else f"small in this frame (about {ipd:.0f} px between the eyes): identity {rec.get('identity')} was measured in the staged crop"})}
    if fr_: rep["people"] = [_to_frame(r, ox, oy) for r in rep["people"]]      # from the enlarged plate to the frame's pixels, which is what other code reads
    side = sidecar(people_f, rep["people"], cal_f, plan, W, H, bottom=Hc - oy, scene=scene); sp = pathlib.Path(out).parent / f"{name}.scale.json"; sp.write_text(json.dumps(side, indent=1)); rep["sidecar"] = str(sp)
    cv2.imwrite(str(pathlib.Path(out).parent / f"{name}.people.png"), win(taken) * 255)      # where the still has people: a take held on this still never has the room put back there
    pms = [cv2.imread(str(work / r["holds"]["mask"]), cv2.IMREAD_GRAYSCALE) for r in rep["people"] if (r.get("holds") or {}).get("mask") and (work / r["holds"]["mask"]).exists()]
    if pms: cv2.imwrite(str(pathlib.Path(out).parent / f"{name}.props.png"), win(np.maximum.reduce(pms)))      # where the held props are: consistency.props follows them through every take (19 Nov 2026)
    if fr_:      # the whole staged picture the frame is cut from: a held take may be rendered on a wider cut of it (consistency.overscan)
        od = pathlib.Path(out).parent / "_overscan"; od.mkdir(exist_ok=True)
        cv2.imwrite(str(od / f"{name}.canvas.png"), base); cv2.imwrite(str(od / f"{name}.canvas_people.png"), taken * 255)
        (od / f"{name}.canvas.json").write_text(json.dumps({"frame": fr_, "frame_px": [ox, oy, W, H], "size": [Wc, Hc], "replayed": bool(replay)}, indent=1))
    cv2.imwrite(str(out), win(base)); rep["ok"] = not rep["problems"]; rep["extra_faces"] = scene.bible.prop_faces([p["holds"] for p in people if p.get("holds")])
    (work / "stage.json").write_text(json.dumps(rep, indent=1)); return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3:
        print(__doc__); sys.exit(2)
    from .scene import Scene
    sc = Scene(a[0], a[1]); spec = sc.spec["stills"][a[2]]
    try:
        r = build(sc, a[2], spec, sc.still_path(a[2]).with_name(a[2] + ".stage.png"), dry="--dry" in a); print("JSON:" + json.dumps(r))
    except ValueError as e:
        print("JSON:" + json.dumps({"ok": False, "problems": [str(e)]})); sys.exit(1)
