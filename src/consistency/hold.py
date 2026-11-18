"""Hold: a take that starts on a staged still keeps that still's camera and that still's room.

The video model is told the camera is locked and pushes in anyway (first staged take, Flat 1104, 18 Nov 2026: 6 percent
in five seconds), and as the picture creeps it re-imagines what is at its edges: a framed picture grew on a wall, a
glass appeared on the floor. Sizes stayed right, the room did not stay the room. Two things are done to the rendered
take, before it is judged:

1. The camera is taken back out. Every frame is matched to the start still (features on the background; people are
   outliers and drop out) and warped back onto it, so the room stands still. The thin border this uncovers is filled
   from the room. Not from the still (only when there is no room picture): the still has the people where they
   started, and a woman who turned and stepped aside had her start pose under her feet. Where a person is cut off by
   that border (their own pixels run into it, on at least 3 frames), nothing can fill it (the take never rendered her
   there; her edge pixels carried outward made skin-coloured bars of her hands), so the whole take is framed a little
   tighter instead: one fixed view, the film's shape, that leaves out every such border, enlarged back to the full
   picture (at most x1.12; beyond that the take fails). Someone only near a border gets the room beside them. The
   report says the view, and the checks compare the take with the still in it.
2. The room is put back where the take changed it. Away from the people, wherever the frame differs clearly from the
   room (an object that was not there, a door frame that became a wall), the room's own pixels are used: the room
   with NOBODY in it, kept beside every staged still. People now, the places the still has them in, and the strip
   round both where their shadows fall, are never touched.

It is small on purpose: where the take agrees with the still, the take's own pixels stay, so it still looks like
video. A take that needs more than 28 percent of its picture put back has wandered too far and fails instead.

A camera that TRAVELLED cannot be taken back, and the take fails (FOREST_LAB F01, 18 Nov 2026). The raw take dollied
forward along the path: the near bench slid down and grew, the boy grew x1.2, far trees hardly changed. One fit over the
whole frame follows the far features and read x1.0208, so the hold took back 2 percent and then put the room back where
the frame differed: the held take showed two benches from frame 60 (the room's at its old place, the take's own beside
the boy, where nothing is put back), and it passed with 15 percent put back. A move through the place changes what is
in front of what; no one warp undoes it. So the size change is measured twice more, on the still's keypoints well
above the horizon (far: rows above horizon + 0.10 H) and on those well below it (near: below horizon + 0.30 H), people
left out, for this measure only (the camera that is taken back is fitted as before). The near band has a keypoint pass
of its own (1500, a frame's band from horizon + 0.20 H): the camera fit's 3000 strongest were all foliage and far
texture on FOREST_TWO and STREET_TWO, 0 of them on the ground (1399 and 1015 in a pass of its own). The far side uses
the camera fit's own matches while they give 12 inliers, else a pass of its own too ("travel_keypoints"). A zoom or a push-in grows both alike; a camera that moves forward grows near things
more, and more every second it moves. The ratio near scale / far scale is measured on every frame where both fit, and
its RATE (Theil-Sen slope over all measured frames, at least 6 spanning 15) decides: near things growing or shrinking
more than 5 percent a second against far ones fail the take ("render again"; real takes, 18 Nov 2026: the forest dolly
about 7 percent a second, the good A03 push-ins 2.4 to 2.8, P01 under 1). The rate, not the ratio at the end: on most
real takes the near matches die after frame 27 to 39 as the ground slides. A camera that rises or tracks sideways
changes no size: the near ground SLIDES past the far background instead (FOREST_LAB F02, round 2: the bench 81 px down
by frame 80, the trunks within 1 px; it passed). So the middle of the near band is mapped by the near fit and by the
far fit on every measured frame, and the distance between the two must not grow by more than 1.5 percent of the
picture's height a second (Theil-Sen slope; F02 3.4, F01 2.6, the good push-ins up to 1.26). Where alive covers most
of the picture (a forest, "all"), these passes keep living keypoints: trunks, benches and ground are all there is to
measure from. A camera that PULLED BACK (under x0.92) fails too: taking it back enlarges the picture and blurs it
(STREET_LAB S02: x0.8354, the car's sharpness 1215 in the still, 365 held at the end). The horizon is the location's calibration
carried through the still's "frame" (0.5 H when the plate has none, and the report says so). A second, independent net,
always applied: a room that changes more and more, the share put back over the last third more than 0.17 above the
first third's and over 0.20, fails the take, counted inside the area the take rendered ("put_back_inside": the border a
push-in uncovers is filled from the room by design and is not the place changing; good takes climbed up to 0.13 in
all, the forest dolly 0.21).

LIVING BACKGROUNDS: trees, water, a fire, a screen, a flag, curtains in wind move by themselves, and the room put back
froze them (STREET_LAB S01: 3.3 percent of the moving tree pixels; FOREST_LAB F01: 18 percent of the canopy, its motion
halved). A location in bible.json may say "alive": "all" or boxes [x0, y0, x1, y1] (shares of the plate); a still or a
shot may say its own ("alive": false switches an inherited one off). Inside those parts the take's own pixels stay
unless a MASS changed: the frame and the room are compared blurred at 2 percent of the width (not 3 px), with the same
threshold, so a new object or one that went is put back as before and leaves, ripples and flames are not. The still's
keypoints there are left out of the camera fit while 60 or more remain elsewhere. The stage keeps the living parts
beside the still (stills/<NAME>.alive.png, cut like room.png). Without "alive" every frame is what it was.

    python -m consistency.hold <take.mp4> <still.png> <out.mp4> [room.png] [--people people.png] [--horizon 0.545] [--alive alive.png] [--no-room-objects] [--force]

What is put back is the room with nobody in it (stills/<NAME>.room.png, written when the still is staged), never the
still: the still has the people where they started, and someone who leaned away would be put back and stand there
twice.

In the engine it runs by itself on shots whose start still is staged and whose people are held ("staging": "held",
the default); `"camera": "free"` on the shot switches it off. The raw render is kept in clips/_raw/.
"""
import json, pathlib, subprocess, sys, time
import numpy as np, cv2
from . import cfg, compose

MAX_REPAIR = 0.28      # share of the picture (people left out) that may be put back from the room, as the median over the take. The wide proof take needed 0.16 to 0.18 (a 6 to 9 percent push-in re-imagines every edge, and the people's shadows count too) and is right by eye after it
MAX_SCALE = (0.84, 1.30)      # a camera that went further than this cannot be taken back without showing it. Below the lower end it pulled back too far: taking it back enlarges everything; with the room's detail (DETAIL_SIGMA) the background is the plate's again, the people are what is enlarged. Round 2/3 street takes, 18 Nov 2026: the walker held 254 / 177 (S03, x0.856) and 270 / 214 (S02, x0.835) at frames 60 / 120 against 326 / 211 and 331 / 200 raw: the model's own softening costs more than the enlargement; soft but clean at 2x. Was 0.92 (0.80 before that). Above 1.30 a push-in, which shrinks the frame and loses nothing
PULL_FLAG = 0.92      # under this, a held take says the people are enlarged
MAX_VIEW = 1.12      # the most a held take may be framed tighter so that nobody stands in an uncovered border
CUT_NEAR, CUT_ALONG, CUT_FRAMES = 2, 8, 3      # someone is cut off by a border where their matte lies within 2 px of it along at least 8 px of its length, on at least 3 frames of the take
TRAVEL_RATE_MAX = 0.05      # near things growing (or shrinking) more than 5 percent a second against far things: the camera travelled through the place and cannot be taken back. FOREST_LAB F01 (18 Nov 2026) dollied along the path, the near bench and the boy grew x1.2 while the one-fit camera read x1.0208: the hold put the room's bench back beside the take's own, two benches, and the take passed. The near/far ratio is measured only on the first 27 to 39 frames of most takes (near matches die as the ground slides), so its RATE decides, not its value at the end. Real takes, 18 Nov 2026, ratio per frame: F01 about 0.003 (7 percent a second, bad); A03 x3 about 0.001 (2.4 to 2.8 percent a second, good: the room stands still, the boy keeps his size); P01 about 0.0003 (under 1, good)
SLIDE_RATE_MAX = 0.015      # the near ground sliding more than 1.5 percent of the picture's height a second against the far background (the middle of the near band mapped by the near fit and by the far fit; Theil-Sen slope of the distance): the camera moved through the place, as a dolly, a rise or a sideways track. FOREST_LAB F02 (round 2, 18 Nov 2026) rose: the bench slid 81 px down by frame 80 while the trunks held within 1 px, its scale rate read -0.0018 and alive "all" put nothing back, and it passed. SIFT-only, 18 Nov 2026, percent of the height a second: F02 3.40, F01 2.62 (bad); A03 1.03, 1.26, 1.01, P01 0.14, P02 0.00, T02 0.01 (good)
TRAVEL_RATE_MIN = (6, 15)      # the rate needs at least 6 measured frames spanning at least 15 frames; otherwise it is null
FAR_BELOW, NEAR_BELOW = 0.10, 0.30      # the camera is fitted again on the still's keypoints above the horizon + 0.10 H (far) and below the horizon + 0.30 H (near), people left out
TRAVEL_INLIERS, TRAVEL_LATE = 12, 3      # a half counts on a frame with at least 12 inliers; "travel" (the last third's median ratio, for information only) needs 3 such frames in the last third
CLIMB, CLIMB_END = 0.17, 0.20      # always, travel measured or not (a second, independent net), counted inside the area the take rendered (put_back_inside; the border a push-in uncovers is filled from the room by design): the share put back over the last third of the take more than 0.17 above the first third's, and over 0.20, is a camera or a place that drifted. Real replays, 18 Nov 2026, first -> last third: F01 0.034 -> 0.248 (bad, +0.21); A03 0.174 -> 0.286, 0.176 -> 0.308, 0.178 -> 0.308, P01 0.076 -> 0.181 (good, up to +0.13). 0.12 / 0.18 failed two good takes (A03 up to +0.132)
ALIVE_SIGMA = 0.02      # in a living part of the picture (leaves, water, a fire, a screen) the frame and the room are compared blurred at 2 percent of the width: a mass that changed survives it, leaves and ripples do not. STREET_LAB S01 (18 Nov 2026) froze 3.3 percent of the moving tree, FOREST_LAB F01 18 percent of the canopy (its motion halved)
DETAIL_SIGMA, DETAIL_AGREE, DETAIL_MARGIN = 4.0, (8.0, 14.0), 18      # a held take gets the room's fine detail (the picture minus its blur at sigma 4) where the slow parts agree within 8 grey levels (none from 14 up), feathered at sigma 6 over a margin of 18 px kept from people, living parts and the border. The video model softens the background as a take goes on, held or not: S02's car 1216 in the still, 884 / 667 / 394 in the raw take at frames 0 / 60 / 120; A03 s1148's bed 129 in the room picture, 76 / 74 / 73 held; with the room's detail 123 / 124 / 121, the mean change 2.5 to 2.9 grey levels (prototype, 18 Nov 2026)
ROOM_OBJ_OFF, ROOM_OBJ_GUARD, ROOM_OBJ_MIN = 7, 4, 0.0003      # room_objects: what the matte calls a person on the first held frames more than 7 px from the still's people, in pieces of at least 0.03 percent of the picture, is a room object; there only 4 px round people stay the take's (A01's mat: kept by the father's own matte, 19 Nov 2026)
ROOM_OBJ_SLIP, ROOM_OBJ_SLIP_SEARCH = 4, 40      # a room object found again more than 4 px from where the first held frame has it (searched 40 px round) slid with the ground: on that frame it is left to the take (A01 s2134: put back where it was, it stood there twice, the take's slid copy below it)
ALIVE_MOST = 0.80      # alive over more than this share of the picture ("all", a forest): the travel's passes keep living keypoints, there is nothing else to measure from
ALIVE_KEEP_KP = 60      # the still's keypoints in living parts are left out of the camera fit when at least this many remain outside them
BAND_KP, BAND_WIDEN = 1500, 0.10      # the travel's own keypoint passes: at most 1500 per band, and a frame's NEAR band searched 0.10 H wider toward the horizon than the still's, so ground that slid is still inside it. The camera fit's 3000 strongest were all foliage and far texture on FOREST_TWO and STREET_TWO (0 near keypoints off the people; 1604 and 1029 without the cap, 18 Nov 2026)


def _feat(gray, sift):
    k, d = sift.detectAndCompute(gray, None); return (np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32)), d


def _curve(x, y, n):
    """A measured number as a smooth curve over the whole take (n frames), the odd measurements left out. x: where the
    measurements are (frame / (n - 1)). -> its value on every frame"""
    # One match is good to a pixel or two and now and then five off (measured: neighbouring frames 4.8 px apart on a
    # camera that creeps a quarter of a pixel a frame). Warping each frame by its own match would make the room
    # tremble. A camera that drifts does so smoothly: each of its four numbers is fitted as a smooth curve over the
    # whole take, with the odd matches left out.
    deg = 3 if len(x) >= 10 else (2 if len(x) >= 6 else 1); keep = np.ones(len(y), bool); xs_all = np.arange(n, dtype=float) / max(1, n - 1)
    for _ in range(3):
        co = np.polyfit(x[keep], y[keep], deg); r = np.abs(y - np.polyval(co, x)); mad = np.median(r[keep]) + 1e-9; k2 = r <= max(3.5 * 1.4826 * mad, 1e-6)
        if k2.sum() < deg + 2 or (k2 == keep).all(): break
        keep = k2
    return np.polyval(co, xs_all)


def _sim_of(src, dst):
    """One similarity fit still -> frame (the camera fit's own RANSAC), or None under TRAVEL_INLIERS inliers."""
    if len(src) < TRAVEL_INLIERS: return None
    M, inl = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000)
    return M if M is not None and inl is not None and int(inl.sum()) >= TRAVEL_INLIERS else None


def _band(gray, sift, y0, y1, people=None):
    """Keypoints of one band of rows (y0 to y1, px) of a prepared grey picture, from SIFT on that band alone, people
    (uint8, 1 where they are) left out. -> (positions in the picture's pixels, descriptors)"""
    y0, y1 = max(0, int(y0)), min(gray.shape[0], int(np.ceil(y1)))
    if y1 - y0 < 16: return np.zeros((0, 2), np.float32), None
    k, d = sift.detectAndCompute(np.ascontiguousarray(gray[y0:y1]), None if people is None else np.ascontiguousarray((people[y0:y1] == 0).astype(np.uint8) * 255))
    return (np.float32([(q.pt[0], q.pt[1] + y0) for q in k]) if k else np.zeros((0, 2), np.float32)), d


def _band_sim(pa, da, pb, db, bf):
    """The similarity between two bands' keypoints: the camera fit's ratio test and RANSAC (_sim_of), or None."""
    if da is None or db is None or len(pa) < TRAVEL_INLIERS or len(pb) < 2: return None
    g = [x for x, y in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    return _sim_of([pa[x.queryIdx] for x in g], [pb[x.trainIdx] for x in g])


def theil_sen(x, y):
    """The slope of y against x as the median of all pairwise slopes, so one bad point cannot swing it."""
    x, y = np.asarray(x, float), np.asarray(y, float); i, j = np.triu_indices(len(x), 1); d = x[j] - x[i]; ok = d != 0
    return float(np.median((y[j] - y[i])[ok] / d[ok])) if ok.any() else None


def camera_path(frames, ref, step=3, horizon=None, people=None, alive=None):
    """Where the start still sits inside each frame: a 2x3 (scale, turn, shift) per frame, measured every `step` frames
    and smoothed. -> (list of 2x3 still->frame, {"scale_end", "scale_far", "shift_far", "measured", "lost"})
    horizon (share of the height): the size change is also measured on the far and on the near part of the picture, for
    the travel only (the path above is not touched by it). Near: a keypoint pass of its own (BAND_KP) on the still's
    rows below horizon + NEAR_BELOW and on each measured frame's rows below horizon + NEAR_BELOW - BAND_WIDEN, matched
    and fitted like the camera. Far: the camera fit's own matches on still keypoints above horizon + FAR_BELOW when
    they give TRAVEL_INLIERS inliers ("travel_keypoints": "shared"), else a pass of its own on the rows above, the same
    rows on the frame ("own pass", or "mixed" when frames differ; far things hardly move, and a frame band widened
    downward let a busy floor fill its cap: synthetic, 18 Nov 2026, 1 frame of 17 measured). People (`people`, uint8, the still's people
    grown) are left out of every pass, on the frames too (no frame has its own people mask yet at this point).
    "slide_rate_per_s": where the middle of the near band (x = W/2, halfway between horizon + NEAR_BELOW and the bottom)
    lands by the near fit against the far fit, the Theil-Sen slope of that distance per second as a share of the
    height (same TRAVEL_RATE_MIN), the signed components kept in "travel_per_frame" [frame, near, far, dx, dy].
    Alive over more than ALIVE_MOST of the picture: the passes keep living keypoints ("travel_kept_alive").
    "travel_rate": the slope of the ratio near scale / far scale against the frame number over ALL measured frames
    (Theil-Sen), per frame; "travel_rate_per_s" the same times cfg.FPS; both None under TRAVEL_RATE_MIN (6 frames
    spanning 15). The ratio is measured only on the first 27 to 39 frames of most real takes (near matches die as the
    ground slides; 18 Nov 2026), so the rate decides. "travel", for information: the median ratio over the measured
    frames in the last third (None under TRAVEL_LATE of them; a cubic through the ratios read 0.70 and 1.73 on takes
    whose ratios lay at 1.02 and 1.10). "travel_frames": how many frames gave both, "travel_span" from the first to the
    last of them, "travel_late_frames" how many in the last third, "travel_far" / "travel_near" the two scales there,
    "travel_per_frame" [frame, near, far, dx, dy] for every measured frame. A pure zoom grows near and far alike (1.00); a camera that moves forward
    grows near things more.
    alive: uint8, the living parts of the still: its keypoints there are left out of every fit when at least
    ALIVE_KEEP_KP remain outside them ("alive_keypoints_left_out"; 0 = all were used)."""
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.015); prep = lambda im: cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    pa, da = _feat(prep(ref), sift); n = len(frames); H, W = ref.shape[:2]; got = {}; bf = cv2.BFMatcher(cv2.NORM_L2); extra = {}
    on = lambda m: m[np.clip(pa[:, 1].astype(int), 0, H - 1), np.clip(pa[:, 0].astype(int), 0, W - 1)] > 0      # which of the still's keypoints lie on a mask
    if alive is not None and da is not None and len(pa):
        ia = on(alive); extra["alive_keypoints_left_out"] = 0
        if (~ia).sum() >= ALIVE_KEEP_KP: pa, da = pa[~ia], da[~ia]; extra["alive_keypoints_left_out"] = int(ia.sum())
    if horizon is not None:
        onp = on(people) if people is not None else np.zeros(len(pa), bool)
        far_k = (pa[:, 1] < (horizon + FAR_BELOW) * H) & ~onp; near_k = (pa[:, 1] > (horizon + NEAR_BELOW) * H) & ~onp
        bs = cv2.SIFT_create(nfeatures=BAND_KP, contrastThreshold=0.015); gr = prep(ref); hp = people if people is not None else np.zeros((H, W), np.uint8)
        # Alive over most of the picture (a forest, "all"): the trunks, the bench and the ground are all there is to tell
        # that the camera moved, so the travel passes keep living keypoints (F02, 18 Nov 2026: "all" on the forest).
        # The far side then never uses the camera fit's matches when those had living keypoints taken out.
        keep_alive = alive is not None and float((alive > 0).mean()) > ALIVE_MOST; shared_ok = not (keep_alive and extra.get("alive_keypoints_left_out"))
        pr = np.array([W / 2, ((horizon + NEAR_BELOW) * H + H) / 2, 1.0])      # the slide's reference point: the middle of the still's near band
        def still_band(y0, y1):      # the still's own pass on a band; keypoints in living parts left out as in the camera fit, unless alive covers most of the picture
            q, d = _band(gr, bs, y0, y1, hp)
            if alive is not None and not keep_alive and d is not None and len(q):
                ia = alive[np.clip(q[:, 1].astype(int), 0, H - 1), np.clip(q[:, 0].astype(int), 0, W - 1)] > 0
                if (~ia).sum() >= ALIVE_KEEP_KP: q, d = q[~ia], d[~ia]
            return q, d
        tt = time.time(); nq = still_band((horizon + NEAR_BELOW) * H, H); fq = None; nfr, ffr, srcs, bt = [], [], [], [time.time() - tt]
        tr = {}; extra.update(travel=None, travel_rate=None, travel_rate_per_s=None, slide_rate_per_s=None, travel_kept_alive=keep_alive, travel_frames=0, keypoints_far=int(far_k.sum()), keypoints_near=len(nq[0]), keypoints_near_shared=int(near_k.sum()), keypoints_far_own=None)
    for i in sorted(set(list(range(0, n, step)) + [n - 1])):
        gi = prep(frames[i]); pb, db = _feat(gi, sift)
        if da is None or db is None or len(pa) < 12 or len(pb) < 12: continue
        g = [x for x, y in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
        if len(g) < 14: continue
        M, inl = cv2.estimateAffinePartial2D(np.float32([pa[x.queryIdx] for x in g]), np.float32([pb[x.trainIdx] for x in g]), method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000)
        if M is None or inl is None or int(inl.sum()) < 12: continue
        got[i] = M
        if horizon is not None:      # far: the camera fit's own matches on far keypoints, else a pass of its own; near: always a pass of its own
            tt = time.time(); Mf = _sim_of([pa[x.queryIdx] for x in g if far_k[x.queryIdx]], [pb[x.trainIdx] for x in g if far_k[x.queryIdx]]) if shared_ok else None; src = "shared"
            if Mf is None:
                if fq is None: fq = still_band(0, (horizon + FAR_BELOW) * H); extra["keypoints_far_own"] = len(fq[0])
                q = _band(gi, bs, 0, (horizon + FAR_BELOW) * H, hp); ffr.append(len(q[0])); Mf = _band_sim(*fq, *q, bf); src = "own pass"
            q = _band(gi, bs, (horizon + NEAR_BELOW - BAND_WIDEN) * H, H, hp); nfr.append(len(q[0])); Mn = _band_sim(*nq, *q, bf); bt.append(time.time() - tt)
            if Mf is not None and Mn is not None:      # the two scales, and where the middle of the near band lands by the near fit against the far fit
                dx, dy = Mn @ pr - Mf @ pr; tr[i] = (float(np.hypot(Mf[0, 0], Mf[1, 0])), float(np.hypot(Mn[0, 0], Mn[1, 0])), float(dx), float(dy)); srcs.append(src)
    if horizon is not None:
        k_ = srcs.count("shared"); extra.update(travel_frames=len(tr), travel_keypoints=None if not srcs else ("shared" if k_ == len(srcs) else "own pass" if k_ == 0 else f"mixed ({k_} frames shared, {len(srcs) - k_} own pass)"),
                                                 keypoints_near_frame=int(np.median(nfr)) if nfr else None, keypoints_far_frame_own=int(np.median(ffr)) if ffr else None, travel_ms_per_frame=round(1000 * float(np.mean(bt[1:])), 1) if len(bt) > 1 else None)
        kt = sorted(tr); late = [k for k in kt if k >= n - n // 3]; span = (kt[-1] - kt[0]) if kt else 0
        rate = theil_sen(kt, [tr[k][1] / tr[k][0] for k in kt]) if (len(kt) >= TRAVEL_RATE_MIN[0] and span >= TRAVEL_RATE_MIN[1]) else None
        slide = theil_sen(kt, [np.hypot(tr[k][2], tr[k][3]) for k in kt]) if rate is not None else None
        extra.update(travel_rate=None if rate is None else round(rate, 6), travel_rate_per_s=None if rate is None else round(rate * cfg.FPS, 4), slide_rate_per_s=None if slide is None else round(slide / H * cfg.FPS, 4),
                     travel_span=span, travel_late_frames=len(late), travel_per_frame=[[k, round(tr[k][1], 4), round(tr[k][0], 4), round(tr[k][2], 1), round(tr[k][3], 1)] for k in kt])
        if len(late) >= TRAVEL_LATE:
            extra.update(travel=round(float(np.median([tr[k][1] / tr[k][0] for k in late])), 4), travel_far=round(float(np.median([tr[k][0] for k in late])), 4), travel_near=round(float(np.median([tr[k][1] for k in late])), 4))
    if len(got) < 3: return None, {"measured": len(got), "lost": n, **extra}
    ks = sorted(got); par = np.array([[np.hypot(got[k][0, 0], got[k][1, 0]), np.arctan2(got[k][1, 0], got[k][0, 0]), got[k][0, 2], got[k][1, 2]] for k in ks]); x = np.array(ks, float) / max(1, n - 1)
    fit = np.stack([_curve(x, par[:, c_], n) for c_ in range(4)], 1)
    out = [np.float32([[s_ * np.cos(a_), -s_ * np.sin(a_), tx], [s_ * np.sin(a_), s_ * np.cos(a_), ty]]) for s_, a_, tx, ty in fit]
    c = np.array([W / 2, H / 2, 1.0]); sh = [float(np.hypot(*(m @ c - c[:2])) / W) for m in out]; sc = [float(np.hypot(m[0, 0], m[1, 0])) for m in out]
    return out, {"scale_end": round(sc[-1], 4), "scale_far": round(max(sc, key=lambda v: abs(np.log(v))), 4), "shift_far": round(max(sh), 4), "measured": len(ks), "lost": 0, **extra}


def moved(frames, ref=None):
    """How far the camera went in a clip, against its own first frame (or `ref`). -> the summary of camera_path, or
    {"measured": 0} when nothing could be matched."""
    _, info = camera_path(frames, frames[0] if ref is None else ref, step=max(4, len(frames) // 16)); return info


def _people(frame, fast=True):      # fast: the quicker matte network, for video frames; the still is read with the careful one
    """Where people are in a frame (soft, 0..1), a little wider than their outline so that hair, hands and the shadow at
    their feet stay the take's own."""
    m = compose.matte(frame, fast=fast)
    if m is None: return None
    solid = (m > 0.4).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(solid)
    keep = np.zeros_like(solid); big = [k for k in range(1, n) if st[k][4] >= 0.002 * solid.size]
    for k in big: keep[lab == k] = 1
    for k in range(1, n):      # a hand or a foot the matte cut loose from its body (an arm in deep shadow) still belongs to the person
        if k in big or st[k][4] < 0.0002 * solid.size: continue
        x, y, w, h = [int(v) for v in st[k][:4]]
        if any(x - 28 <= st[b][0] + st[b][2] and x + w + 28 >= st[b][0] and y - 28 <= st[b][1] + st[b][3] and y + h + 28 >= st[b][1] for b in big): keep[lab == k] = 1
    return keep


def hold_frames(frames, still, room=None, log=print, start_people=None, horizon=None, alive=None, detail="room", room_objects=True, force=False, keep=None):
    """-> (held frames, report). still: the start still at the frames' size (the camera is matched to it). room: the
    same view with nobody in it (what is put back). Without it the still itself is used, which is only right while
    nobody leaves the place the still has them in: where someone leans or steps away, the still would put them back
    where they were, and they would be in the picture twice (first closer take, 18 Nov 2026: the mother's head stayed
    behind as she leaned forward). start_people: uint8 mask of where the still has people (found with the matte when
    not given). Those places, and where people are now, are never put back: there the take's own pixels stay. The
    border the warp uncovers comes from the room too. Where a person is cut off by it (border_cut), the whole take is
    framed tighter (one view for every frame, see view_box) so that no such border is left in the picture; report
    "view", and "cut_by_border" for every side someone touched.
    horizon: the still's horizon row (share of its height, from the location's calibration; 0.5 when None, and the
    report says "horizon_assumed"). The camera is fitted again on far and on near features (camera_path): a camera
    that travelled through the place grows near things more than far ones, and cannot be taken back, however well
    one fit over the whole frame seems to match (the take fails, "travel_rate_per_s"); a camera that rose or tracked
    slides the near ground past the far background ("slide_rate_per_s"), and fails too. Separately and always, a share
    put back that climbs through the take fails it ("put_back_first_third", "put_back_last_third").
    alive: uint8 mask of the living parts of the picture (leaves, water, a fire, a screen; 0 elsewhere) or None. There
    the take's own pixels stay unless a mass changed: the difference is taken on both pictures blurred at ALIVE_SIGMA
    of the width, so leaves and ripples are not put back and a new object (or one that went) is. With no alive mask
    every frame is exactly what it was before these two rules (18 Nov 2026, proved on synthetic takes).
    detail: "room" (the default): where nobody is, nothing lives and the take's slow light agrees with the room's, each
    frame keeps its own slow part (blur at DETAIL_SIGMA: its light, flicker and soft shadows) and takes the room's fine
    detail, brought to the frame's exposure, instead of its own, which the video model softens as the take goes on.
    The weight is 0 on people now and where the still has them (the put-back guard, kept DETAIL_MARGIN px further off),
    in living parts and where the take was never rendered; it falls from 1 to 0 as the slow parts differ by 8 to 14 grey
    levels; it is feathered (sigma 6) and smoothed over frames as the put-back is. "take": the take's own detail
    everywhere, every frame as before. Without a room picture it does not run. Report "detail" and "detail_share" (the
    mean weight over the picture and the take).
    room_objects (19 Nov 2026): the matte takes a room object that touches a person for part of them (A01's rolled mat
    under the father's shoe: every changed pixel of it, frames 0 to 120, lay inside his matte, not in the strip round
    it), so it was never put back and turned into a dark ball. What the matte calls a person on the first held frames
    (0, 2 and 4, all three) where the still has nobody (its people grown ROOM_OBJ_OFF px) is a room object: it is left
    out of every frame's people, and there only ROOM_OBJ_GUARD px round people (not the 20 px strip) stay the take's.
    Report "room_objects_share" (of the picture) and "room_objects_put_back" (the median share of them put back).
    False: as before. force: the held frames are returned even when the take fails (for looking at; the report still
    says it failed).
    keep (19 Nov 2026, overscan): [x0, y0, w, h], the part of the picture the film shows, when the take was rendered on
    a WIDER cut of the staged picture than its frame (consistency.overscan). The camera is fitted and taken back on the
    whole wide picture, and the held frames are then cut to `keep`. Everything the hold judges is judged on that part:
    the share put back and its climb (MAX_REPAIR, CLIMB), whether someone is cut off by an uncovered border, and the
    tighter view (in `keep`'s own pixels, the frame the checks read); the wide picture's own shares are reported as
    "put_back_wide". A border the drift uncovers outside `keep` is never seen, so nobody standing in it costs a reframe."""
    H, W = frames[0].shape[:2]; ref = room if room is not None else still
    kx0, ky0, kw, kh = [int(v) for v in keep] if keep is not None else (0, 0, W, H); kx1, ky1 = kx0 + kw, ky0 + kh; ks_ = (slice(ky0, ky1), slice(kx0, kx1))
    if not (0 <= kx0 < kx1 <= W and 0 <= ky0 < ky1 <= H): raise ValueError(f"keep {keep} does not lie inside the {W}x{H} picture")
    if start_people is None:
        q0 = _people(still, fast=False); start_people = q0 if q0 is not None else np.zeros((H, W), np.uint8)
    start_people = (cv2.resize(start_people, (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    if alive is not None:
        alive = (cv2.resize(alive, (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        if not alive.any(): alive = None
    hz = 0.5 if horizon is None else float(horizon)
    Ms, info = camera_path(frames, still, horizon=hz, people=cv2.dilate(start_people, np.ones((41, 41), np.uint8)), alive=alive)      # (the still's people grown as the guard below grows them)
    info.update(horizon_y=round(hz, 4), horizon_assumed=horizon is None, alive=alive is not None, alive_share=round(float(alive.mean()), 4) if alive is not None else 0.0)
    if Ms is None:
        return None, {"ok": False, "problem": "the take could not be matched to its start still (too dark or too different): the camera cannot be held", **info}
    if info["scale_far"] < MAX_SCALE[0]:
        return None, {"ok": False, "problem": f"the camera pulled back x{info['scale_far']:.2f}: taking it back would enlarge the picture and blur it; render again", **info}
    if not MAX_SCALE[0] <= info["scale_far"] <= MAX_SCALE[1]:
        return None, {"ok": False, "problem": f"the camera went too far to take back (x{info['scale_far']} against the start still)", **info}
    n = len(frames); use_detail = detail == "room" and room is not None; WD = np.zeros((n, H, W), np.float16) if use_detail else None; refd = cv2.GaussianBlur(ref, (0, 0), DETAIL_SIGMA).astype(np.float32) if use_detail else None
    ones = np.full((H, W), 255, np.uint8); refb = cv2.GaussianBlur(ref, (0, 0), 3).astype(np.float32); sa = ALIVE_SIGMA * W; refa = cv2.GaussianBlur(ref, (0, 0), sa).astype(np.float32) if alive is not None else None; alive_sh = []
    inv = [cv2.invertAffineTransform(m) for m in Ms]; st = [cv2.warpAffine(frames[i], inv[i], (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for i in range(n)]
    keys = sorted(set(list(range(0, n, 2)) + [n - 1])); pk = {}      # people are looked for on every second frame; a frame between two takes both
    for k in keys:
        q = _people(st[k]); pk[k] = q if q is not None else np.zeros((H, W), np.uint8)
    robj = room_objects_of([pk[k] for k in keys[:3]], start_people) if room_objects else None
    pk_raw = dict(pk); ro_patches = []; ro_moved = []
    if robj is not None:
        for k in keys: pk[k] = pk[k] & (1 - robj)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(robj)      # each room object as the first held frame shows it: a frame where it SLID is not put back (it would stand there twice)
        for c_ in range(1, n_):
            x_, y_, w_, h_ = [int(v) for v in st_[c_][:4]]; m_ = 6; x0_, y0_, x1_, y1_ = max(0, x_ - m_), max(0, y_ - m_), min(W, x_ + w_ + m_), min(H, y_ + h_ + m_)
            ro_patches.append(((x0_, y0_, x1_, y1_), cv2.cvtColor(st[0][y0_:y1_, x0_:x1_], cv2.COLOR_BGR2GRAY)))
    near = cv2.dilate(robj, np.ones((2 * ROOM_OBJ_GUARD + 1,) * 2, np.uint8)) if robj is not None else None; ro_sh = []
    # ---- first pass: where each frame differs from the still, away from the people
    P, PN, CH, G, V, shares, inside, wshares, winside = [], [], np.zeros((n, H, W), np.uint8), [], [], [], [], [], []
    for i in range(n):
        valid = cv2.erode(cv2.warpAffine(ones, inv[i], (W, H), flags=cv2.INTER_NEAREST, borderValue=0), np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
        p = pk[i] if i in pk else cv2.bitwise_or(pk[max(k for k in keys if k < i)], pk[min(k for k in keys if k > i)])
        if robj is not None and _slid(st[i], ro_patches):      # the object moved (the camera slid the near ground): as before, the matte's word and the full strip
            ro_moved.append(i); p = pk_raw[i] if i in pk_raw else cv2.bitwise_or(pk_raw[max(k for k in keys if k < i)], pk_raw[min(k for k in keys if k > i)]); use_near = False
        else: use_near = near is not None
        # People now, people where the still has them, and the strip round both where shadows fall: the take's own,
        # always. (Where someone has left their place the take shows the room behind them as the model drew it. The
        # matte also misses parts of people now and then, a dark forearm in a dark room: where they stood at the
        # start is protected whatever the matte says, or the room would be painted over them.)
        guard = cv2.dilate(cv2.bitwise_or(p, start_people), np.ones((41, 41), np.uint8))
        if use_near:      # on a room object only a few px round people stay the take's (room_objects)
            gs = cv2.dilate(cv2.bitwise_or(p, start_people), np.ones((2 * ROOM_OBJ_GUARD + 1,) * 2, np.uint8)); guard = np.where(near > 0, gs, guard)
        bg = (guard == 0) & (valid > 0.5); g = np.ones(3, np.float32)
        if bg.sum() > 2000: g = np.array([float(np.clip(np.median((st[i][..., c][bg].astype(np.float32) + 6.0) / (ref[..., c][bg].astype(np.float32) + 6.0)), 0.5, 2.0)) for c in range(3)], np.float32)      # the still in this frame's exposure
        blur = cv2.GaussianBlur(st[i], (0, 0), 3); d = np.abs(blur.astype(np.float32) - np.clip(refb * g, 0, 255)).max(2)
        if alive is not None:      # living parts: only a difference that survives the wide blur (a mass that came or went) counts, with the same threshold
            d = np.where(alive > 0, np.abs(cv2.GaussianBlur(st[i], (0, 0), sa).astype(np.float32) - np.clip(refa * g, 0, 255)).max(2), d)
        ch = ((d > 26) & (guard == 0)).astype(np.uint8); ch = cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); ch = cv2.dilate(ch, np.ones((15, 15), np.uint8)); ch[guard > 0] = 0
        vi = valid > 0.5; wshares.append(float(ch.sum()) / max(1.0, float((guard == 0).sum()))); winside.append(float(ch[vi].sum()) / max(1.0, float(((guard == 0) & vi).sum())))      # inside: only where the take rendered: the border a push-in uncovers is the room's by design, not the place changing
        shares.append(float(ch[ks_].sum()) / max(1.0, float((guard[ks_] == 0).sum()))); inside.append(float(ch[ks_][vi[ks_]].sum()) / max(1.0, float(((guard[ks_] == 0) & vi[ks_]).sum())))      # what the film shows: the whole picture, or `keep` of an overscan
        if alive is not None: la = (alive > 0) & (guard == 0); alive_sh.append(float(ch[la].sum()) / max(1.0, float(la.sum())))
        if robj is not None and use_near: ro_sh.append(float(ch[robj > 0].sum()) / max(1.0, float(robj.sum())))
        CH[i] = ch; P.append(cv2.bitwise_or(p, start_people)); PN.append(p); G.append(g); V.append(valid)      # PN: people in THIS frame only (the border goes by them)
        if use_detail:      # where the frame may take the room's detail: away from people, living parts and the border, where the slow parts agree
            agree = np.clip((DETAIL_AGREE[1] - np.abs(cv2.GaussianBlur(st[i], (0, 0), DETAIL_SIGMA).astype(np.float32) - np.clip(refd * g, 0, 255)).max(2)) / (DETAIL_AGREE[1] - DETAIL_AGREE[0]), 0, 1)
            WD[i] = cv2.GaussianBlur(_detail_room(P[i], valid, alive) * agree, (0, 0), 6).astype(np.float16)
    # ---- what is put back must not flicker: a place that differs on one frame and not on the next (the difference sits
    # at the threshold) would blink between the take and the still. Each place is put back for as long as it differs
    # anywhere within a third of a second, and comes and goes over a few frames.
    w = 4; mx = np.stack([CH[max(0, i - w):i + w + 1].max(0) for i in range(n)]).astype(np.float32)
    ker = np.array([1, 2, 3, 4, 3, 2, 1], np.float32); ker /= ker.sum(); pad = np.concatenate([mx[:1]] * 3 + [mx] + [mx[-1:]] * 3); sm = sum(ker[j] * pad[j:j + n] for j in range(7))
    # ---- the border the warp uncovered (the take never rendered it) is filled from the room. Not the still: it has the
    # people where they started (P4_TURN, 18 Nov 2026: a woman cut off at mid-thigh turned and moved right, and the
    # bottom border showed a strip of her kurta from the still, her back at her start place, under her body as it was
    # now). The room is static, so this is exact where nobody is; the still only when there is no room picture. Where a
    # person of a frame stands in the border nothing fills it right: the room cuts her off with a strip of floor, and her
    # own edge pixels carried outward (the warp's BORDER_REPLICATE) made skin-coloured bars of her hands (P4_TURN, second
    # take). There the take is framed tighter instead: every border someone is cut off by is measured here, and cut away
    # below. Someone only NEAR a border is not cut by it and gets the room beside them, which is what is really there
    # (P1_NIGHT: the man's head 7 px below the top border, the mother's toes 5 px above the bottom one).
    dsh = []
    out, rim, hits = [], 0, [[], [], [], []]      # per side (top, bottom, left, right): how deep the border is where someone is cut off by it, on each frame they are
    for i in range(n):
        ab = np.clip(1.0 - cv2.GaussianBlur(V[i], (0, 0), 3), 0, 1)      # the border, blending a few pixels into the frame: from the room
        # Where the border's soft edge reaches into the frame, no room is blended over a person's own pixels: her mask
        # grown by the strip the put-back leaves round people (it also covers a sleeve the matte missed, P4_TURN first
        # take frame 60), taken to the frame and back with the warp's own replicate, so it runs out to the edge.
        pg = cv2.dilate(PN[i], np.ones((41, 41), np.uint8)); pe = cv2.warpAffine(cv2.warpAffine(pg, Ms[i], (W, H), flags=cv2.INTER_NEAREST, borderValue=0), inv[i], (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        keep = np.clip(cv2.GaussianBlur(cv2.bitwise_or(pg, pe).astype(np.float32), (0, 0), 3), 0, 1)
        ab *= 1 - keep * V[i]      # (the border itself stays the room's: where someone is cut off by it, it is cut away)
        a = np.clip(cv2.GaussianBlur(sm[i], (0, 0), 4), 0, 1); a[cv2.dilate(P[i], np.ones((9, 9), np.uint8)) > 0] = 0; a = np.clip(cv2.GaussianBlur(a, (0, 0), 1.5), 0, 1 - ab)      # what changed away from people: from the room
        base = st[i].astype(np.float32)
        if use_detail:      # the room's fine detail in place of the take's own, smoothed over frames as the put-back is, and never inside this frame's margin round people
            wd = sum(ker[j] * WD[min(n - 1, max(0, i + j - 3))].astype(np.float32) for j in range(7)) * cv2.GaussianBlur(_detail_room(P[i], V[i], alive), (0, 0), 6)
            wd[cv2.dilate(P[i], np.ones((49, 49), np.uint8)) > 0] = 0      # the feather's last thousandth too, over the guard and the 4 px a tighter view's resampling reaches: inside the guard every pixel stays the take's, exactly (B02 s1148, reframed x1.03: 1-level differences at the guard's edge otherwise)
            if alive is not None: wd[alive > 0] = 0      # and in living parts
            dsh.append(float(wd.mean()))
            rg = np.clip(ref.astype(np.float32) * G[i], 0, 255); base = base + wd[..., None] * ((rg - np.clip(refd * G[i], 0, 255)) - (base - cv2.GaussianBlur(st[i], (0, 0), DETAIL_SIGMA).astype(np.float32)))
        out.append(np.clip(base * (1 - a - ab)[..., None] + np.clip(ref.astype(np.float32) * G[i], 0, 255) * (a + ab)[..., None], 0, 255).astype(np.uint8))
        cx, cy = (inv[i] @ np.float32([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1]]))      # where the take's corners land: how wide the uncovered border is at its widest on each side
        wt, wb, wl, wr = [int(np.ceil(v)) + 3 if v > 0 else 0 for v in (max(cy[0], cy[1]), H - min(cy[2], cy[3]), max(cx[0], cx[2]), W - min(cx[1], cx[3]))]      # (+3: the valid mask is eroded by 2, and a pixel of rounding)
        rim = max(rim, int(np.ceil(max(cy[0] - ky0, cy[1] - ky0, ky1 - cy[2], ky1 - cy[3], cx[0] - kx0, cx[2] - kx0, kx1 - cx[1], kx1 - cx[3], 0))))      # how deep the border reaches into what the film shows
        if keep is not None: wt, wb, wl, wr = [max(0, v - m_) if v > 0 else 0 for v, m_ in ((wt, ky0), (wb, H - ky1), (wl, kx0), (wr, W - kx1))]
        for e, d_ in enumerate(border_cut(PN[i][ks_], V[i][ks_], (wt, wb, wl, wr))):
            if d_: hits[e].append((i, d_))
    reach = [max(d_ for _, d_ in h) if len(h) >= CUT_FRAMES else 0 for h in hits]      # a cut on one or two frames is a matte blip, not a person
    med = float(np.median(shares)); worst = float(np.max(shares)); t3 = n // 3; first, last = float(np.mean(shares[:t3])), float(np.mean(shares[n - t3:]))
    ifirst, ilast = float(np.mean(inside[:t3])), float(np.mean(inside[n - t3:]))      # the climb rule is judged inside the rendered area (a synthetic push to x1.20 climbed 4 -> 22 percent on its uncovered border alone, 18 Nov 2026); MAX_REPAIR still judges the whole share
    climb = ilast - ifirst > CLIMB and ilast > CLIMB_END; rs = info.get("travel_rate_per_s"); travelled = rs is not None and abs(rs) > TRAVEL_RATE_MAX; sl = info.get("slide_rate_per_s"); slid = sl is not None and sl > SLIDE_RATE_MAX
    rep = {"ok": med <= MAX_REPAIR, **info, "put_back_median": round(med, 4), "put_back_most": round(worst, 4), "put_back_first_third": round(first, 4), "put_back_last_third": round(last, 4),
           "put_back_inside": {"median": round(float(np.median(inside)), 4), "first_third": round(ifirst, 4), "last_third": round(ilast, 4)}, "climbing": bool(climb), "rim_px": rim, "view": None, "frames": len(out)}
    rep["detail"] = ("room" if use_detail else "take") if room is not None else None
    if use_detail: rep["detail_share"] = round(float(np.mean(dsh)), 4)
    if alive is not None: rep["alive_put_back"] = round(float(np.median(alive_sh)), 4)
    rep["room_objects_share"] = round(float(robj.mean()), 4) if robj is not None else (None if room_objects else "off")
    if robj is not None: rep["room_objects_put_back"] = round(float(np.median(ro_sh)), 4) if ro_sh else 0.0; rep["room_objects_slid_frames"] = len(ro_moved)
    if keep is not None:
        rep["keep"] = [kx0, ky0, kw, kh]; rep["rendered"] = [W, H]
        rep["put_back_wide"] = {"median": round(float(np.median(wshares)), 4), "first_third": round(float(np.mean(wshares[:t3])), 4), "last_third": round(float(np.mean(wshares[n - t3:])), 4),
                                "inside_first_third": round(float(np.mean(winside[:t3])), 4), "inside_last_third": round(float(np.mean(winside[n - t3:])), 4)}
    if info["scale_far"] < PULL_FLAG: rep["flags"] = [f"the camera pulled back x{info['scale_far']:.2f}: the people are enlarged by that much"]      # the median share of the living parts (people left out) that was put back
    if any(h for h in hits):
        rep["cut_by_border"] = {s_: {"frames": len(h), "first": h[0][0], "last": h[-1][0], "deepest_px": max(d_ for _, d_ in h)} for s_, h in zip(("top", "bottom", "left", "right"), hits) if h}
    if slid and not travelled:      # first: a take whose camera moved through the place is not one the hold can mend, whatever else it shows
        return (out if force else None), dict(rep, ok=False, frames=0, problem=f"the camera moved through the place (near ground slid {sl * 100:.1f} percent of the picture's height a second against the far background): it cannot be taken back; render again")
    if travelled:
        return (out if force else None), dict(rep, ok=False, frames=0, problem=f"the camera travelled (near things grew {rs * 100:.1f} percent a second against far things): a camera that moves through the place cannot be taken back; render again")
    if keep is not None: out = [f[ks_].copy() for f in out]      # what the film shows
    if any(reach):
        view = view_box(reach, kw, kh); rep["view"] = view; rep["reach"] = dict(zip(("top", "bottom", "left", "right"), reach))
        if view["zoom"] > MAX_VIEW:
            return (out if force else None), dict(rep, ok=False, frames=0, problem=f"someone stands in a border of {max(reach)} px that the camera's drift left uncovered: holding the take would mean cutting in x{view['zoom']:.2f} (more than {MAX_VIEW})")
        out = [apply_view(f, view) for f in out]
    if not rep["ok"]: rep["problem"] = f"the room changed in {med * 100:.0f}% of the picture away from the people (more than {MAX_REPAIR * 100:.0f}% is not put back): the take wandered from its start still"
    elif climb:      # always, travel measured or not: a room that changes more and more is a camera or a place that drifted
        return out if force else None, dict(rep, ok=False, frames=0, problem=f"the room kept changing more and more ({ifirst * 100:.0f} percent put back at the start, {ilast * 100:.0f} percent at the end, inside the picture the take rendered): the camera or the place drifted")
    return out, rep


def _slid(frame, patches):
    """Did a room object SLIDE in this held frame? Each object's patch of the first held frame is looked for within
    ROOM_OBJ_SLIP_SEARCH px; found (match >= 0.6, and 0.15 better than where it was) more than ROOM_OBJ_SLIP px away, it slid. An object that changed
    shape is not found and has not slid: that is what is put back."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); H, W = g.shape; r = ROOM_OBJ_SLIP_SEARCH
    for (x0, y0, x1, y1), t in patches:
        X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(W, x1 + r), min(H, y1 + r)
        if t.std() < 4 or Y1 - Y0 <= t.shape[0] or X1 - X0 <= t.shape[1]: continue
        res = cv2.matchTemplate(g[Y0:Y1, X0:X1], t, cv2.TM_CCOEFF_NORMED); _, v, _, (lx, ly) = cv2.minMaxLoc(res); v0 = float(res[y0 - Y0, x0 - X0])      # v0: the match where it was
        if v >= 0.6 and v - v0 > 0.15 and np.hypot(X0 + lx - x0, Y0 + ly - y0) > ROOM_OBJ_SLIP: return True      # found clearly better elsewhere (a plain patch matches everywhere about alike)
    return False


def room_objects_of(first, start_people):
    """Room objects the matte takes for part of a person: pixels it calls a person on every one of the first held frames
    (`first`, uint8 mattes) more than ROOM_OBJ_OFF px from where the still has people (its own exact masks), in pieces of
    at least ROOM_OBJ_MIN of the picture, grown by 2 px. -> uint8 mask, or None when there are none"""
    if not first: return None
    m = first[0].copy()
    for q in first[1:]: m &= q
    m[cv2.dilate(start_people, np.ones((2 * ROOM_OBJ_OFF + 1,) * 2, np.uint8)) > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k][4] >= ROOM_OBJ_MIN * m.size: keep[lab == k] = 1
    return cv2.dilate(keep, np.ones((5, 5), np.uint8)) if keep.any() else None


def _detail_room(people, valid, alive):
    """1 where a frame may take the room's fine detail: DETAIL_MARGIN px further from people (now and at the start) than
    the put-back guard, inside what the take rendered by as much, and outside living parts. float32"""
    m = (cv2.dilate(people, np.ones((41 + 2 * DETAIL_MARGIN,) * 2, np.uint8)) == 0) & (cv2.erode((valid > 0.5).astype(np.uint8), np.ones((2 * DETAIL_MARGIN + 1,) * 2, np.uint8)) > 0)
    if alive is not None: m &= cv2.dilate(alive, np.ones((2 * DETAIL_MARGIN + 1,) * 2, np.uint8)) == 0
    return m.astype(np.float32)


def border_cut(people, valid, widths):
    """Where a person's own pixels are cut off by the uncovered border on one frame: their matte (not grown) within
    CUT_NEAR px of an uncovered pixel along at least CUT_ALONG px of that side (a speck, or a corner that only touches,
    does not count). people: uint8 matte; valid: 1 where the frame has its own pixels; widths: how wide the border can
    be on each side (top, bottom, left, right). -> per side, how deep the border is where they are cut (px), or 0"""
    H, W = valid.shape; un = valid < 0.5
    if not un.any(): return [0, 0, 0, 0]
    ys, xs = np.nonzero((people > 0) & (cv2.dilate(un.astype(np.uint8), np.ones((2 * CUT_NEAR + 1,) * 2, np.uint8)) > 0))
    if not len(ys): return [0, 0, 0, 0]
    vb = ~un; wt, wb, wl, wr = widths
    first, last = vb.argmax(0), H - 1 - vb[::-1].argmax(0); left, right = vb.argmax(1), W - 1 - vb[:, ::-1].argmax(1)
    tb, lr = (xs >= wl) & (xs < W - wr), (ys >= wt) & (ys < H - wb)      # a side's own stretch, not the corners it shares
    out = []
    for m_, along, deep in (((ys < wt) & tb, xs, lambda a: first[a]), ((ys >= H - wb) & tb, xs, lambda a: H - 1 - last[a]), ((xs < wl) & lr, ys, lambda a: left[a]), ((xs >= W - wr) & lr, ys, lambda a: W - 1 - right[a])):
        u = np.unique(along[m_]); out.append(int(deep(u).max()) if len(u) >= CUT_ALONG else 0)
    return out


def view_box(reach, W, H, margin=2):
    """The one view a held take is framed to so that nobody is cut off by an uncovered border. reach: how deep the border
    is where someone is cut off by it (top, bottom, left, right, px; 0 = nobody). The largest rectangle of the film's shape
    inside what is left, centred in it as far as the shape allows, with `margin` px more off each side that was cut.
    -> {"x0", "y0", "w", "h", "zoom"} in pixels of the still (zoom = W / w)"""
    t, b, l, r = [v + margin if v else 0 for v in reach]; aw, ah = W - l - r, H - t - b
    if aw * H > ah * W: h = float(ah); w = h * W / H
    else: w = float(aw); h = w * H / W
    return {"x0": round(l + (aw - w) / 2, 2), "y0": round(t + (ah - h) / 2, 2), "w": round(w, 2), "h": round(h, 2), "zoom": round(W / w, 2)}


def apply_view(img, view):
    """A picture cut to a view (see view_box) and enlarged back to its own size, with the same interpolation the hold
    uses: a held take's frames, or the still they are compared with."""
    H, W = img.shape[:2]; sx, sy = W / view["w"], H / view["h"]
    return cv2.warpAffine(img, np.float32([[sx, 0, -sx * view["x0"]], [0, sy, -sy * view["y0"]]]), (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def view_of(clip):
    """The view a held take was framed to (clips/_raw/<name>.hold.json), or None when it was not reframed or not held."""
    p = pathlib.Path(clip); j = p.parent / "_raw" / (p.stem + ".hold.json")
    if not j.exists(): return None
    try: return json.loads(j.read_text()).get("view") or None
    except (OSError, ValueError): return None


def hold_clip(src, still, dst, log=print, room=None, people=None, horizon=None, alive=None, detail="room", room_objects=True, force=False, keep=None):
    """The take `src`, held on its start still, written to `dst` (sound copied). room: picture of the same view with
    nobody in it (path); horizon: the still's horizon row (share of its height); alive: the living parts of the
    picture (a path or a uint8 array, 0 elsewhere); detail: "room" or "take"; room_objects, force: see hold_frames
    (force writes `dst` even for a take that fails, to be looked at; the report still says it failed). keep: see
    hold_frames (an overscan take: `still`, `room`, `people` and `alive` are the wide pictures, `dst` is cut to keep). -> report"""
    from .heavy import heavy
    t = time.time(); cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS; frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    if len(frames) < 9: return {"ok": False, "problem": "the take has no frames"}
    H, W = frames[0].shape[:2]; ref = cv2.resize(cv2.imread(str(still)), (W, H), interpolation=cv2.INTER_AREA)
    rm = cv2.resize(cv2.imread(str(room)), (W, H), interpolation=cv2.INTER_AREA) if (room is not None and pathlib.Path(room).exists()) else None
    sp = cv2.imread(str(people), cv2.IMREAD_GRAYSCALE) if (people is not None and pathlib.Path(people).exists()) else None
    al = alive if (alive is None or isinstance(alive, np.ndarray)) else (cv2.imread(str(alive), cv2.IMREAD_GRAYSCALE) if pathlib.Path(alive).exists() else None)
    with heavy("cpu", log):
        out, rep = hold_frames(frames, ref, rm, log, sp, horizon=horizon, alive=al, detail=detail, room_objects=room_objects, force=force, keep=keep)
    rep["put_back_from"] = "the room without people" if rm is not None else "the start still"
    if out is None or not (rep.get("ok") or force):
        log(f"[hold] {pathlib.Path(src).name}: NOT held: {rep.get('problem')}"); return rep
    tmp = pathlib.Path(dst).with_suffix(".v.mp4"); H, W = out[0].shape[:2]
    ff = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    for fr in out: ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait()
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(tmp), "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", str(dst)], check=True); tmp.unlink()
    rep["seconds"] = round(time.time() - t, 1)
    fr_ = f", framed x{rep['view']['zoom']:.2f} tighter so that nobody stands in an uncovered border" if rep.get("view") else ""
    tv_ = f"near against far {rep['travel_rate_per_s'] * 100:+.1f}% a second in size, {rep['slide_rate_per_s'] * 100:.1f}% of the height a second in place" if rep.get("travel_rate_per_s") is not None else f"travel not measured ({rep.get('travel_frames', 0)} frames)"
    log(f"[hold] {pathlib.Path(dst).name}: camera taken back (it had gone x{rep['scale_far']}, {rep['shift_far'] * 100:.1f}% of the width, {tv_}){fr_}, {rep['put_back_median'] * 100:.1f}% of the room put back{'' if rm is not None else ' from the still'} (most {rep['put_back_most'] * 100:.1f}%; {rep['put_back_first_third'] * 100:.1f}% in the first third, {rep['put_back_last_third'] * 100:.1f}% in the last){', living parts kept' if rep.get('alive') else ''}{f", the room's detail on {rep['detail_share'] * 100:.0f}% of the picture" if rep.get('detail') == 'room' else ''}, {rep['seconds']}s")
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3:
        print(__doc__); sys.exit(2)
    opt = lambda k: a[a.index(k) + 1] if k in a else None; pos = [x for i, x in enumerate(a) if not x.startswith("--") and not (i and a[i - 1].startswith("--"))]
    r = hold_clip(pos[0], pos[1], pos[2], room=pos[3] if len(pos) > 3 else None, people=opt("--people"), horizon=float(opt("--horizon")) if opt("--horizon") else None, alive=opt("--alive"),
                  room_objects="--no-room-objects" not in a, force="--force" in a); print("JSON:" + json.dumps(r)); sys.exit(0 if r.get("ok") else 1)
