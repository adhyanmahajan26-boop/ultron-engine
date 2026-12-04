"""Hand and finger checks on stills and takes.

What it can and cannot see (measured on the Munh Dikhai stills):
  * It counts well-formed hands. More hands than 2 per person in frame = an extra limb (the A13 failure).
  * A hand that the shot needs but the detector cannot find, or finds with low confidence or with impossible finger
    proportions, is usually a malformed hand (the detector found no hand at all in the three-handed necklace still).
    Those are FLAGGED for the visual review with a zoomed crop, not silently passed.
  * A hand that is fine at the start and melts during the take shows up as flicker: detected in the first frames, lost
    or deformed later (the B22 failure).
It does not prove a hand is perfect; the per-scene visual review is the final word on anatomy.
"""
import json, subprocess, tempfile, os, pathlib
import numpy as np, cv2
from . import cfg

FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def detect(paths):
    """-> {path: [hand, ...]} via the mediapipe worker."""
    paths = [str(p) for p in paths]
    if not paths:
        return {}
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as t:
        out = t.name
    env = dict(os.environ, HAND_MODEL=cfg.HAND_MODEL)
    r = subprocess.run([cfg.HAND_PY, str(pathlib.Path(__file__).with_name("hands_worker.py")), out, *paths], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError("hands worker failed: " + r.stderr[-400:])
    d = json.load(open(out)); os.unlink(out)
    return d


def geometry(hand):
    """Finger-length plausibility. -> (ok, detail). Lengths are relative to the palm (wrist -> middle knuckle)."""
    p = np.array(hand["pts"], dtype=np.float32)
    palm = np.linalg.norm(p[9] - p[0]) + 1e-6
    lens = [sum(float(np.linalg.norm(p[b] - p[a])) for a, b in zip(f[:-1], f[1:])) / palm for f in FINGERS]
    lo, hi = cfg.T["finger_ratio"]
    rel = [l / (lens[2] + 1e-6) for l in lens]
    bad = [i for i, r in enumerate(rel) if not (lo <= r <= hi)]
    spread = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1])) / (palm * palm)
    if spread < 0.15:
        bad.append("collapsed")
    return (not bad), {"rel": [round(float(x), 2) for x in rel], "bad": bad}


def judge(frames_hands, hands_max, hands_expected, count=None):
    """frames_hands: list (per sampled frame, in time order) of hand lists.
    hands_max: most hands that may be visible (2 per person in frame). hands_expected: the shot is about hands.
    count: how many well-formed hands the shot must show (hand close-ups). The landmark model reports only hands it can
    fit, so a three-handed or melting close-up shows up as "found 1, needs 2", not as "found 3".
    -> (fails, flags, stats). fails reject the take; flags send it to the visual review."""
    fails, flags = [], []
    counts = [len(h) for h in frames_hands]
    n = len(frames_hands)
    if not n:
        return fails, flags, {}
    over = [i for i, c in enumerate(counts) if c > hands_max]
    if len(over) >= max(1, round(0.25 * n)):
        fails.append(f"extra hands: {max(counts)} visible, at most {hands_max} allowed ({len(over)}/{n} frames)")
    elif over:
        flags.append(f"possible extra hand in {len(over)}/{n} frames")
    confs = [h["score"] for fh in frames_hands for h in fh]
    geo_bad = sum(1 for fh in frames_hands for h in fh if not geometry(h)[0])
    seen = sum(1 for c in counts if c > 0)
    stats = {"hands_per_frame": counts, "conf_mean": round(float(np.mean(confs)), 2) if confs else None, "geo_bad": geo_bad, "seen": seen}
    if confs and np.mean(confs) < cfg.T["hand_conf"]:
        flags.append(f"hands look malformed (mean confidence {np.mean(confs):.2f})")
    if confs and geo_bad >= max(2, round(0.3 * len(confs))):
        flags.append(f"finger proportions off in {geo_bad}/{len(confs)} detections")
    if hands_expected:
        if seen == 0:
            flags.append("shot needs hands but no well-formed hand was found in any frame")
        elif seen / n < 1 - cfg.T["hand_flicker"]:
            flags.append(f"hands lost in {n - seen}/{n} frames (melting or leaving frame)")
    if count is not None:
        wrong = [c for c in counts if c != count]
        if len(wrong) > 0.4 * n:
            common = max(set(counts), key=counts.count)
            flags.append(f"shot needs {count} well-formed hand(s); the detector found {common} in most frames ({len(wrong)}/{n} frames off): malformed, merged, extra or missing hands")
    if counts[0] > 0 and n >= 4:
        tail = counts[n // 2:]
        if hands_expected and sum(1 for c in tail if c == 0) > len(tail) // 2:
            flags.append("hands present at the start but gone in the second half (melting)")
    return fails, flags, stats


def unexplained_skin(frame, hand_list, face_boxes=()):
    """Skin-coloured blobs that no detected hand or face accounts for.

    The landmark model only reports hands it can fit; a third or half-melted hand is simply not reported (it found one
    hand in the three-handed necklace still). So we take the skin colour from the hands (or face) it did find, look
    for other blobs of that colour of hand size, and report them. Warm wood or brass can trigger it, which is why this
    only raises a FLAG for the visual review. -> (count, boxes)"""
    H, W = frame.shape[:2]
    ycc = cv2.cvtColor(cv2.GaussianBlur(frame, (0, 0), 1.5), cv2.COLOR_BGR2YCrCb).astype(np.float32)
    known = np.zeros((H, W), np.uint8); samples = []
    for h in hand_list:
        hull = cv2.convexHull(np.array(h["pts"], np.float32)).astype(np.int32)
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, hull, 255)
        px = ycc[m > 0]
        if len(px) > 30:
            samples.append(px)
        x0, y0, x1, y1 = h["box"]; gw, gh = 0.45 * (x1 - x0), 0.45 * (y1 - y0)
        cv2.rectangle(known, (int(x0 - gw), int(y0 - gh)), (int(x1 + gw), int(y1 + gh)), 255, -1)
    for (x0, y0, x1, y1) in face_boxes:
        w, hh = x1 - x0, y1 - y0
        if not samples:
            px = ycc[int(max(0, y0 + 0.35 * hh)):int(y1 - 0.2 * hh), int(max(0, x0 + 0.25 * w)):int(x1 - 0.25 * w)].reshape(-1, 3)
            if len(px) > 30:
                samples.append(px)
        cv2.rectangle(known, (int(x0 - 0.6 * w), int(y0 - 0.6 * hh)), (int(x1 + 0.6 * w), int(y1 + 1.6 * hh)), 255, -1)
    if not samples:
        return 0, []
    px = np.concatenate(samples); mu = np.median(px, 0); sd = np.maximum(px.std(0), [18, 4, 4])
    d = np.abs(ycc - mu) / sd
    skin = ((d[..., 1] < 2.2) & (d[..., 2] < 2.2) & (d[..., 0] < 2.5) & (ycc[..., 0] > 35)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    ref_area = np.median([(h["box"][2] - h["box"][0]) * (h["box"][3] - h["box"][1]) for h in hand_list]) if hand_list else 0.012 * H * W
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin); out = []
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if area < 0.35 * ref_area or area > 0.35 * H * W:
            continue
        comp = lab == i
        if (known[comp] > 0).mean() > 0.35:      # belongs to a detected hand, its forearm, or a face / neck
            continue
        fill = area / float(w * hh)
        if fill < 0.25:
            continue
        out.append([int(x), int(y), int(x + w), int(y + hh)])
    return len(out), out
