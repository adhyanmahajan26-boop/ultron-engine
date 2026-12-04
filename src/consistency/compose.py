"""Literal compositing of locked masters: cut the character out of the grey-backdrop master and place it on the
locked location plate. The scene still then starts from real master pixels (the face that was approved, the room that
was approved) and the edit model only has to relight and adjust the pose, a small edit that keeps identity high.
Measured: a two-reference "put this person in that room" edit held identity at 0.42-0.51; master cut-out + relight
holds it far better. No segmentation model is needed: the key master has a flat backdrop, so GrabCut is enough.
"""
import numpy as np, cv2
from . import cfg, faces


def cutout(img_path, out_path):
    """Grey-backdrop portrait -> BGRA cut-out.
    The backdrop is modelled as a smooth surface (quadratic fit to the top and side borders, in Lab), every pixel that
    differs from it in colour or brightness is the figure, and GrabCut only refines the edge band. Plain GrabCut from
    a face seed threw away a dark saree against the dark-grey backdrop, so the key comes first."""
    im = faces.read(img_path); H, W = im.shape[:2]
    fs = faces.detect(im)
    if not fs:
        raise RuntimeError(f"no face in key master {img_path}")
    x0, y0, x1, y1 = fs[0]["box"]; fw = x1 - x0
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); xn, yn = xx / W - 0.5, yy / H - 0.5
    border = np.zeros((H, W), bool); bw = max(16, W // 40)
    border[:bw, :] = True; border[:int(H * 0.8), :bw] = True; border[:int(H * 0.8), -bw:] = True
    border[:, int(max(0, x0 - 1.2 * fw)):int(min(W, x1 + 1.2 * fw))] &= (yy < max(4, y0 - 1.1 * fw))[:, int(max(0, x0 - 1.2 * fw)):int(min(W, x1 + 1.2 * fw))]
    A = np.stack([np.ones_like(xn), xn, yn, xn * yn, xn * xn, yn * yn], -1)
    coef, *_ = np.linalg.lstsq(A[border], lab[border], rcond=None)
    model = A @ coef
    d = np.sqrt(0.35 * (lab[..., 0] - model[..., 0]) ** 2 + (lab[..., 1] - model[..., 1]) ** 2 + (lab[..., 2] - model[..., 2]) ** 2)
    resid = d[border]; thr = max(7.0, float(np.percentile(resid, 99)) * 1.6)
    m = (d > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        keep = lab_[int((y0 + y1) / 2), int((x0 + x1) / 2)]
        if keep == 0:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab_ == keep, 255, 0).astype(np.uint8)
    inv = cv2.bitwise_not(m); n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n2):      # holes inside the figure
        x, y, w_, h_, area = st2[i]
        if x > 0 and y > 0 and x + w_ < W and y + h_ < H:
            m[lab2 == i] = 255
    # GrabCut on the edge band only
    k = np.ones((13, 13), np.uint8); sure_fg = cv2.erode(m, k); sure_bg = cv2.dilate(m, k) == 0
    mask = np.full((H, W), cv2.GC_PR_FGD, np.uint8); mask[m == 0] = cv2.GC_PR_BGD
    mask[sure_fg > 0] = cv2.GC_FGD; mask[sure_bg] = cv2.GC_BGD
    bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(im, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        a = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        a = m
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((3, 3), np.uint8)), (0, 0), 1.4)
    cv2.imwrite(str(out_path), np.dstack([im, a]))
    return out_path


MATTES = [("birefnet-general-lite.onnx", 1024, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),      # file, input size, mean, std, sigmoid on the output
          ("isnet-general-use.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
          ("u2net.onnx", 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), False)]
_matte_sess = {}


def matte(im, fast=False):
    """Figure-from-background matte by a segmentation network that is already on this machine (the first of MATTES found
    in ~/.u2net or in $ULTRON_MATTE_DIR; nothing is downloaded). Colour alone cannot cut a grey t-shirt from a grey
    backdrop or pale trousers from a lit floor. im: BGR uint8 -> float alpha 0..1 at the picture's size, or None when no
    network is installed. Runs on the CPU."""
    import os, pathlib
    for name, size, mean, std, sig in ([MATTES[1], MATTES[0], MATTES[2]] if fast else MATTES):      # fast: isnet first (0.5 s a frame against 2.5 s, 96% the same area on a night interior)
        for root in (os.environ.get("ULTRON_MATTE_DIR"), str(pathlib.Path.home() / ".u2net")):
            pth = pathlib.Path(root) / name if root else None
            if pth is None or not pth.exists(): continue
            try:
                if name not in _matte_sess:
                    import onnxruntime as ort
                    _matte_sess[name] = ort.InferenceSession(str(pth), providers=["CPUExecutionProvider"])
                se = _matte_sess[name]; H, W = im.shape[:2]
                x = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
                x = ((x - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)[None].astype(np.float32)
                y = np.squeeze(se.run(None, {se.get_inputs()[0].name: x})[0]).astype(np.float32)
                if y.ndim == 3: y = y[0]
                if sig: y = 1.0 / (1.0 + np.exp(-y))
                y = (y - y.min()) / max(1e-6, float(y.max() - y.min()))
                return cv2.resize(y, (W, H), interpolation=cv2.INTER_LINEAR)
            except Exception:
                continue
    return None


def cutout_full(img_path, out_path):
    """Full-length figure on a plain studio backdrop -> BGRA cut-out, cropped to nothing (same canvas). Works for a back
    view too (no face needed). The backdrop is modelled from the top and side borders, which a standing figure does
    not touch; everything that differs from it is the figure; GrabCut refines the edge band; a soft floor shadow under
    the feet is cut away by keeping only what is clearly not backdrop below the ankles.
    -> {"box": [x0, y0, x1, y1] of the figure in pixels, "touches": [top, bottom, left, right] booleans}"""
    im = faces.read(img_path); H, W = im.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); xn, yn = xx / W - 0.5, yy / H - 0.5
    border = np.zeros((H, W), bool); bw = max(12, W // 28); border[:max(8, H // 60), :] = True; border[:, :bw] = True; border[:, -bw:] = True
    A = np.stack([np.ones_like(xn), xn, yn, xn * yn, xn * xn, yn * yn], -1)
    coef, *_ = np.linalg.lstsq(A[border], lab[border], rcond=None); model = A @ coef
    # A studio backdrop and its floor are neutral grey and differ from each other only in brightness (a lit patch of
    # floor, a soft shadow under the feet); a person differs in COLOUR as well. So brightness counts for little here.
    # With brightness weighted as in the head-and-shoulders cut-out, a lit floor patch pushed the threshold up to where
    # pale trousers standing in their own shadow fell under it and were cut away (Flat 1104, NAINA night, 17 Nov 2026).
    d = np.sqrt(0.12 * (lab[..., 0] - model[..., 0]) ** 2 + (lab[..., 1] - model[..., 1]) ** 2 + (lab[..., 2] - model[..., 2]) ** 2)
    thr = float(np.clip(np.percentile(d[border], 97) * 1.35, 6.0, 13.0))
    m = (d > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        raise RuntimeError(f"no figure found against the backdrop in {img_path}")
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])); m = np.where(lab_ == keep, 255, 0).astype(np.uint8)
    inv = cv2.bitwise_not(m); n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n2):      # holes inside the figure (but not the gap between the legs, which touches nothing either: keep gaps wider than a hand)
        x, y, w_, h_, area = st2[i]
        if x > 0 and y > 0 and x + w_ < W and y + h_ < H and area < 0.0015 * W * H: m[lab2 == i] = 255
    k = np.ones((11, 11), np.uint8); sure_fg = cv2.erode(m, k); sure_bg = cv2.dilate(m, k) == 0
    mask = np.full((H, W), cv2.GC_PR_FGD, np.uint8); mask[m == 0] = cv2.GC_PR_BGD; mask[sure_fg > 0] = cv2.GC_FGD; mask[sure_bg] = cv2.GC_BGD
    try:
        bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64); cv2.grabCut(im, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        a = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        a = m
    a = np.maximum(a, sure_fg)      # GrabCut may refine the edge band, never take away what is clearly not backdrop
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
    mt = matte(im)
    if mt is not None:      # a segmentation network decides, when one is installed: it keeps a grey shirt whole and leaves the floor out
        nm = (mt > 0.5).astype(np.uint8); nn, nl, ns, _ = cv2.connectedComponentsWithStats(nm)
        if nn > 1:
            big = 1 + int(np.argmax(ns[1:, cv2.CC_STAT_AREA])); only = (nl == big)
            if 0.03 < float(only.mean()) < 0.75:      # a sane figure: otherwise the colour cut above stands
                a = np.clip(mt * 255.0, 0, 255).astype(np.uint8); a[~cv2.dilate(only.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] = 0
    ys, xs = np.where(a > 60)
    if not len(ys):
        raise RuntimeError(f"the cut-out of {img_path} came out empty")
    cv2.imwrite(str(out_path), np.dstack([im, a]))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return {"box": [x0, y0, x1, y1], "touches": [bool(y0 <= 2), bool(y1 >= H - 3), bool(x0 <= 2), bool(x1 >= W - 3)], "size": [W, H]}


def coverage(rgba_path):
    """Share of the frame the cut-out covers and whether it reaches the bottom edge (a waist-up figure must)."""
    a = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)[..., 3] > 127
    return float(a.mean()), float(a[-8:, :].mean())


def place(plate_path, rgba_path, out_path, crop=(0.0, 0.0, 1.0, 1.0), blur=0.0, scale=1.0, x=0.5, y=1.0,
          gain=1.0, tint=0.0, flip=False, w=cfg.W, h=cfg.H):
    """plate crop (normalised x0,y0,x1,y1) becomes the background; the cut-out is scaled (1.0 = frame height),
    centred at x (0..1) with its bottom at y (1.0 = frame bottom); gain/tint match it roughly to the scene light."""
    plate = faces.read(plate_path); PH, PW = plate.shape[:2]
    cx0, cy0, cx1, cy1 = crop
    bg = cv2.resize(plate[int(cy0 * PH):int(cy1 * PH), int(cx0 * PW):int(cx1 * PW)], (w, h), interpolation=cv2.INTER_LANCZOS4)
    if blur > 0:
        bg = cv2.GaussianBlur(bg, (0, 0), blur)
    fg = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if flip:
        fg = fg[:, ::-1]
    ys, xs = np.where(fg[..., 3] > 20)
    fg = fg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    r = scale * h / fg.shape[0]
    fg = cv2.resize(fg, (max(1, round(fg.shape[1] * r)), max(1, round(fg.shape[0] * r))), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LANCZOS4)
    fh, fw = fg.shape[:2]; left = round(x * w - fw / 2); top = round(y * h - fh)
    canvas = bg.astype(np.float32)
    X0, Y0 = max(0, left), max(0, top); X1, Y1 = min(w, left + fw), min(h, top + fh)
    sub = fg[Y0 - top:Y1 - top, X0 - left:X1 - left].astype(np.float32)
    rgb = sub[..., :3] * gain
    if tint > 0:
        mean = bg.reshape(-1, 3).mean(0); rgb = rgb * (1 - tint) + rgb * (mean / (mean.mean() + 1e-6)) * tint
    a = sub[..., 3:4] / 255.0
    canvas[Y0:Y1, X0:X1] = canvas[Y0:Y1, X0:X1] * (1 - a) + np.clip(rgb, 0, 255) * a
    cv2.imwrite(str(out_path), np.clip(canvas, 0, 255).astype(np.uint8))
    return out_path
