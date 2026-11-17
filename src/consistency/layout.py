"""Layout control: a take that follows a grey layout clip, frame by frame.

Model: Lightricks "LTX-2.5 22B IC-LoRA Layout to Render" (1.31 GB, in ~/jstest/work/ltx/extra25). Give it
  a layout   a grey clip that carries the camera move, the framing and where things are and how they move:
             a Blender / Unreal viewport ("clay") render or a blocky playblast of simple shapes, OR filmed footage
             turned grey and texture-free (`clay`), which is how a filmed performance is copied (motion transfer);
  a start    the shot's ordinary start still (never the grey frame itself): it sets who is in the shot and how it looks.
It returns a shot that moves like the layout and looks like the still. Measured 16 Nov 2026 (a 3-second flinch copied
onto another character): movement match 0.84 against 0.44 for keyframe-only transfer, head within 0.5% of the frame
width, clothes steady. It keeps what the start still gives it, so identity is only as good as that still.

In a scene file, on any shot:
  "control": "blockouts/corridor_walk.mp4"     absolute, or relative to the film folder
  "control_from": "footage"                    only when the clip is filmed footage, not a grey layout
  "control_strength": 1.0
`consistency.takes` conforms the clip to the shot (frame size, 24 fps, exactly the shot's frame count), renders with
`ltx-2-mlx ic-lora`, and take QC adds one check: the take's movement must follow the layout.

usage: python -m consistency.layout status
       python -m consistency.layout clay  IN.mp4 OUT.mp4 [--frames 121]      filmed footage -> grey layout clip
       python -m consistency.layout check LAYOUT.mp4 TAKE.mp4                how well a take follows a layout
"""
import hashlib, json, pathlib, subprocess, sys
import numpy as np, cv2
from . import cfg

LORA = cfg.LTX / "extra25" / "ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors"


def available():
    return LORA.exists()


def clay(img):
    """A filmed frame made to look like a grey 3D viewport render: no colour, no fine texture, mid-grey shading."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    for _ in range(2): g = cv2.bilateralFilter(g, 9, 40, 9)
    g = cv2.normalize(g.astype(np.float32), None, 60, 215, cv2.NORM_MINMAX)
    return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _read(p):
    cap = cv2.VideoCapture(str(p)); fps = cap.get(cv2.CAP_PROP_FPS) or float(cfg.FPS); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release()
    return fr, fps


def _fit(img, w, h):
    H, W = img.shape[:2]; s = max(w / W, h / H); r = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w]


def conform(src, out, frames, w=None, h=None, footage=False, start=0.0):
    """Any clip -> a layout clip the model can take: w x h, 24 fps, exactly `frames` frames (the last frame is held if the
    source is a little short; a source much shorter than the shot is an error). footage=True also makes it grey."""
    w, h = w or cfg.W, h or cfg.H; fr, fps = _read(src)
    if not fr:
        raise ValueError(f"layout clip {src} could not be read")
    a = int(round(start * fps)); need = (frames - 1) / cfg.FPS * fps
    if len(fr) - a < 0.85 * need:
        raise ValueError(f"layout clip {pathlib.Path(src).name} is {(len(fr) - a) / fps:.2f}s long, the shot needs {frames / cfg.FPS:.2f}s")
    seq = [_fit(fr[min(len(fr) - 1, a + int(round(i / cfg.FPS * fps)))], w, h) for i in range(frames)]
    if footage: seq = [clay(f) for f in seq]
    out = pathlib.Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([cfg.FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(cfg.FPS), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for f in seq: p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0 or not out.exists():
        raise ValueError(f"could not write the layout clip {out}")
    return out


def source(scene, shot):
    p = pathlib.Path(shot["control"]).expanduser()
    return p if p.is_absolute() else (scene.P / p)


def signature(scene, shot):
    """What a take depends on from its layout: the clip's bytes, how it is conformed, and the strength."""
    src = source(scene, shot)
    h = hashlib.sha1(src.read_bytes()).hexdigest()[:12] if src.exists() else "missing"
    return f"{h}|{shot.get('control_from', 'layout')}|{shot.get('control_strength', 1.0)}|{shot.get('control_start', 0.0)}"


def prepare(scene, shot, log=print):
    """-> path of the conformed layout clip for this shot (made once per source clip and frame count)."""
    src = source(scene, shot)
    if not src.exists():
        raise ValueError(f"layout clip not found: {src}")
    if not available():
        raise ValueError(f"the layout-control model is not installed ({LORA})")
    sig = hashlib.sha1((signature(scene, shot) + f"|{shot['frames']}|{cfg.W}x{cfg.H}").encode()).hexdigest()[:8]
    out = scene.D / "stills" / f"_control_{shot['id']}_{sig}.mp4"
    if not out.exists():
        conform(src, out, shot["frames"], footage=shot.get("control_from") == "footage", start=float(shot.get("control_start", 0.0)))
        log(f"[layout] {shot['id']}: {src.name} conformed to {shot['frames']} frames at {cfg.W}x{cfg.H}" + (" and made grey" if shot.get("control_from") == "footage" else ""))
    return out


def follow(layout_frames, take_frames):
    """How well a take's movement follows its layout: agreement of optical-flow direction where the layout moves
    (1 = the same movement, 0 = unrelated). None when the layout hardly moves (nothing to follow)."""
    n = min(len(layout_frames), len(take_frames))
    g = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
    agree, wsum, moving = 0.0, 0.0, 0
    for i in range(0, n - 4, 4):
        fa = cv2.calcOpticalFlowFarneback(g(layout_frames[i]), g(layout_frames[i + 4]), None, 0.5, 3, 21, 3, 5, 1.2, 0)
        fb = cv2.calcOpticalFlowFarneback(g(take_frames[i]), g(take_frames[i + 4]), None, 0.5, 3, 21, 3, 5, 1.2, 0)
        fa, fb = cv2.blur(fa, (9, 9)), cv2.blur(fb, (9, 9)); ma = np.linalg.norm(fa, axis=2); mb = np.linalg.norm(fb, axis=2)
        m = ma > max(0.6, np.percentile(ma, 70))
        if m.sum() < 40 or float(ma[m].mean()) < 1.0: continue      # under 1 px at 160x90 over 4 frames is drift and flow noise, not a move
        cos = (fa * fb).sum(axis=2)[m] / (ma[m] * mb[m] + 1e-6); moving += 1
        agree += float(np.clip(cos, -1, 1).mean()) * float(ma[m].mean()); wsum += float(ma[m].mean())
    steps = max(0, (n - 4 + 3) // 4); enough = moving >= max(3, int(0.12 * steps))      # a move in two or three steps of thirty is not a layout to follow
    return {"movement_match": round(agree / wsum, 2) if (wsum and enough) else None, "moving_steps": moving, "steps": steps, **({} if enough or not moving else {"note": "the layout hardly moves: nothing to follow"})}


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    if a[0] == "status":
        print("JSON:" + json.dumps({"installed": available(), "model": str(LORA), "size_gb": round(LORA.stat().st_size / 1e9, 2) if available() else None}))
    elif a[0] == "clay" and len(a) >= 3:
        fr, fps = _read(a[1]); n = int(a[a.index("--frames") + 1]) if "--frames" in a else 8 * max(1, int((len(fr) / fps * cfg.FPS - 1) // 8)) + 1
        print(conform(a[1], a[2], n, footage=True))
    elif a[0] == "check" and len(a) >= 3:
        L, _ = _read(a[1]); T, _ = _read(a[2]); print("JSON:" + json.dumps(follow([_fit(f, cfg.W, cfg.H) for f in L], T)))
    else:
        print(__doc__); sys.exit(2)
