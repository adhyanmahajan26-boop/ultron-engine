"""Image edits through mlx-serve (Mage-Flow Edit Turbo). Every scene still is an EDIT of locked masters."""
import base64, pathlib, subprocess, time
import httpx
from . import cfg
from .heavy import heavy


def fit(src, dst, w=cfg.W, h=cfg.H):
    """Centre-crop + scale to the working frame size."""
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(src), "-vf",
                    f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-frames:v", "1", str(dst)], check=True)


def edit(refs, prompt, out, size=f"{cfg.W}x{cfg.H}", seed=None, steps=None, log=print):
    """refs: list of image paths (first = the image being edited, the rest = extra references). -> out path"""
    files = [("model", (None, cfg.EDIT_MODEL)), ("prompt", (None, prompt)), ("size", (None, size))]
    if seed is not None:
        files.append(("seed", (None, str(seed))))
    if steps:
        files.append(("steps", (None, str(steps))))
    for r in refs:
        r = pathlib.Path(r)
        files.append(("image[]", (r.name, r.read_bytes(), "image/png")))
    t = time.time()
    with heavy("mlx", log):
        r = httpx.post(f"{cfg.MLX_API}/v1/images/edits", files=files, timeout=1800)
    if r.status_code >= 400:
        raise RuntimeError(f"edit HTTP {r.status_code}: {r.text[:300]}")
    out = pathlib.Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.png"); raw.write_bytes(base64.b64decode(r.json()["data"][0]["b64_json"]))
    w, h = (int(x) for x in size.split("x"))
    fit(raw, out, w, h); raw.unlink()
    log(f"[edit] {out.name} {time.time() - t:.0f}s")
    return out
