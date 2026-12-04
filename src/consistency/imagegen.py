"""Image edits and text-to-image through mlx-serve. Every scene still is an EDIT of locked masters; text-to-image is for
what has no master yet (a location plate, a character's seed portrait).

Models are short names from cfg.MODELS ("mage" edits, "qwen" / "krea" text-to-image); None = the default. A film's own
choice (bible.json "models") is resolved once by its Bible and passed in by the callers: Bible.edit_model.

usage (each takes the heavy lock itself, so one command tries one installed model):
  python -m consistency.imagegen generate "<prompt>" <out.png> [--size 1024x576] [--model qwen|krea] [--seed N]
  python -m consistency.imagegen edit <out.png> "<prompt>" <ref1> [ref2 ...] [--model mage] [--size 1024x576] [--seed N]
    edit --model also takes a text-to-image name (krea) or a full server id, to learn whether that model accepts
    reference pictures on /v1/images/edits (an HTTP error is an answer too). Film code never does that.
"""
import base64, pathlib, subprocess, sys, time
import httpx
from . import cfg
from .heavy import heavy


def fit(src, dst, w=cfg.W, h=cfg.H):
    """Centre-crop + scale to the working frame size."""
    subprocess.run([cfg.FF, "-v", "error", "-y", "-i", str(src), "-vf",
                    f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-frames:v", "1", str(dst)], check=True)


def _save(r, out, size, what, t, log):
    if r.status_code >= 400:
        raise RuntimeError(f"{what} HTTP {r.status_code}: {r.text[:300]}")
    out = pathlib.Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.png"); raw.write_bytes(base64.b64decode(r.json()["data"][0]["b64_json"]))
    w, h = (int(x) for x in size.split("x"))
    fit(raw, out, w, h); raw.unlink()
    log(f"[{what}] {out.name} {time.time() - t:.0f}s")
    return out


def _edit(model_id, refs, prompt, out, size, seed, steps, log):
    files = [("model", (None, model_id)), ("prompt", (None, prompt)), ("size", (None, size))]      # field order as before 18 Nov 2026: the default request is byte-identical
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
    return _save(r, out, size, "edit", t, log)


def edit(refs, prompt, out, size=f"{cfg.W}x{cfg.H}", seed=None, steps=None, log=print, model=None):
    """refs: list of image paths (first = the image being edited, the rest = extra references). model: a short edit
    model name (cfg.MODELS["edit"]), None = the default (mage). Takes the heavy lock ("mlx") itself. -> out path"""
    return _edit(cfg.model_id("edit", model), refs, prompt, out, size, seed, steps, log)


def generate(prompt, out, size, seed=None, model=None, log=print):
    """Text to image (location plates, character seed portraits): POST /v1/images/generations with a JSON body
    {model, prompt, size[, seed]}, as content-studio's generate_image sends it. model: a short text-to-image name
    (cfg.MODELS["t2i"]), None = the default (qwen). Like edit(), it takes the heavy lock ("mlx") itself, so its callers
    need not (the lock is re-entrant inside one process, so a caller that holds it already is fine). -> out path"""
    body = {"model": cfg.model_id("t2i", model), "prompt": prompt, "size": size}
    if seed is not None:
        body["seed"] = seed
    t = time.time()
    with heavy("mlx", log):
        r = httpx.post(f"{cfg.MLX_API}/v1/images/generations", json=body, timeout=1800)
    return _save(r, out, size, "generate", t, log)


def _opt(argv, flag, default=None):
    if flag in argv:
        i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default


def main(argv):
    argv = list(argv)
    if not argv or argv[0] not in ("generate", "edit"):
        print(__doc__); return 2
    cmd = argv.pop(0); model = _opt(argv, "--model"); size = _opt(argv, "--size", f"{cfg.W}x{cfg.H}"); seed = _opt(argv, "--seed")
    seed = int(seed) if seed is not None else None
    if cmd == "generate":
        if len(argv) != 2:
            print(__doc__); return 2
        cfg.model_id("t2i", model)      # an unknown name fails here, before the lock is taken
        with heavy("mlx"):
            out = generate(argv[0], argv[1], size, seed=seed, model=model)
        print(f"[imagegen] {cfg.model_id('t2i', model)} -> {out}"); return 0
    if len(argv) < 3:
        print(__doc__); return 2
    out, prompt, refs = argv[0], argv[1], argv[2:]
    if model is None or model in cfg.MODELS["edit"]:
        mid = cfg.model_id("edit", model)
    elif model in cfg.MODELS["t2i"]:      # a test of whether a text-to-image model takes references: not something a film can choose
        mid = cfg.MODELS["t2i"][model]; print(f"[imagegen] '{model}' is not an edit model in cfg.MODELS: trying {mid} on /v1/images/edits as a test")
    elif "/" in model:
        mid = model
    else:
        cfg.model_name("edit", model)      # raises with the known names
    with heavy("mlx"):
        out = _edit(mid, refs, prompt, out, size, seed, None, print)
    print(f"[imagegen] {mid} -> {out}"); return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
