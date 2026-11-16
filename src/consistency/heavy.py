"""One heavy job at a time, across every process that uses this engine.

heavy_guard.sh only looks at what is running right now, so two scripts that both pass the guard in the same second
can still collide. This adds a machine-wide file lock on top of the guard: whoever holds ~/.ultron/heavy.lock owns
the GPU. `with heavy("ltx"):` unloads the studio models and waits for the guard; `with heavy("mlx"):` waits until no
other heavy process (LTX, mflux, LatentSync, HyperFrames render) is running.
"""
import contextlib, fcntl, os, pathlib, subprocess, time
import httpx
from . import cfg

LOCK = pathlib.Path.home() / ".ultron/heavy.lock"
PAT = "mflux-generate|ltx-2-mlx (generate|a2v)|scripts/lipsync.py|scripts/inference.py|hyperframes render|mlx_lm|llama"


def unload_mlx(log=print):
    try:
        for m in httpx.get(f"{cfg.MLX_API}/v1/models", timeout=5).json()["data"]:
            if m.get("state") not in (None, "unloaded"):
                httpx.post(f"{cfg.MLX_API}/v1/unload-model", json={"model": m["id"]}, timeout=120)
    except Exception as e:  # the server being down is fine for an LTX job
        log(f"[heavy] unload: {e}")


def busy():
    r = subprocess.run(["pgrep", "-fl", PAT], capture_output=True, text=True).stdout
    return [l[:90] for l in r.splitlines() if "pgrep" not in l]


def used_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps, n = 16384, 0
    for l in out.splitlines():
        if "page size of" in l:
            ps = int(l.split("page size of")[1].split()[0])
        for key in ("Pages active", "Pages wired down", "Pages occupied by compressor"):
            if l.startswith(key):
                n += int(l.split(":")[1].strip().rstrip("."))
    return n * ps / 1e9


@contextlib.contextmanager
def heavy(kind, log=print, max_wait=3600):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0); fh.truncate(); fh.write(f"{os.getpid()} {kind} {time.ctime()}\n"); fh.flush()
        t0 = time.time()
        while True:
            if kind == "ltx":
                unload_mlx(log)
                g = subprocess.run([cfg.GUARD], capture_output=True, text=True)
                if g.returncode == 0:
                    break
                why = g.stdout.strip()
            else:
                b = busy(); u = used_gb()
                if not b and u < 70:
                    break
                why = f"busy={b} used={u:.0f}GB"
            if time.time() - t0 > max_wait:
                raise RuntimeError(f"heavy({kind}): still blocked after {max_wait}s: {why}")
            log(f"[heavy] waiting: {why}"); time.sleep(20)
        try:
            yield
        finally:
            fh.seek(0); fh.truncate(); fcntl.flock(fh, fcntl.LOCK_UN)
