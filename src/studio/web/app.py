# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=1.2,<2", "httpx>=0.27", "starlette>=0.37", "uvicorn>=0.30", "python-multipart>=0.0.9"]
# ///
"""Studio web UI: a phone-friendly front end for the content-studio tools.

It imports ../server.py and calls the same tool functions the MCP clients use, so jobs,
the one-heavy-job queue and output folders are shared with Claude and LM Studio.
A passcode (web/.passcode, created on first run) guards every page and API call.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent))
import server as studio  # noqa: E402

try:                                   # Cinema Studio tab (needs the ultron-engine folder; the page works without it)
    import cinema_routes  # noqa: E402
except Exception as _e:                # pragma: no cover
    cinema_routes = None
    print("cinema studio not loaded:", _e, file=sys.stderr)
try:                                   # Director + Creator pages (films, watchers, creator tools)
    import studio_routes  # noqa: E402
except Exception as _e:                # pragma: no cover
    studio_routes = None
    print("director pages not loaded:", _e, file=sys.stderr)

OUT = studio.OUT
UPLOADS = OUT / "uploads"
MEDIA_DIRS = ("images", "video", "music", "reels", "final", "speech", "uploads")
EXT_KIND = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
            ".mp4": "video", ".mov": "video", ".wav": "audio", ".mp3": "audio"}
LMSTUDIO = os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234")

PASS_FILE = WEB / ".passcode"
if not PASS_FILE.exists():
    PASS_FILE.write_text(secrets.token_hex(3).upper() + "\n")
    PASS_FILE.chmod(0o600)
PASSCODE = PASS_FILE.read_text().strip()
SECRET = hashlib.sha256(("studio-web:" + PASSCODE).encode()).hexdigest()
COOKIE = "studio_auth"
TOKEN = hmac.new(SECRET.encode(), b"ok", "sha256").hexdigest()
FAILS: dict[str, list[float]] = {}


# ── helpers ─────────────────────────────────────────────────────────────────

def _url(path: str) -> str | None:
    try:
        rel = Path(path).resolve().relative_to(OUT.resolve())
    except ValueError:
        return None
    return "/media/" + str(rel)


def _local(url_or_path: str) -> str:
    """Turn a /media/... url from the page back into a real file path under OUT."""
    if url_or_path.startswith("/media/"):
        p = (OUT / url_or_path[len("/media/"):]).resolve()
        if OUT.resolve() in p.parents and p.is_file():
            return str(p)
    raise FileNotFoundError("pick an image from the gallery or upload one")


def _job_view(job: dict) -> dict:
    j = studio._public(job)
    params = job.get("params") or {}
    j["prompt"] = params.get("prompt") or (params.get("body") or {}).get("prompt") or job.get("summary")
    res = j.get("result") or {}
    j["media"] = [{"url": u, "kind": EXT_KIND.get(Path(f).suffix.lower(), "file")}
                  for f in res.get("files", []) if (u := _url(f))]
    j.pop("preview", None)
    j.pop("note", None)
    return j


_meta_cache: dict = {"mtime": 0, "map": {}}


def _file_meta() -> dict[str, dict]:
    """file path -> {prompt, kind, job_id} from job records (cached on folder mtime)."""
    jd = studio.JOBS_DIR
    m = jd.stat().st_mtime if jd.exists() else 0
    if m != _meta_cache["mtime"]:
        mp = {}
        for f in jd.glob("*.json"):
            try:
                job = json.loads(f.read_text())
            except Exception:
                continue
            params = job.get("params") or {}
            prompt = params.get("prompt") or (params.get("body") or {}).get("prompt") or job.get("summary")
            for path in (job.get("result") or {}).get("files", []):
                mp[str(Path(path).resolve())] = {"prompt": prompt, "job": job.get("job_id"), "kind": job.get("kind")}
        _meta_cache.update(mtime=m, map=mp)
    return _meta_cache["map"]


def _authed(request: Request) -> bool:
    return hmac.compare_digest(request.cookies.get(COOKIE, ""), TOKEN)


def _err(e: Exception, code: int = 400) -> JSONResponse:
    return JSONResponse({"error": str(e) or e.__class__.__name__}, status_code=code)


async def _body(request: Request) -> dict:
    try:
        return await request.json()
    except Exception:
        return {}


# ── pages ───────────────────────────────────────────────────────────────────

async def index(request: Request):
    if not _authed(request):
        return HTMLResponse((WEB / "login.html").read_text())
    return HTMLResponse((WEB / "index.html").read_text(), headers={"Cache-Control": "no-store"})


async def login(request: Request):
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    now = time.time()
    recent = [t for t in FAILS.get(ip, []) if now - t < 600]
    if len(recent) >= 8:
        return JSONResponse({"error": "too many tries, wait 10 minutes"}, status_code=429)
    code = str((await _body(request)).get("code", "")).strip().upper()
    if not hmac.compare_digest(code, PASSCODE):
        FAILS[ip] = recent + [now]
        return JSONResponse({"error": "wrong passcode"}, status_code=401)
    r = JSONResponse({"ok": True})
    r.set_cookie(COOKIE, TOKEN, max_age=60 * 60 * 24 * 90, httponly=True, samesite="lax",
                 secure=request.headers.get("x-forwarded-proto") == "https")
    return r


# ── api ─────────────────────────────────────────────────────────────────────

async def status(request: Request):
    up = False
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            up = (await c.get(f"{studio.MLX}/v1/models")).status_code == 200
    except Exception:
        pass
    running = [_job_view(j) for j in (studio._read_job(f.stem) for f in
               sorted(studio.JOBS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:30])
               if j and j.get("status") == "running"]
    mem = None
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        pages = {k.strip(): int(v.strip(" .")) for k, v in (l.split(":") for l in vm.splitlines()[1:] if ":" in l)
                 if v.strip(" .").isdigit()}
        mem = round((pages.get("Pages free", 0) + pages.get("Pages inactive", 0) +
                     pages.get("Pages purgeable", 0)) * 16384 / 1e9, 1)
    except Exception:
        pass
    return JSONResponse({"engine": up, "running": running, "free_gb": mem})


async def jobs(request: Request):
    files = sorted(studio.JOBS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:12]
    out = []
    for f in files:
        j = studio._read_job(f.stem)
        if j and j.get("kind") in ("image", "image_edit", "video", "video_ltx", "music"):
            out.append(_job_view(j))
    return JSONResponse(out)


async def job(request: Request):
    j = studio._read_job(request.path_params["job_id"])
    return JSONResponse(_job_view(j) if j else {"error": "no such job"}, status_code=200 if j else 404)


async def cancel(request: Request):
    return JSONResponse(await studio.cancel_job(request.path_params["job_id"]))


async def gallery(request: Request):
    kind = request.query_params.get("kind", "all")
    meta = _file_meta()
    items = []
    for d in ("images", "video", "music", "reels"):
        folder = OUT / d
        if not folder.exists():
            continue
        for f in folder.iterdir():
            k = EXT_KIND.get(f.suffix.lower())
            if not k or f.name.startswith(".") or "_preview" in f.name:
                continue
            if kind != "all" and k != kind:
                continue
            st = f.stat()
            m = meta.get(str(f.resolve()), {})
            items.append({"url": _url(str(f)), "kind": k, "name": f.name, "t": st.st_mtime,
                          "mb": round(st.st_size / 1e6, 1), "prompt": m.get("prompt")})
    items.sort(key=lambda x: x["t"], reverse=True)
    n = int(request.query_params.get("limit", 60))
    off = int(request.query_params.get("offset", 0))
    return JSONResponse({"items": items[off:off + n], "total": len(items)})


async def make_image(request: Request):
    b = await _body(request)
    try:
        r = await studio.generate_image(prompt=b["prompt"], quality=b.get("quality", "quality"),
                                        size=b.get("size", "1024x1024"), count=int(b.get("count", 1)),
                                        seed=b.get("seed"), wait_seconds=0)
    except Exception as e:
        return _err(e)
    return JSONResponse(_job_view(r))


async def make_edit(request: Request):
    b = await _body(request)
    try:
        r = await studio.edit_image(prompt=b["prompt"], image_paths=[_local(u) for u in b["images"]], wait_seconds=0)
    except Exception as e:
        return _err(e)
    return JSONResponse(_job_view(r))


async def make_video(request: Request):
    b = await _body(request)
    try:
        ffi = _local(b["image"]) if b.get("image") else None
        r = await studio.generate_video(prompt=b["prompt"], engine=b.get("engine", "ltx"),
                                        seconds=float(b.get("seconds", 5)),
                                        orientation=b.get("orientation", "vertical"),
                                        first_frame_image=ffi, seed=b.get("seed"), wait_seconds=0)
    except Exception as e:
        return _err(e)
    return JSONResponse(_job_view(r))


async def make_music(request: Request):
    b = await _body(request)
    try:
        r = await studio.generate_music(prompt=b["prompt"], lyrics=b.get("lyrics") or None,
                                        instrumental=bool(b.get("instrumental")),
                                        duration_seconds=int(b.get("duration", 60)),
                                        vocal_language=b.get("language") or None, seed=b.get("seed"),
                                        wait_seconds=0)
    except Exception as e:
        return _err(e)
    return JSONResponse(_job_view(r))


async def upload(request: Request):
    form = await request.form()
    f = form.get("file")
    if not f or not getattr(f, "filename", None):
        return _err(ValueError("no file"))
    ext = Path(f.filename).suffix.lower()
    if EXT_KIND.get(ext) != "image":
        return _err(ValueError("upload a PNG, JPG or WEBP image"))
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS / f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}{ext}"
    data = await f.read()
    if len(data) > 40e6:
        return _err(ValueError("image too large (40 MB max)"))
    dest.write_bytes(data)
    return JSONResponse({"url": _url(str(dest))})


ENHANCE = {
    "image": "Rewrite the user's idea as one rich prompt for a text-to-image model: subject, setting, "
             "lighting, camera/lens or art style, mood, colours. 50-90 words, one paragraph, no text in the image unless asked.",
    "video": "Rewrite the user's idea as one prompt for a text-to-video model: subject, what MOVES, camera "
             "(static, slow push-in or tracking; never orbit), mood and sound. Present tense, 60-100 words, one paragraph, no negations.",
    "edit": "Rewrite the user's request as one short, clear image-edit instruction (under 30 words).",
    "cinema": "Rewrite the user's idea as one description of a single film frame: who and what is in it, the place, the time of day. "
              "40-70 words, one paragraph. Do not mention cameras, lenses or lighting gear; those are chosen separately.",
    "music": "Rewrite the user's idea as a music style prompt: genre, mood, instruments, vocals, tempo in bpm. Under 40 words, comma separated.",
}


async def enhance(request: Request):
    b = await _body(request)
    idea, mode = str(b.get("prompt", "")).strip(), b.get("mode", "image")
    if not idea:
        return _err(ValueError("type an idea first"))
    try:
        async with httpx.AsyncClient(timeout=90) as c:
            models = (await c.get(f"{LMSTUDIO}/api/v0/models")).json().get("data", [])
            loaded = [m["id"] for m in models if m.get("state") == "loaded" and m.get("type") in ("llm", "vlm")]
            if not loaded:
                return _err(ValueError("no chat model is loaded in LM Studio"), 503)
            r = await c.post(f"{LMSTUDIO}/v1/chat/completions", json={
                "model": loaded[0], "temperature": 0.7, "max_tokens": 900,
                "messages": [{"role": "system", "content": ENHANCE.get(mode, ENHANCE["image"]) +
                              " Reply with the prompt only, no quotes, no preamble. /no_think"},
                             {"role": "user", "content": idea}]})
            text = r.json()["choices"][0]["message"]["content"]
    except httpx.HTTPError:
        return _err(ValueError("LM Studio is not answering"), 503)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip().strip('"')
    return JSONResponse({"prompt": text, "model": loaded[0]})


async def media(request: Request):
    rel = request.path_params["path"]
    p = (OUT / rel).resolve()
    if OUT.resolve() not in p.parents or not p.is_file() or rel.split("/")[0] not in MEDIA_DIRS:
        return Response(status_code=404)
    return FileResponse(p, headers={"Cache-Control": "private, max-age=86400"})


OPEN = {"/", "/api/login"}


app = Starlette(routes=[
    Route("/", index), Route("/api/login", login, methods=["POST"]),
    Route("/api/status", status), Route("/api/jobs", jobs), Route("/api/job/{job_id}", job),
    Route("/api/cancel/{job_id}", cancel, methods=["POST"]), Route("/api/gallery", gallery),
    Route("/api/image", make_image, methods=["POST"]), Route("/api/edit", make_edit, methods=["POST"]),
    Route("/api/video", make_video, methods=["POST"]), Route("/api/music", make_music, methods=["POST"]),
    Route("/api/upload", upload, methods=["POST"]), Route("/api/enhance", enhance, methods=["POST"]),
    Route("/media/{path:path}", media),
] + (cinema_routes.mount(studio, _body, _err, _local, _url, _job_view) if cinema_routes else [])
  + (studio_routes.mount(studio, _body, _err, _local, _url, _job_view) if studio_routes else []))


class Auth:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] not in OPEN:
            req = Request(scope)
            if not _authed(req):
                await JSONResponse({"error": "login required"}, status_code=401)(scope, receive, send)
                return
        await self.inner(scope, receive, send)


if __name__ == "__main__":
    port = int(os.environ.get("STUDIO_WEB_PORT", 8790))
    uvicorn.run(Auth(app), host=os.environ.get("STUDIO_WEB_HOST", "0.0.0.0"), port=port,
                proxy_headers=True, forwarded_allow_ips="*", log_level="warning")
