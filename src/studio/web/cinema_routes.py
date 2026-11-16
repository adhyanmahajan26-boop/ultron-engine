"""Cinema Studio routes for the Studio web UI. app.py mounts these with `cinema_routes.mount(...)`.

The panel's choices (camera, lens, shot size, angle, moves, light, genre, decade, grade, emotion) are turned into
prompts by the engine's `cinema.compose` (tested phrases joined by the LTX rules; no trained model). Jobs go through the
same studio tools as the other tabs, so the one-heavy-job queue is shared.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

ENGINE_SRC = Path(os.environ.get("ULTRON_ENGINE_SRC", Path.home() / "Documents/ChatGPT/studio/ultron-engine/src"))
sys.path.insert(0, str(ENGINE_SRC))
from cinema import angle_prompt, compose  # noqa: E402

WEB = Path(__file__).resolve().parent
STILL_SIZE = {"landscape": "1344x768", "vertical": "768x1344", "square": "1024x1024"}
EDIT_SIZE = {"landscape": "1024x576", "vertical": "576x1024", "square": "768x768"}


def mount(studio, _body, _err, _local, _url, _job_view):
    """-> list of routes. The helpers come from app.py so auth, path checks and job views stay in one place."""

    async def catalog(request: Request):
        return JSONResponse(compose.CAT, headers={"Cache-Control": "no-store"})

    async def compose_prompts(request: Request):
        b = await _body(request)
        try:
            return JSONResponse(compose.brief(b.get("choices") or {}))
        except Exception as e:
            return _err(e)

    async def still(request: Request):
        """New first frame. With a source image it is an edit of that image (keeps the subject); without, text-to-image."""
        b = await _body(request); c = b.get("choices") or {}
        try:
            prompt = (b.get("still_prompt") or compose.still_prompt(c)).strip()
            orient = b.get("orientation", "landscape")
            if b.get("image"):
                p = "Keep the same person, face, clothes and place. Restage and relight the picture as: " + prompt
                r = await studio.edit_image(prompt=p, image_paths=[_local(b["image"])], size=EDIT_SIZE.get(orient), wait_seconds=0)
            else:
                r = await studio.generate_image(prompt=prompt, quality=b.get("quality", "quality"), size=STILL_SIZE.get(orient, "1344x768"), count=1, seed=b.get("seed"), wait_seconds=0)
        except Exception as e:
            return _err(e)
        return JSONResponse(dict(_job_view(r), prompt_used=prompt))

    async def shot(request: Request):
        """LTX clip. With a source image the motion prompt alone is used (LTX copies the first frame); without one the
        still description goes in front so text-to-video knows what the frame is."""
        b = await _body(request); c = b.get("choices") or {}
        try:
            motion = (b.get("motion_prompt") or compose.motion_prompt(c)[0]).strip()
            if not motion:
                raise ValueError("say what happens in the shot first")
            ffi = _local(b["image"]) if b.get("image") else None
            prompt = motion if ffi else ((b.get("still_prompt") or compose.still_prompt(c)).strip() + " " + motion)
            r = await studio.generate_video(prompt=prompt, engine="ltx", seconds=float(b.get("seconds", 5)), orientation=b.get("orientation", "landscape"),
                                            first_frame_image=ffi, seed=b.get("seed"), wait_seconds=0)
        except Exception as e:
            return _err(e)
        return JSONResponse(dict(_job_view(r), prompt_used=prompt, grade_filter=compose.grade_filter(c)))

    async def angle(request: Request):
        """3D Angle: the same scene from a new camera position, made as an edit of the still. Animate the result after."""
        b = await _body(request)
        try:
            yaw, pitch = float(b.get("yaw", 0)), float(b.get("pitch", 0))
            p = angle_prompt.prompt(yaw, pitch, b.get("distance") or None, (b.get("subject") or "the person").strip())
            r = await studio.edit_image(prompt=p, image_paths=[_local(b["image"])], wait_seconds=0)
        except Exception as e:
            return _err(e)
        note = "" if angle_prompt.face_expected(yaw, pitch) else "No face is visible from this position."
        return JSONResponse(dict(_job_view(r), prompt_used=p, note=note))

    async def grade(request: Request):
        """Apply a colour-grade preset to a gallery image or video with ffmpeg (exact, a few seconds, no model)."""
        b = await _body(request)
        try:
            src = Path(_local(b["url"])); g = str(b.get("grade", ""))
            flt = compose.CAT["grade"][g]["ffmpeg"]
            if not flt:
                raise ValueError("pick a grade")
            out = src.with_name(f"{src.stem}-{g}{src.suffix}")
            video = src.suffix.lower() in (".mp4", ".mov")
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", flt]
            cmd += (["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart"] if video else ["-frames:v", "1"])
            r = subprocess.run(cmd + [str(out)], capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not out.exists():
                raise RuntimeError("grade failed: " + r.stderr[-200:])
            os.utime(out, (time.time(), time.time()))
        except Exception as e:
            return _err(e)
        return JSONResponse({"url": _url(str(out)), "grade": compose.CAT["grade"][g]["label"]})

    async def script(request: Request):
        p = WEB / "cinema.js"
        return FileResponse(p, media_type="application/javascript", headers={"Cache-Control": "no-store"}) if p.exists() else Response(status_code=404)

    return [Route("/api/cinema/catalog", catalog), Route("/api/cinema/compose", compose_prompts, methods=["POST"]),
            Route("/api/cinema/still", still, methods=["POST"]), Route("/api/cinema/shot", shot, methods=["POST"]),
            Route("/api/cinema/angle", angle, methods=["POST"]), Route("/api/cinema/grade", grade, methods=["POST"]),
            Route("/cinema.js", script)]
