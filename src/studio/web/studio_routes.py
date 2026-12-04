"""Director + Creator routes for the Studio web UI (films, bible, scenes, watchers, jobs, creator tools).

Everything here goes through the same functions as the ultron-director MCP server, so the page and an AI see the
same machine-readable reports and start the same background jobs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

ENGINE_SRC = Path(os.environ.get("ULTRON_ENGINE_SRC", Path.home() / "Documents/ChatGPT/studio/ultron-engine/src"))
_spec = importlib.util.spec_from_file_location("ultron_director", ENGINE_SRC / "director" / "server.py")
D = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(D)      # the MCP tools as plain functions
WEB = Path(__file__).resolve().parent
OK_EXT = {".jpg", ".jpeg", ".png", ".mp4", ".json", ".wav"}


def mount(studio, _body, _err, _local, _url, _job_view):
    OUT = studio.OUT

    def _stamp(kind: str, label: str, ext: str) -> Path:
        d = OUT / kind; d.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() else "-" for c in label.lower())[:40].strip("-") or kind
        return d / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}.{ext}"

    async def films(request: Request):
        return JSONResponse(D.films())

    async def bible(request: Request):
        try:
            return JSONResponse(D.watch_bible(request.path_params["film"]))
        except Exception as e:
            return _err(e)

    async def scene(request: Request):
        try:
            return JSONResponse(D.watch_scene(request.path_params["film"], request.path_params["scene"]))
        except Exception as e:
            return _err(e)

    async def shot(request: Request):
        try:
            return JSONResponse(D.watch_shot(request.path_params["film"], request.path_params["scene"], request.path_params["shot"]))
        except Exception as e:
            return _err(e)

    async def scene_spec(request: Request):
        try:
            return JSONResponse(D.read_scene(request.path_params["film"], request.path_params["scene"]))
        except Exception as e:
            return _err(e)

    async def scene_action(request: Request):
        f, s, a = request.path_params["film"], request.path_params["scene"], request.path_params["action"]; b = await _body(request)
        try:
            if a == "stills": r = D.build_stills(f, s, b.get("names") or None, bool(b.get("force")))
            elif a == "takes": r = D.render_takes(f, s, b.get("shots") or None)
            elif a == "sheet": r = D._job("review_sheet", ["-m", "consistency.review", D._film(f), s, "sheet"], s)
            elif a == "assemble": r = D._job("assemble", ["-m", "consistency.assemble", D._film(f), s, "--tag", b.get("tag", "cut"), *(["--edit", b["edit"]] if b.get("edit") else [])], s)
            elif a == "gate": r = D.gate(f, s)
            else: raise ValueError(f"unknown action {a}")
        except Exception as e:
            return _err(e)
        return JSONResponse(r)

    async def djobs(request: Request):
        return JSONResponse(D.jobs(int(request.query_params.get("limit", 12))))

    async def djob(request: Request):
        return JSONResponse(D.job_status(request.path_params["job_id"], int(request.query_params.get("tail", 30))))

    async def filmfile(request: Request):
        p = Path(request.query_params.get("p", "")).resolve()
        if D.FILMS.resolve() not in p.parents or not p.is_file() or p.suffix.lower() not in OK_EXT:
            return Response(status_code=404)
        return FileResponse(p, headers={"Cache-Control": "private, max-age=60"})

    # ── creator tools: inputs are gallery urls, outputs land in the gallery folders ──
    async def creator(request: Request):
        tool = request.path_params["tool"]; b = await _body(request)
        try:
            if tool == "reel":
                out = _stamp("reels", b.get("title") or "beat-reel", "mp4")
                r = D.beat_reel(str(out), [_local(u) for u in b["clips"]], _local(b["music"]), b.get("aspect", "9:16"), float(b.get("seconds", 20)), float(b.get("shot", 1.6)),
                                b.get("title", ""), b.get("captions", ""), b.get("lang", "hi"), b.get("fit", "crop"))
            elif tool == "captions":
                src = Path(_local(b["video"])); out = _stamp("video", src.stem + "-captions", "mp4")
                r = D.add_captions(str(src), str(out), b.get("lang", "hi"), b.get("style", "pop"), int(b.get("words", 3)), b.get("pos", "lower"))
            elif tool == "thumbnail":
                out = _stamp("images", "thumb-" + b.get("title", "")[:24], "png")
                r = D.thumbnail(str(out), b["title"], _local(b["image"]) if b.get("image") else "", b.get("sub", ""), b.get("size", "youtube"), b.get("pos", "left"), b.get("accent", "#FFD400"))
                r["url"] = _url(str(out))
            elif tool == "carousel":
                d = _stamp("images", "carousel", "d").with_suffix("")
                r = D.carousel(str(d), b["slides"], _local(b["image"]) if b.get("image") else "", b.get("accent", "#FFD400"), b.get("brand", ""))
                flat = []
                for i, f in enumerate(r.get("files", [])):      # the gallery is flat: copy the slides up next to the other images
                    t = d.parent / f"{d.name}_{i + 1:02d}.png"; t.write_bytes(Path(f).read_bytes()); flat.append(_url(str(t)))
                r["urls"] = flat
            elif tool == "ads":
                d = _stamp("images", "ads-" + b.get("name", "")[:20], "d").with_suffix("")
                r = D.ad_variations(_local(b["image"]), str(d), b.get("scenes") or None, int(b.get("n", 4)), b.get("aspect", "4:5"), b.get("name", ""), b.get("headline", ""), b.get("cta", ""), bool(b.get("video")))
                r["collect"] = str(d)
            elif tool == "enhance":
                src = Path(_local(b["video"])); out = _stamp("video", src.stem + "-enhanced", "mp4")
                r = D.enhance(str(src), str(out), int(b.get("scale", 2)), float(b.get("fps", 48)), float(b.get("sharpen", 0.6)))
            elif tool == "restyle":
                src = Path(_local(b["video"])); out = _stamp("video", src.stem + "-restyle", "mp4")
                r = D.restyle(str(src), str(out), b["style"], b.get("action", "The scene plays out calmly."))
            elif tool == "dub_transcribe":
                src = Path(_local(b["video"])); d = OUT / "work" / "dub" / src.stem; d.mkdir(parents=True, exist_ok=True)
                r = D.dub_transcribe(str(src), str(d), b.get("from", "hi")); r["workdir"] = str(d)
            elif tool == "dub_render":
                src = Path(_local(b["video"])); d = OUT / "work" / "dub" / src.stem
                r = D.dub_render(str(src), str(d), b["segments"], b.get("to", "en"), b.get("voice", "default"), bool(b.get("lipsync"))); r["collect"] = str(d)
            else:
                raise ValueError(f"unknown creator tool {tool}")
        except Exception as e:
            return _err(e)
        return JSONResponse(r)

    async def collect(request: Request):
        """Copy a finished creator job's outputs (ads, dubs) from its work folder into the gallery."""
        b = await _body(request)
        try:
            d = Path(b["dir"]).resolve()
            if OUT.resolve() not in d.parents:
                raise ValueError("not a studio folder")
            urls = []
            for f in sorted(d.glob("*")):
                if f.suffix.lower() == ".png" and f.name.endswith("_ad.png"):
                    t = OUT / "images" / f"{d.name}_{f.name}"; t.write_bytes(f.read_bytes()); urls.append(_url(str(t)))
                elif f.suffix.lower() == ".mp4" and "raw" not in f.name:
                    t = OUT / "video" / f"{d.name}_{f.name}"; t.write_bytes(f.read_bytes()); urls.append(_url(str(t)))
        except Exception as e:
            return _err(e)
        return JSONResponse({"urls": urls})

    async def script(request: Request):
        p = WEB / "studio.js"
        return FileResponse(p, media_type="application/javascript", headers={"Cache-Control": "no-store"}) if p.exists() else Response(status_code=404)

    async def classic(request: Request):
        p = WEB / "classic.html"
        return FileResponse(p, media_type="text/html") if p.exists() else Response(status_code=404)

    return [Route("/api/films", films), Route("/api/film/{film}/bible", bible), Route("/api/film/{film}/scene/{scene}", scene),
            Route("/api/film/{film}/scene/{scene}/spec", scene_spec), Route("/api/film/{film}/scene/{scene}/shot/{shot}", shot),
            Route("/api/film/{film}/scene/{scene}/do/{action}", scene_action, methods=["POST"]),
            Route("/api/director/jobs", djobs), Route("/api/director/job/{job_id}", djob), Route("/filmfile", filmfile),
            Route("/api/creator/collect", collect, methods=["POST"]), Route("/api/creator/{tool}", creator, methods=["POST"]),
            Route("/studio.js", script), Route("/classic", classic)]
