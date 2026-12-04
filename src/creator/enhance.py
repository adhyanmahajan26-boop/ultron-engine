"""Upscale and smooth a clip: 2x resolution and more frames per second.

usage: python -m creator.enhance in.mp4 out.mp4 [--scale 2] [--fps 48] [--sharpen 0.6] [--denoise]
Uses Real-ESRGAN and RIFE when their command-line tools are installed (realesrgan-ncnn-vulkan / rife-ncnn-vulkan on
PATH or in ~/jstest/work/tools-venvs/enhance/). Without them it falls back to ffmpeg: Lanczos scaling with a light
unsharp mask, and motion-compensated frame interpolation. The fallback is honest sharpening and smoothing, not new
detail; fast camera moves can show interpolation wobble, so check the result.
"""
import json, pathlib, shutil, subprocess, sys, tempfile

TOOLS = pathlib.Path.home() / "jstest/work/tools-venvs/enhance"


def _tool(name):
    p = shutil.which(name)
    if p:
        return p
    for c in TOOLS.rglob(name):
        if c.is_file():
            return str(c)
    return None


def _probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(p)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; n, m = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(n) / float(m)


def enhance(src, out, scale=2, fps=48, sharpen=0.6, denoise=False, log=print):
    src, out = pathlib.Path(src), pathlib.Path(out); w, h, f0 = _probe(src); esr, rife = _tool("realesrgan-ncnn-vulkan"), _tool("rife-ncnn-vulkan")
    method = {"upscale": "ffmpeg lanczos + unsharp", "interpolate": "ffmpeg minterpolate" if fps and fps > f0 + 1 else "none"}
    cur = src
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        if esr and scale > 1:      # AI upscale frame by frame
            (td / "in").mkdir(); (td / "up").mkdir()
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(cur), str(td / "in/%06d.png")], check=True)
            subprocess.run([esr, "-i", str(td / "in"), "-o", str(td / "up"), "-s", str(scale), "-n", "realesr-animevideov3" if scale in (2, 3, 4) else "realesrgan-x4plus"], check=True)
            up = td / "up.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{f0}", "-i", str(td / "up/%06d.png"), "-i", str(cur), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-c:a", "copy", str(up)], check=True)
            cur = up; method["upscale"] = "Real-ESRGAN"; scale = 1
        vf = []
        if denoise: vf.append("hqdn3d=1.5:1.5:6:6")
        if scale > 1: vf.append(f"scale={w * scale}:{h * scale}:flags=lanczos+accurate_rnd")
        if sharpen and method["upscale"].startswith("ffmpeg"): vf.append(f"unsharp=5:5:{sharpen}:5:5:0")
        if fps and fps > f0 + 1 and not rife:
            vf.append(f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
        if rife and fps and fps > f0 + 1:
            method["interpolate"] = "RIFE (2x), then resampled"
            (td / "f").mkdir(); (td / "r").mkdir(); mid = td / "mid.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cur), *(["-vf", ",".join(vf)] if vf else []), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", str(mid)], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(mid), str(td / "f/%06d.png")], check=True)
            subprocess.run([rife, "-i", str(td / "f"), "-o", str(td / "r")], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{f0 * 2}", "-i", str(td / "r/%08d.png"), "-i", str(mid), "-map", "0:v", "-map", "1:a?", "-r", str(fps), "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)], check=True)
        else:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cur), *(["-vf", ",".join(vf)] if vf else []), "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", "-movflags", "+faststart", str(out)], check=True)
    w2, h2, f2 = _probe(out); res = {"out": str(out), "from": f"{w}x{h} @ {f0:.0f} fps", "to": f"{w2}x{h2} @ {f2:.0f} fps", "method": method}
    log(f"[enhance] {res['from']} -> {res['to']} ({method['upscale']}; {method['interpolate']})")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    print(json.dumps(enhance(a[0], a[1], int(opt("--scale", 2)), float(opt("--fps", 48)), float(opt("--sharpen", 0.6)), "--denoise" in a), indent=1))
