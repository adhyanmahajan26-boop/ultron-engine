"""Restyle a clip: same shot, new look. The first frame is restyled by an image edit, then LTX plays the shot again
from that frame, anchored to the restyled LAST frame so the action ends where the original did.

usage: python -m creator.restyle in.mp4 out.mp4 --style "hand-painted watercolour animation" --action "what happens in the shot"
       [--anchors 2] [--seed 7]
This is a re-performance guided by the first and last frames and your description of the action, not a frame-accurate
filter: timing inside the shot can differ. True motion transfer (copying a performance pose by pose) needs a control
model that is not installed.
"""
import json, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cv2  # noqa: E402
from consistency import cfg, imagegen  # noqa: E402
from consistency.heavy import heavy  # noqa: E402


def restyle(src, out, style, action, anchors=2, seed=7, log=print):
    src, out = pathlib.Path(src).expanduser().resolve(), pathlib.Path(out).expanduser().resolve(); work = out.with_suffix(".work"); work.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 24
    w, h = int(cap.get(3)), int(cap.get(4)); frames = 8 * max(1, round((n - 1) / 8)) + 1; frames = min(frames, 241)
    W, H = (1024, 576) if w >= h else (576, 1024)
    if abs(w / h - 1) < 0.1: W, H = 768, 768
    picks = [0, n - 2] if anchors >= 2 else [0]; stills = []
    for k, i in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: continue
        raw = work / f"f{k}.png"; cv2.imwrite(str(raw), fr); st = work / f"s{k}.png"
        imagegen.edit([raw], f"Redraw this exact picture as {style}. Keep the same composition, the same people in the same poses, the same objects in the same places. Change only the visual style.", st, size=f"{W}x{H}", log=lambda *_: None)
        stills.append(st); log(f"[restyle] frame {i} restyled")
    cap.release()
    cmd = ["uv", "run", "ltx-2-mlx", "generate", "--distilled", "--model", str(cfg.LTX_PACK), "--prompt", f"{action} Rendered as {style}. The camera stays as it is.",
           "--height", str(H), "--width", str(W), "--frames", str(frames), "--frame-rate", "24", "--seed", str(seed), "-o", str(out), "--image", str(stills[0]), "0", "1.0"]
    if len(stills) > 1:
        cmd += ["--image", str(stills[1]), str(frames - 1), "0.9"]
    t = time.time()
    with heavy("ltx", log):
        subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(work / "ltx.log", "w"), stderr=subprocess.STDOUT)
    res = {"out": str(out), "ok": out.exists(), "frames": frames, "stills": [str(s) for s in stills], "seconds": round(time.time() - t)}
    log(f"[restyle] {'wrote ' + str(out) if out.exists() else 'LTX wrote no video, see ' + str(work / 'ltx.log')}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or "--style" not in a:
        print(__doc__); sys.exit(2)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    print(json.dumps(restyle(a[0], a[1], opt("--style"), opt("--action", "The scene plays out calmly."), int(opt("--anchors", 2)), int(opt("--seed", 7))), indent=1))
