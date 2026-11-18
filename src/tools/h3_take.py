"""One MiniMax-H3 take through the film engine's own path (consistency.takes.render -> render_h3 -> normalise), from
pictures given as paths, with no film folder: for trying H3 by hand before a film chooses it.

usage: python src/tools/h3_take.py <start.png> "<prompt>" <out.mp4> [--frames 73] [--end end.png] [--seed 11]
Takes the heavy lock ("h3": the memory H3 needs, other studio models unloaded) itself, like every H3 take. Writes <out.mp4> (normalised: cfg.W x cfg.H, cfg.FPS, exactly
--frames frames, AAC 48 kHz stereo), _raw/<out>.h3.mp4 (what H3 returned, encoded) and _raw/<out>.h3.json (what was
asked and what came back) beside it, and logs/h3_<out>.log (the request without the pictures, H3's progress events).
"""
import pathlib, sys, time, types
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from consistency import takes  # noqa: E402
from consistency.heavy import heavy  # noqa: E402


def main(argv):
    argv = list(argv)
    def opt(flag, default=None):
        if flag in argv:
            i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
        return default
    frames = int(opt("--frames", 73)); end = opt("--end"); seed = int(opt("--seed", 11))
    if len(argv) != 3:
        print(__doc__); return 2
    start, prompt, out = pathlib.Path(argv[0]).resolve(), argv[1], pathlib.Path(argv[2]).resolve()
    pics = {"START": start, **({"END": pathlib.Path(end).resolve()} if end else {})}
    d = out.parent; (d / "logs").mkdir(parents=True, exist_ok=True)
    scene = types.SimpleNamespace(D=d, still_path=lambda n: pics[n], bible=types.SimpleNamespace(models={"video": "h3"}))      # what render reads of a Scene
    shot = {"id": out.stem, "prompt": prompt, "frames": frames, "still": "START", **({"end_still": "END"} if end else {}), "video_model": "h3"}
    t = time.time()
    with heavy("h3"):      # re-entrant: render_h3 takes the same kind inside
        ok, dt = takes.render(scene, shot, seed, out)
    print(f"[h3_take] {'OK' if ok else 'FAILED'} in {dt:.0f}s ({time.time() - t:.0f}s in all): {out}  record: {d / '_raw' / (out.stem + '.h3.json')}  log: {d / 'logs' / ('h3_' + out.stem + '.log')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
