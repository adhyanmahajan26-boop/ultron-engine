"""Render takes for a scene with LTX and keep ONLY a take that passes QC. Hard fail, no fallback.

usage: python -m consistency.takes <project> <SCENE> [SHOT ...] [--takes N] [--redo]
Per shot: render seed -> QC against the masters -> stop at the first clean pass.
  accepted      a take passed every check (flags, if any, still need the reviewer's sign-off on the scene sheet)
  blocked       no take passed after N takes -> NOTHING is linked; the shot is flagged for a person in qc/flags.json
The old runner picked the best FAILED take when all takes failed. This one never does.
"""
import json, pathlib, subprocess, sys, time
from . import cfg
from .bible import BibleError, sha
from .heavy import heavy
from .scene import Scene
from .shotqc import qc_take
from . import stills as stills_mod


SOFT = ("checked by eye", "clothing colours change", "possible extra hand in 1/")      # properties of the shot (or a one-frame blip), not worth another take


def render(scene, shot, seed, out, log=print):
    cmd = ["uv", "run", "ltx-2-mlx", "generate", "--distilled", "--model", str(cfg.LTX_PACK), "--prompt", shot["prompt"],
           "--height", str(cfg.H), "--width", str(cfg.W), "--frames", str(shot["frames"]), "--frame-rate", str(cfg.FPS), "--seed", str(seed), "-o", str(out)]
    cmd += ["--image", str(scene.still_path(shot["still"])), "0", "1.0"]
    if shot.get("end_still"):
        cmd += ["--image", str(scene.still_path(shot["end_still"])), str(shot["frames"] - 1), str(shot.get("end_strength", 1.0))]
    for kf in shot.get("keyframes", []):   # optional middle anchors: {"still": NAME, "frame": 24, "strength": 0.8}
        cmd += ["--image", str(scene.still_path(kf["still"])), str(kf["frame"]), str(kf.get("strength", 1.0))]
    t = time.time()
    with heavy("ltx", log):
        rc = subprocess.run(cmd, cwd=cfg.LTX_RUNNER, stdout=open(scene.D / "logs" / f"ltx_{out.stem}.log", "w"), stderr=subprocess.STDOUT).returncode
    return rc == 0 and out.exists(), time.time() - t


def flag(scene, shot_id, why, takes):
    fp = scene.D / "qc" / "flags.json"
    fl = json.loads(fp.read_text()) if fp.exists() else {}
    fl[shot_id] = {"why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "takes": takes, "needs": "human review"}
    fp.write_text(json.dumps(fl, ensure_ascii=False, indent=1))


def unflag(scene, shot_id):
    fp = scene.D / "qc" / "flags.json"
    if fp.exists():
        fl = json.loads(fp.read_text())
        if fl.pop(shot_id, None) is not None:
            fp.write_text(json.dumps(fl, ensure_ascii=False, indent=1))


def run_shot(scene, shot, max_takes=None, redo=False, log=print):
    sid = shot["id"]; rec_p = scene.D / "qc" / f"{sid}.json"
    if not redo and scene.accepted(sid)[0] is not None:
        log(f"[take] {sid}: already accepted"); return json.loads(rec_p.read_text())
    # stills that come from an earlier take's frame are made now (that take must be accepted)
    for key in ("still", "end_still"):
        n = shot.get(key)
        if n and not scene.still_ok(n)[0]:
            try:
                stills_mod.build_still(scene, n, log=log)
            except BibleError as e:
                log(f"[take] {sid}: {e}")
        if n:
            ok, why = scene.still_ok(n)
            if not ok:
                rec = {"id": sid, "status": "blocked", "why": f"still {n}: {why}", "takes": []}
                rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); flag(scene, sid, rec["why"], [])
                log(f"[take] {sid}: BLOCKED ({rec['why']})"); return rec
    N = max_takes or shot.get("takes", scene.T["takes"]); results = []
    base = shot.get("seed", sum(ord(ch) for ch in sid) * 7)
    # a take belongs to one exact prompt + start/end frame: change either and old takes are not reused
    import hashlib
    sig = "|".join([shot["prompt"], str(shot["frames"])] + [json.dumps(scene.still_meta(shot[k]).get("sha")) for k in ("still", "end_still") if shot.get(k)])
    tag = hashlib.sha1(sig.encode()).hexdigest()[:6]
    rejected = set(json.loads(rec_p.read_text()).get("rejected", [])) if rec_p.exists() else set()
    done = 0
    for k in range(N + len(rejected)):
        if done >= N:
            break
        seed = base + 1000 * k; out = scene.D / "clips" / f"{sid}_s{seed}_{tag}.mp4"
        if out.name in rejected:
            continue
        done += 1
        if not out.exists():
            ok, dt = render(scene, shot, seed, out, log)
            if not ok:
                log(f"[take] {sid} seed {seed}: render failed"); results.append({"clip": out.name, "ok": False, "fails": ["render failed"], "flags": []}); continue
            log(f"[take] {sid} seed {seed}: rendered in {dt:.0f}s")
        r = qc_take(scene, shot, out); results.append(r)
        with open(scene.D / "qc" / "auto.jsonl", "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"[qc] {out.name}: {'PASS' if r['ok'] else 'FAIL'} score {r['score']:.2f} ids {r.get('ids')} motion {r.get('motion')} fails {r['fails']} flags {r['flags']}")
        if r["ok"] and not [f for f in r["flags"] if not any(k in f for k in SOFT)]:
            break      # a clean pass, or only flags that another take cannot remove (a back view, a small face)
    passed = [r for r in results if r.get("ok")]
    link = scene.D / "clips" / f"{sid}.mp4"; link.unlink(missing_ok=True)
    slim = [{k: r.get(k) for k in ("clip", "ok", "score", "fails", "flags")} for r in results]
    if passed:
        best = min(passed, key=lambda r: (len(r["flags"]), -r["score"]))
        take = scene.D / "clips" / best["clip"]; link.symlink_to(best["clip"])
        rec = {"id": sid, "status": "accepted", "take": best["clip"], "sha": sha(take), "qc": best, "takes": slim, "rejected": sorted(rejected)}
        unflag(scene, sid)
        log(f"[take] {sid}: ACCEPTED {best['clip']} (flags for review: {best['flags']})")
    else:
        rec = {"id": sid, "status": "blocked", "why": f"no take passed QC in {len(results)} takes", "takes": slim, "rejected": sorted(rejected)}
        flag(scene, sid, rec["why"], slim)
        log(f"[take] {sid}: BLOCKED - no take passed in {len(results)} takes. Nothing is used; flagged for human review.")
    rec_p.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    scene = Scene(argv[0], argv[1]); redo = "--redo" in argv
    n = int(argv[argv.index("--takes") + 1]) if "--takes" in argv else None
    skip = {argv[argv.index("--takes") + 1]} if "--takes" in argv else set()
    want = [a for a in argv[2:] if not a.startswith("--") and a not in skip]
    blocked = 0
    for shot in scene.shots:
        if want and shot["id"] not in want:
            continue
        rec = run_shot(scene, shot, n, redo)
        blocked += rec["status"] != "accepted"
    print(f"[takes] done: {blocked} shot(s) blocked", flush=True)
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
