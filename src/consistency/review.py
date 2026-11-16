"""Per-scene review and the gate that the edit must pass.

usage:
  python -m consistency.review <project> <SCENE> sheet                 build the scene sheet + per-shot sheets
  python -m consistency.review <project> <SCENE> record --by NAME --verdicts verdicts.json
  python -m consistency.review <project> <SCENE> gate [--final]        exit 0 only if the scene may be edited
verdicts.json: {"SHOT": {"verdict": "pass"|"fail", "identity": true, "hands": true, "costume": true, "props": true,
                         "location": true, "motion": true, "continuity": true, "cut_ok": "why the join INTO this shot is fine
                         (needed when the cut report warned about it)", "notes": "..."}}
A "fail" verdict rejects that take for good: the runner will render new takes and never reuse it.
The gate needs, for every shot: an accepted take whose file has not changed, a "pass" verdict given for exactly that
take with all seven checks true (continuity = the action carries across the joins on both sides), every warned join
answered, and no open flag. --final additionally needs the bible approved by a person.
"""
import json, sys, time
from .bible import BibleError, sha
from .scene import Scene
from . import sheets, cuts

CHECKS = ("identity", "hands", "costume", "props", "location", "motion", "continuity")


def record(scene, by, verdicts):
    rp = scene.D / "review.json"
    rev = json.loads(rp.read_text()) if rp.exists() else {"shots": {}}
    for sid, v in verdicts.items():
        take, rec = scene.accepted(sid)
        if take is None:
            print(f"[review] {sid}: no accepted take to review, skipped"); continue
        entry = dict(v, by=by, at=time.strftime("%Y-%m-%d %H:%M:%S"), take=rec["take"], sha=rec["sha"], flags_seen=rec["qc"].get("flags", []))
        rev["shots"][sid] = entry
        if v.get("verdict") != "pass":
            qp = scene.D / "qc" / f"{sid}.json"; q = json.loads(qp.read_text())
            q["status"] = "rejected"; q["why"] = f"rejected in review by {by}: {v.get('notes', '')}"
            q.setdefault("rejected", []).append(rec["take"]); qp.write_text(json.dumps(q, ensure_ascii=False, indent=1))
            (scene.D / "clips" / f"{sid}.mp4").unlink(missing_ok=True)
            print(f"[review] {sid}: REJECTED {rec['take']} -> will be re-shot")
        else:
            print(f"[review] {sid}: pass ({rec['take']})")
    rp.write_text(json.dumps(rev, ensure_ascii=False, indent=1))


def gate(scene, final=False, edit=None, all_shots=False):
    """-> (ok, problems). Covers the shots and joins of one edit (the main one, or spec["edits"][edit]); all_shots=True
    checks every shot in the scene file."""
    problems = []
    in_edit = set(cuts.order(scene, edit)); pairs = set(zip(cuts.order(scene, edit), cuts.order(scene, edit)[1:]))
    try:
        scene.bible.verify(need_approval=final)
    except BibleError as e:
        problems.append(f"bible: {e}")
    rp = scene.D / "review.json"; rev = json.loads(rp.read_text()) if rp.exists() else {"shots": {}}
    fp = scene.D / "qc" / "flags.json"; flags = json.loads(fp.read_text()) if fp.exists() else {}
    for shot in scene.shots:
        sid = shot["id"]; take, rec = scene.accepted(sid)
        if not all_shots and sid not in in_edit:
            continue
        if take is None:
            problems.append(f"{sid}: no accepted take ({(rec or {}).get('status', 'not rendered')}: {(rec or {}).get('why', '')})"); continue
        if not rec["qc"].get("ok"):
            problems.append(f"{sid}: the linked take failed automatic QC")
        for key in ("still", "end_still"):
            if shot.get(key):
                ok, why = scene.still_ok(shot[key])
                if not ok:
                    problems.append(f"{sid}: {key} {shot[key]}: {why}")
        v = rev["shots"].get(sid)
        if not v:
            problems.append(f"{sid}: not reviewed on the scene sheet yet"); continue
        if v.get("take") != rec["take"] or v.get("sha") != rec["sha"]:
            problems.append(f"{sid}: the review was for a different take"); continue
        if v.get("verdict") != "pass":
            problems.append(f"{sid}: review verdict is {v.get('verdict')}")
        missing = [c for c in CHECKS if v.get(c) is not True]
        if missing:
            problems.append(f"{sid}: review did not confirm {missing}")
        if sid in flags:
            problems.append(f"{sid}: open flag: {flags[sid]['why']}")
    # joins: anything the cut report warned about needs the reviewer's written answer on the shot it leads into
    cp = scene.D / "qc" / "cuts.json"
    if not cp.exists():
        problems.append("joins not measured yet: run `review sheet` (it writes qc/cuts.json)")
    else:
        for r in json.loads(cp.read_text()):
            if r.get("class") == "missing" or (not all_shots and (r["a"], r["b"]) not in pairs):
                continue
            v = rev["shots"].get(r["b"], {})
            if r.get("warn") and not str(v.get("cut_ok", "")).strip():
                problems.append(f"join {r['a']} > {r['b']} ({r['class']}): {r['warn'][0]} -> not answered in the review (cut_ok)")
    return (not problems), problems


def main(argv):
    if len(argv) < 3:
        print(__doc__); return 2
    scene = Scene(argv[0], argv[1]); cmd = argv[2]
    if cmd == "sheet":
        cuts.report(scene)
        print(sheets.scene_sheet(scene))
        for s in scene.shots:
            sheets.shot_sheet(scene, s)
    elif cmd == "record":
        by = argv[argv.index("--by") + 1]; v = json.loads(open(argv[argv.index("--verdicts") + 1]).read())
        record(scene, by, v)
    elif cmd == "gate":
        ok, problems = gate(scene, "--final" in argv, argv[argv.index("--edit") + 1] if "--edit" in argv else None, "--all" in argv)
        print("GATE OPEN: every shot passed automatic QC and the scene review" if ok else "GATE CLOSED:\n  " + "\n  ".join(problems))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
