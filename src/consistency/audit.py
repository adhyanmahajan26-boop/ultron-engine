"""Re-check an OLD-format film (shots.json + stills.json + clips/<id>.mp4) with the new checks, without rendering.

usage: python -m consistency.audit <project> [SHOT ...]
For every shot it works out which bible characters should be in frame (by following the still's edit references back
to the cast portraits), then runs the same automatic QC the new runner uses: identity against the MASTER gallery,
extra faces, hands, glitches and place jumps. Writes qa/audit_new_qc.json and prints how many of the takes that the
old pipeline shipped would be rejected today. Words are not re-checked (the old run already measured them).
"""
import json, pathlib, sys
from .bible import Bible
from .shotqc import qc_take


class OldProject:
    def __init__(self, project):
        self.P = pathlib.Path(project).resolve(); self.bible = Bible(self.P); self.T = self.bible.T
        self.shots = json.loads((self.P / "shots.json").read_text())
        self.stills = {s["name"]: s for s in json.loads((self.P / "stills.json").read_text())}
        self.spec = {"stills": {}}
        self.cast = list(self.bible.chars)

    def chars_of_still(self, name, depth=0):
        if name in self.cast:
            return {name}
        for c in self.cast:
            if name.startswith(c + "_"):
                return {c}
        s = self.stills.get(name); out = set()
        if s and depth < 4:
            for r in s.get("refs", []):
                out |= self.chars_of_still(pathlib.Path(r).stem, depth + 1)
        return out

    def shot_chars(self, shot):
        return {c: {"face": True, "must_face": False} for c in sorted(self.chars_of_still(shot["still"]))}


def main(argv):
    if not argv:
        print(__doc__); return 2
    op = OldProject(argv[0]); want = set(argv[1:]); rows = []
    for s in op.shots:
        if want and s["id"] not in want:
            continue
        clip = op.P / "clips" / f"{s['id']}.mp4"
        if not s.get("frames") or not clip.exists():
            continue
        chars = op.shot_chars(s)
        still = op.stills.get(s["still"], {})
        shot = {"id": s["id"], "kind": "beat", "still": s["still"], "crowd": not chars,
                "hands": {"max": 2 * max(1, len(chars)), "expected": False}}
        r = qc_take(op, shot, clip.resolve())
        r["chars"] = sorted(chars); r["still_kind"] = still.get("kind", "cast portrait")
        rows.append(r)
        print(f"{s['id']:5s} {'PASS' if r['ok'] else 'FAIL'} chars {r['chars']} {r['fails']} flags {r['flags']}", flush=True)
    out = op.P / "qa" / "audit_new_qc.json"; out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    bad = [r for r in rows if not r["ok"]]; flagged = [r for r in rows if r["ok"] and r["flags"]]
    idf = [r for r in bad if any("identity" in f or "not clearly" in f or "face" in f for f in r["fails"])]
    print(f"\n{len(rows)} shipped takes re-checked: {len(bad)} would be REJECTED today ({len(idf)} for identity), {len(flagged)} more flagged for review, {len(rows) - len(bad) - len(flagged)} clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
