---
name: studio-finish
description: Finish an approved Ultron Engine take for realism and face identity (Refine Details pass, face swap from the master, drift check, second face scorer). Use after a shot is accepted, when faces score low against the master, when skin looks too smooth, or when testing which finish settings look most real.
---

# Finish: realism and identity on an approved take

Read `docs/FINISH.md` first. The rule of the whole step: **approve first, finish second, score the finish separately.**

## When to use
- A take passed its checks but the face is weak against the master (0.40-0.55): run `facefix`.
- Skin looks smooth or "AI-clean" and the person wants it more real: run `refine` + `facefix`.
- Never to rescue a take that failed. Finishing only runs on an accepted take.

## The commands (run from `ultron-engine/src` with the avatar venv python)
```
PY=~/jstest/work/local-avatar/.venv/bin/python
# compare settings without touching the film (writes <take>_fin_<NAME>.mp4, prints a JSON report):
$PY -m consistency.finish <film> <SCENE> <SHOT> --steps facefix --detail 0.5 --variant ff05
$PY -m consistency.finish <film> <SCENE> <SHOT> --steps refine,facefix --prompt look --variant look_ff
# make it the shot (record + link; the review, edit and chained shots then read the finished clip):
$PY -m consistency.finish <film> <SCENE> <SHOT> --steps facefix
# check any two clips against each other:
$PY -m consistency.finish check <unfinished.mp4> <finished.mp4> <film> NAINA,KABIR
```
Or put `"finish": ["facefix"]` (and optional `"finish_opts"`) on a shot or on the scene: `consistency.takes` then finishes
each take right after it is accepted. MCP: `finish_takes`, `finish_check`.

## Reading the report
`ok` is true only when all of these hold: the finished clip passes the same take checks; identity did not fall more than
0.05 against the master (and on the second, independent scorer); the face stays where it was (within 2% of the frame
width, size 0.9-1.1, landmark shape within 0.035); the mouth still moves with the take (0.5 or more); no face lost.
`notes` are for the eye, e.g. "the finished face is softer than the take". Look at the clip before trusting a pass.

## What is known (17 Nov 2026, Flat 1104 shot E03, two parents in a dark doorway)
| Finish | Naina / Kabir vs master | Face detail N / K | Moves like the take | Cost |
|---|---|---|---|---|
| none (the take) | 0.43 / 0.58 | 17 / 35 | - | - |
| facefix, detail 0.5 | 0.63 / 0.60 | 14 / 22 | yes (mouth 0.97-0.99) | 36 s CPU + 33 s checks |
| refine redraw, story prompt | 0.21 / 0.27 | 33 / 37 | mostly (mouth 0.59) | 2.6 min GPU; fails: other people |
| refine redraw (story) + facefix 0.5 | 0.64 / 0.74 | 21 / 20 | mostly | 2.6 min GPU + 35 s CPU |
| refine single + first frame pinned | 0.43 / 0.55 | 19 / 36 | yes | 7-9 min GPU; adds almost nothing |
Untested: refine with the rendering-only ("look") prompt, which is what the add-on's card asks for; facefix at detail
0.8-1.0 on top of a refine; close-ups.

## Rules
- The swap softens skin. `--detail` lays the clip's own fine detail back over the face: higher keeps more skin and less
  of the master's identity. Test 0.5, 0.8, 1.0.
- `refine` in `redraw` mode re-draws faces: it must be followed by `facefix`, and it is refused on a chained shot
  (the join would break). On chained shots use `facefix` alone or `--mode single`.
- Finish a shot BEFORE rendering shots that are chained to it: they start on the finished frame.
- A finished clip changes the take the reviewer approved, so the scene review must be recorded again for that shot.
- The refine step is a GPU render and takes the heavy lock. One at a time. Post each result with a picture as it lands.
- Licences: the swap and scorer models (inswapper_128, hyperswap, glintr100, from FaceFusion / InsightFace) are
  published for research and non-commercial use. This studio is private and nothing is sold (Addy, 17 Nov 2026), so
  that is fine here; raise it again only if something is to be sold.
- The proper Refine Details workflow (upscale first, overlapping 1024x576 tiles, a face reference on a grey canvas) is
  not in the MLX runner. What runs here is a single-tile approximation.
