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

## What is known (17 Nov 2026, Flat 1104 shot E03: two parents in a dark doorway, Kabir speaks, Naina is silent)
Face match against the master (20th percentile), fine detail inside the face, same take, same seed.
| Finish | Naina / Kabir | Face detail N / K | Cost | Notes |
|---|---|---|---|---|
| none (the take) | 0.43 / 0.58 | 17 / 35 | - | - |
| facefix, detail 0 | 0.67 / 0.61 | 16 / 23 | 38 s CPU | strongest identity, smoothest skin |
| facefix, detail 0.5 | 0.62 / 0.60 | 16 / 28 | 39 s CPU | |
| facefix, detail 1.0 | 0.56 / 0.59 | 17 / 33 | 39 s CPU | keeps the take's skin; movement and lip-sync unchanged |
| facefix, detail 1.0, detail_scale 25 | 0.51 / 0.58 | 17 / 34 | 40 s CPU | coarser folds return, less identity |
| refine redraw, story prompt (no swap) | 0.21 / 0.27 | 33 / 37 | 2.6 min GPU | fails: other, older people |
| refine redraw (look) + facefix | 0.67 / 0.78 at detail 0.5, 0.59 / 0.70 at 0.8 | measured before the detail fix | 2.5 min GPU + 40 s | Naina's held breath becomes a gasp (her mouth match 0.31-0.35) |
| refine redraw (story) + facefix 0.8 | 0.55 / 0.64 | measured before the detail fix | same | same gasp |
| refine single + first frame pinned | 0.43 / 0.55 | 19 / 36 | 7-9 min GPU | adds almost nothing |
The facefix rows are after the detail fix of 17 Nov (commit after bd128ab): before it `--detail` had no measurable effect.
Refine + facefix needs re-measuring with the fixed detail setting; close-ups are untested.

## Rules
- The swap softens skin. `--detail` (0..1) lays the clip's own fine detail back over the swapped face, in the frame, for
  everything finer than face width / `--detail-scale` (default 40). More detail = more of the take's skin and a little
  less of the master's identity. Start at 1.0 for a take, try 0.5-0.8 after a refine.
- The mouth check fails a finish only for the character who SPEAKS in the shot (lip-sync). For silent characters a
  changed mouth is a note: look at the expression and let the person judge it.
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

## Three more things the report measures (17 Nov 2026)
- `frame`: was the whole picture zoomed or moved (fails outside x0.985 to x1.015).
- `drift.<CHAR>.face_x`: is the face redrawn larger or smaller (fails outside 0.95 to 1.05; refine typically gives
  x1.01 to x1.03 on a man with a beard, which reads as a bigger head once the face is also brighter).
- `lights`: did a light of the take go dark. The look prompt put a phone torch out in every test; use the story
  prompt for shots with a practical light, or `--keep "the phone torch glows bright white"` with the look prompt.

## Someone turns to face the camera: `"turn": true` on the shot (17 Nov 2026)
The start picture is a back view, so the model invents the face and no take can pass identity. Put `"turn": true` on
the shot (and take any lowered `id_min` off it). The master face then goes on BEFORE the take is judged; the raw
render is kept in `clips/_raw/`; a second face network must agree. Read "A face that only appears during the shot"
in `docs/FINISH.md`. Give the shot a layout clip when more than one person or a doll is in it, so the right face is
chosen by place. Do not use it for shots whose start picture already shows the face: those are approved first and
finished second.
