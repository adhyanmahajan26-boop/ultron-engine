---
name: studio-scale
description: Keep people, rooms and furniture in true proportion in an Ultron Engine film (measured plan, real-scale 3D blockout, one camera per film, room plates remade from the blockout, scale checks on stills and takes). Use when people look too big or too small for a room, door or bed, when a child is the wrong height next to an adult, when a room seems to change size between shots, or before shooting any new set.
---

# Scale: true proportions, for any film

> **18 Nov 2026: for stills with whole people use the `studio-stage` skill, not the still route below.** People are drawn
> in place on the room's calibrated PHOTO plate and measured (`docs/STAGE.md`). The replate / adopt / paste / grey-dummy
> route below gave true sizes and bad pictures. This skill stays for the plan, for layout clips of moving shots, and
> for reading the scale checks.

Read `docs/SCALE.md` first. The rule of the whole feature: **sizes come from a measured plan, never from a prompt.**

## When to use
- People are out of proportion with the room, a door, a bed or each other.
- A room looks a different size in different shots (mixed lenses and camera heights).
- A new film or a new set: do this before any plate or still is made.

## Order of work (from `ultron-engine/src`, avatar venv python)
```
PY=~/jstest/work/local-avatar/.venv/bin/python
$PY -m consistency.watch scale <film>                    # 0. where the film stands; follow its next_actions
# 1. write <film>/bible/plan.json: rooms in metres, doors, furniture, each character's height, ONE camera
$PY -m consistency.blockout <film> build                 # 2. the set at true size; fix the plan until ok is true
$PY -m consistency.blockout <film> plate <ROOM> <view>   # 3. grey still per room view (1 second each); LOOK at it
$PY -m consistency.blockout <film> replate <ROOM> <view> # 4. photo plate from the grey still (GPU image edit)
#    open blockouts/scaled/<LOC>__master.overlay.jpg: doors, walls and furniture must sit on the bright lines
$PY -m consistency.blockout <film> adopt <ROOM> <view>   # 5. only after a person approves; then re-lock the bible,
#    rebuild the stills on that plate (stills --force) and re-shoot their shots
# 6. per shot: add "blocking" (who is where, in metres), try it dry, then render the grey clip and set "control"
$PY -m consistency.blockout <film> shot <SCENE> <SHOT> --dry
$PY -m consistency.blockout <film> shot <SCENE> <SHOT>
# 7. render takes as usual: the scale checks run with the other take checks
```
MCP: `watch_scale`, `blockout_build`, `blockout_plate`, `blockout_shot`, `replate_room`, `adopt_plate`.

## Rules
- **One camera per film** (`plan.camera`). A shot departs from it only with `"camera": {..., "why": "..."}`.
- **A face is only large when the camera is close.** For a close-up move the camera in the blocking. Never scale a
  person up, and never put `scale` above 1 on a composed still to "fix" a small person: fix where the camera stands.
- Real sizes to remember: door 0.9 x 2.1 m, ceiling 2.8 m, table top 0.75 m, chair seat 0.45 m, bed 0.5 m high,
  kitchen counter 0.9 m. An adult's eyes are at 0.94 of their height; seated, at seat height + 0.46 of their height.
- A person next to a door: the top of an adult's head is 30 to 45 cm under the top of the frame of the door.
- Use `--dry` to frame: it prints where each face lands and how wide it is. Under about 14 px between the eyes the
  face checks cannot measure, which is fine for a wide shot and wrong for a shot about a face.
- Adopting a plate is a person's decision. Show them the overlay first.

## Reading the results
Take and still records get a `scale` block:
- `people`: `"KABIR>NAINA": {eyes_apart_m, plan_m, error_m}`. Fails beyond 15 cm.
- `layout`: per person `size_x` (1.0 = the size the scaled layout gives) and `off_by`. Fails outside 0.78 to 1.28.
- `room`: per person `comes_out_m` against the plan height. Fails beyond 20 cm at the eyes.
A failure means the picture is wrong, not the bar. Fix in this order: the still (is the person composed at the right
size on a plate from the blockout?), the blocking (is the dummy where the story needs it?), the control strength
(raise it if the model wandered from the layout), then the prompt (name the door or furniture the person is next to).

## What it cannot do
Hand props have no ruler, old plates with an unknown camera only get the people check, and a camera that really
travels through a room needs a layout (the plate match only covers a still camera, a crop or a slow push-in).

## Before any plate is remade: look at the grey picture (17 Nov 2026)
The picture model copies the grey picture and invents what it leaves open. Reject the grey picture, not the plate, when:
- a doorway is an empty hole (doors must be closed leaves with ONE handle; open one only where the shot needs it:
  plate `--open FRONT_DOOR=85`, blocking `"doors": {...}`),
- two frames or two walls sit a few centimetres apart (neighbouring rooms must be one wall, 0.1 m, apart in the plan;
  `blockout build` lists this under problems),
- a loose prop stands in the room (mark it `"prop": true` in the plan; name it in a shot's `"props"` when needed),
- a piece of furniture does not read as what it is.
Then, on every remade plate, count doors, handles and furniture against the grey picture and the report's `in_view`
line. One extra door, handle, bench or window is a reject: run `replate` again, do not adopt.

## People in a still: never place them by hand (17 Nov 2026)
Give the shot a `"blocking"`, then make its still from it: `"stills": {"X": {"recipe": "blocking", "shot": "ID", "frame": "0"}}`
(`"last"` for an end still). The room plate must be adopted from the blockout and the characters need full-length
masters (`bible bodies`, each costume with `"legs"`), or standing people fall back to grey dummies that the edit has to
draw. Look at every back master on the bible sheet for front details drawn on the back (buttons, a pocket); redo one
with `bible_bodies(film, [CHAR], costume, view="back", force=True)` (the front is not touched), then accept and re-lock. Preview with `blockout still <SCENE> <SHOT>`: look at the base picture and at `people[].mode` and `toward_deg`
before spending an edit. Old `compose` stills (crop, scale, x, y) are only for close-ups of one face.

## Reading `bodies` and `sized` (18 Nov 2026)
`scale.bodies.people.<CHAR>.size_x` is the figure's height against the layout's dummy (1.0 is right; fails outside 0.8
to 1.2). `scale.sized: false` on a shot with a blocking is a failure, not a pass: nothing was measured. A figure that
measures 1.0 but looks too big is staging, not scale: someone close to a wide lens in front of a far door. Move them
back in the blocking, or raise the camera; do not shrink the person. After restaging a shot, render its layout again
(`blockout shot`) before shooting: a take is refused against a layout made from the old blocking.
