---
name: studio-stage
description: Put whole people into a real room picture (or any place: street, shop, forest path, a car seat) at their true size in an Ultron Engine film (calibrated photo plate, each person drawn in place, measured against the room's camera, corrected, face locked, shadow kept). Use for every wide or medium still that shows a body, for people sitting on a bed's edge, on the floor or kneeling, for a child next to adults, for a prop that must look the same in every shot, and whenever a room looks like a showroom or people look pasted on.
---

# Stage: people in a real room, at their true size

Read `docs/STAGE.md` first. The rule: **the room stays the photo, the model draws the person, arithmetic sizes them.**

## When to use
- Any still that shows more than head and shoulders. This replaces `compose`, pasted cut-outs and grey dummies.
- People sitting on an edge, sitting on the floor or kneeling (the grey-dummy route failed on every one of them).
- NOT for someone lying in bed or sitting up under covers: that is a closer shot of the bed with the `edit` recipe
  (`docs/STAGE.md`, "People in bed"). The recipe refuses those postures and says so.
- A hand prop that must be the same thing in every shot (`"holds": "DOLL"`).
- Rooms that came out as bare showrooms after a replate: go back to the photo plate and calibrate it.

## Order of work (from `ultron-engine/src`, avatar venv python)
```
PY=~/jstest/work/local-avatar/.venv/bin/python
# 1. once per location: two things of known height on its floor, at different distances
$PY -m consistency.calib <film> solve <LOC> --ref bed:0.5:0.865:0.645 --ref door:2.1:0.78:0.12
#    LOOK at bible/sheets/CALIB_<LOC>.jpg: the poles must look like people would
# 2. the still in the scene file: {"recipe": "stage", "plate": "loc:<LOC>/<variant>", "light": "...", "people": [...]}
$PY -m consistency.stage <film> <SCENE> <STILL> --dry      # guide picture: one box per person. Move "at" until right
# 3. build it: each person drawn, measured, corrected, face locked
$PY -m consistency.stills <film> <SCENE> <STILL> --force
# 4. shots on it need no blocking; render takes as usual
$PY -m consistency.takes <film> <SCENE> <SHOT>
```
MCP: `calibrate_plate`, `stage_still`, then `build_stills`, `render_takes`.

## Rules
- `at` is where the **feet touch the floor**, as shares of the picture. Sizes are never given: they follow from `at`.
- Never write a size into `doing` or the prompt ("small", "tall", "far away"). The camera maths decides.
- `doing` is about this one person. Naming someone else in it ("looks at his mother") makes the edit draw them.
- Light is described once per still in `light`, in words about lamps and windows, never about the people.
- Keep faces readable when identity matters: `facing` `camera`, `left` or `right`. `profile` and `away` cannot be measured.
- A prop goes in with `holds`. Give the prop `"size_m"` in bible.json so its size is checked too.
- The shadow the edit drew is kept where the person touches the room (feet, or the seat of someone sitting: full up to
  0.25 m, gone by 0.60 m); higher up the plate stays as photographed. `"shadow"`: `true` (default), `false` (none),
  `"all"` (at every height: someone against a wall under a hard light).
- A take on a staged still is held to it, and fails four tests: a camera that **travelled** (near things grew more
  than 5 percent a second against far ones, `hold.travel_rate_per_s` in the take's record); one that **moved through
  the place** (the near ground slid more than 1.5 percent of the picture's height a second against the far
  background, `hold.slide_rate_per_s`: a rise or a sideways track); one that **pulled back** under x0.84 (taking it
  back blurs it); and a room that keeps changing more and more (put back over the last third more than 0.17 above the
  first third's and over 0.20). Render again with a camera that stays put; a wanted move needs a layout clip from the
  blockout. A forest declared `"alive": "all"` still has its trunks and ground measured for these.
- A held take keeps the plate's sharpness where nobody is and nothing lives (the video model softens backgrounds as a
  take goes on): `hold.detail` "room". `"detail": "take"` on a shot keeps the take's own detail everywhere.
- Trees, water, fire, screens, flags, curtains in wind: declare them `"alive"` on the location in bible.json (`"all"`
  or boxes `[x0, y0, x1, y1]` of the plate; a still or shot may override, `false` switches off), or the hold freezes
  them. There only a new or vanished object is put back; leaves keep moving.
- Real heights for references: door 2.1 m, bed 0.5 m, bedside table 0.55 m, dining table 0.75 m, chair seat 0.45 m,
  sofa seat 0.42 m, kitchen counter 0.9 m, fridge 1.7 m, switchboard centre 1.3 m.

## Places that are not rooms
Street, courtyard, forest path, shop, office, a seat in a car: the same recipe (`docs/STAGE.md`, "Places that are
not rooms"). A still that uses none of this gets exactly the prompt and numbers it had before.
- Words: the location in bible.json says `"ground"` (what people stand on: `pavement`, `grass`, `sand`; default
  `floor`) and `"place"` (`street`, `forest`, `café`; default `room`); a still may override either. Outside a room a
  sitter needs `"on"` (`"on": "the bench"`): only in a room is it the edge of the bed by default.
- Postures for any place: `walking`, `running`, `crouching`, `leaning` (needs `"on"`: `"on": "the wall"`), and
  `sitting` with `"feet": "off"` (a high wall, a bicycle, a car seat, a swing: "sits on {on}"). Their heights are
  estimates (0.97, 0.93, 0.60, 0.97 of the person's height; 18 Nov 2026): look at the guide and the still.
  With `"feet": "off"`, `at` is the point on the ground straight below the seat, not the feet; the size is read from
  the head.
- `"level_m"`: the feet are that many metres above the calibrated ground (a step, a kerb 0.15, a low stage, a rock;
  negative below). `at` stays where the feet are in the picture. Refused within 15 percent of the camera height.
  Slopes are not modelled: on a hill give each person a `level_m`.
- Calibrating outdoors: `calib solve` with two references at different depths, or one with `--horizon` (the sea line,
  or where parallel lines on the ground meet). Heights: door 2.05, car roof (hatchback 1.50, sedan 1.45, SUV 1.70),
  auto-rickshaw roof 1.70, kerb 0.15, bench or chair seat 0.45, table 0.75, shop counter 1.05, bicycle saddle 1.00,
  motorbike seat 0.80, one storey floor to floor 3.0, an adult already standing in the plate 1.65 to 1.75.

## Free poses, animals, hidden faces (`docs/STAGE.md`, "Free poses, animals, people with no readable face")
- Any pose the list does not have: `"posture": "free", "pose": "crawls on hands and knees", "tall_m": 0.5` (the
  height from the ground to the top of the head, or the highest point, in that pose), and for anything long `"wide_m"` (how far it reaches
  across the picture: a dog side-on 0.9, a crawling man 1.2). Fitted like the ground postures, nothing else checked.
- An animal (`"kind": "animal"` in bible.json; one costume with `"seed": true`; front, back and side bodies) is only
  `free`: `"pose": "stands on all four legs", "tall_m": 0.75, "wide_m": 1.0` (a medium dog side-on). Facing left /
  right / profile it is drawn from its side master (mirrored for the right); `"seed_view": "side"` when its seed is
  side-on (then the side master is the seed). A missing master is replaced by the nearest one and the still says so.
  No `holds`.
- `"face": false` on a character (a ghost with her hair over her face, a mask) or on a costume (a veil down), with
  `"hidden"`: what hides the face, as a statement (required). Drawn and checked like anyone, but no face lock, no
  identity, flagged "checked by eye"; the hidden words are in every prompt, and a face that shows throws the try away
  and fails the still. Its costume master and front body
  are judged BY EYE (the first whole of three), back and side BY LOOK against the front: the sheet says which. A `"turn"` naming them is refused. Look at every still and take for who it is.

## What the recipe checks and corrects by itself (18 Nov 2026; `docs/STAGE.md`, "What happens for each person")
- People after the first are drawn ALONE (the cut of the empty room, no "keep the people already there") and laid in,
  far ones first; only someone whose target box overlaps an already drawn person's by more than 15 percent sees
  them. Then the clothes check guards: torso and legs colours nearer another cast member's full-length master than
  their own throws the try away and the rest is drawn alone. Needs a full-length master per person.
- Place: `e` = (drawn feet - `at`) / target height must lie in -0.10 to +0.20. Standing, walking, running, leaning,
  crouching, kneeling and sitting on the floor are FITTED when the size or the place is off (one scale 0.25 to
  1.35 about the feet, never larger than the edit drew it; feet in the band stay, feet outside it move to the target,
  at most 0.75 target heights or half the cut): far, small people (down to about 45 px tall) are possible now.
- Sitters (on a chair, a bench, a bed's edge, a wall): `at` is the floor point under the FRONT of the seat. They are
  sized by the head over that point (legs hidden by a table do not matter), accepted from 0.88 to 1.12, checked only
  across (within 0.6 of the target's width), never fitted.
- A cut already sent, or one within 4 px of it, is never sent again (the edit is deterministic). After "the edit
  painted a new room" the next cut is half as large again (never so large that the fit would go under 0.28).
- A soft contact shadow is added under feet where the edit drew none (under 12 percent darkening): `"shadow": false`
  switches it off with the rest.
- Dark places: a figure is held to 1.8 x the plate's light round it (mean of the 50th and 75th percentile, + 12);
  `"exposure": 0.7` overrides. Its colours are never moved toward the plate's.

## Reading the record (`stills/<NAME>.json`, block `stage`; every try in `stills/_work/<NAME>/stage.json`)
- `people[].size_x`: the drawn figure against the room's demand. 0.92 to 1.09 is accepted; `tries` shows the corrections.
- `people[].tries[]`: the prompt sent, `crop`, `alone`, `room_kept`, `clothes`, `size_x`, `e`, `fit`, and `why`.
- `people[].fit`: scale, shift_px, ratio_before, e_before when the figure was fitted (the figure box is the one after).
- `people[].exposure`, `exposure_rules` (old / new); `drawn_with_others`, `alone_why`.
- `people[].identity`: likeness to the master, measured in the cut where the face is large. Under 0.50 on a face turned to
  us fails the still.
- `people[].holds.ok`, `prop_tries[].prop_m`: the prop went in, at about its real size.
- `scale.bodies` on the still and on every take from it: the figures against the still's layout record.

## What it cannot do
See the end of `docs/STAGE.md`: people in bed, hidden feet, overlapping people, a travelling camera, a steeply tilted plate.
