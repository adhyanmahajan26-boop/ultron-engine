# Scale: people, rooms and furniture in true proportion

The video model has no idea how big anything is. A man comes out the height of a door handle, a bed fills a room, a
child is as tall as her mother. Nothing in a prompt fixes that. What fixes it is giving the film real measurements and
making every picture start from them:

1. **A measured plan** (`<film>/bible/plan.json`): every room in metres, doors and windows, furniture, each character's
   height, and ONE camera for the whole film.
2. **A 3D blockout** built from the plan at true size (Blender, grey boxes, seconds, no AI model).
3. **Shots laid out in the blockout**: a dummy of each character's real height stands or sits where the shot says, the
   film camera looks at it, and the grey clip becomes the shot's `control` (the layout model follows it frame by frame).
4. **Room plates remade from the blockout**, so the photo of the room has the blockout's geometry and camera.
5. **Checks on every still and take** that measure people against each other, against the layout and against the room.

Code: `src/consistency/scale.py` (plan, camera rule, checks), `src/consistency/blockout.py` (build, plate, shot,
replate, adopt), `src/layout3d/blender_build.py` (the Blender side). Works for any film that has a plan.

## The plan

```json
{
 "camera": {"lens_mm": 28, "sensor_mm": 36, "height_m": 1.5, "why": "small rooms; standing eye height"},
 "people": {"KABIR": {"height_m": 1.78}, "NAINA": {"height_m": 1.65}, "ISHAAN": {"height_m": 1.22}},
 "sets": {"FLAT1104": {"ceiling_m": 2.8, "rooms": {
   "BEDROOM": {"at": [-5.15, 3.65], "rot": 0, "size": [4.2, 5.0],
     "openings": [{"id": "DOOR", "wall": "front", "from": 1.65, "width": 0.9, "height": 2.1, "kind": "door", "to": "HALLWAY"},
                  {"id": "WINDOW", "wall": "left", "from": 2.4, "width": 1.4, "height": 1.3, "sill": 0.9, "kind": "window"}],
     "furniture": [{"id": "BED", "type": "bed_double", "at": [2.1, 3.92], "rot": 0}, {"id": "NIGHTSTAND", "type": "nightstand", "at": [3.2, 4.75]}],
     "views": {"front": {"cam": [2.1, 0.3], "look": [2.1, 5.0, 0.8]},
               "reverse": {"cam": [2.1, 4.2], "look": [2.1, 0.0, 1.2], "height_m": 1.3, "why": "from the headboard end"}}}}}}
}
```

- A room is a rectangle: `size` = [width, depth] in metres. Inside a room, `x` runs from its left wall and `y` from the
  wall behind the front camera (the "front" wall) to the wall it looks at (the "back" wall).
- `at` and `rot` place the room in the flat, so doors line up and a camera can look from one room into the next.
- `openings`: `wall` front | back | left | right, `from` = distance along that wall, `width`, `height`, `sill` for windows.
- `furniture`: a `type` from the standard list gives the real size (bed_double 1.6 x 2.0 x 0.5, table_dining 0.75 high,
  chair seat 0.45, counter 0.9, wardrobe 2.2 ...; see `STD` in `scale.py`), or give `size` [across, deep, high] yourself.
- `views` are the camera positions the room's plates are filmed from. Room IDs and view names should match
  `bible/sets.json` (docs/SETS.md), which says which bible location is the plate of which view.
- Defaults when a film says nothing: 35 mm lens, 1.55 m high, 2.8 m ceilings, 0.9 x 2.1 m doors.

## One camera per film

`plan.camera` is the film's lens and camera height. Every plate and every layout uses it. A view or a shot may depart
from it only by saying so: a `height_m` / `lens_mm` on the view, or `"camera": {"lens_mm": 50, "why": "..."}` on the
shot. `watch scale` lists every shot that departs and complains when one gives no reason.

Why it matters: mixing lenses and heights between shots of the same room is what makes the room seem to change size.
And with real scale **a face is only large when the camera is close**. To get a close-up, move the camera in the
blocking (or use a longer lens with a reason). Never enlarge a person.

## Commands (from `ultron-engine/src`, avatar venv python)

```
PY=~/jstest/work/local-avatar/.venv/bin/python
$PY -m consistency.watch scale <film>                      # where the film stands, what to do next
$PY -m consistency.blockout <film> build                   # the set at true size, measured back against the plan
$PY -m consistency.blockout <film> plate <ROOM> [view]     # grey still of a room view through the film camera
$PY -m consistency.blockout <film> replate <ROOM> [view] [--variant night] [--tries 2]   # photo plate from the grey still
$PY -m consistency.blockout <film> adopt <ROOM> [view] [--variant night]                 # after a person has looked
$PY -m consistency.blockout <film> shot <SCENE> <SHOT> [--dry]    # grey layout clip from the shot's "blocking"
$PY -m consistency.blockout <film> layout <NAME> <blocking.json> [--frames 121] [--dry]  # the same, from a file
```
`--dry` writes only the numbers (where each face lands, how many pixels wide it is), so framing can be judged before
anything is rendered. MCP: `watch_scale`, `blockout_build`, `blockout_plate`, `blockout_shot`, `replate_room`,
`adopt_plate`.

## Blocking a shot

```json
"blocking": {"room": "BEDROOM",
  "camera": {"from": [2.1, 0.3], "look": [1.65, 4.3, 1.1],
             "moves": [{"frame": 121, "from": [1.85, 2.5], "look": [1.65, 4.3, 1.05], "height_m": 1.3}]},
  "people": [{"char": "NAINA", "at": [1.65, 4.3], "posture": "sitting", "seat_m": 0.5, "facing": 180,
              "moves": [{"frame": 95, "at": [1.2, 3.0], "facing": 150}]}]},
"control": "blockouts/scaled/S5_NIGHT3_E03.mp4"
```
`camera.view` starts from a room view instead of `from` / `look`. `facing` 180 looks at the front camera. The report of
`blockout shot` gives the `control` path and, for the first and last frame, where each person's eyes land and how wide
the face is. A face under about 14 pixels between the eyes (further than about 3.5 m on a 28 mm lens at 1024 wide) is
too small for the face checks: that is a wide shot, judge it by eye.

## Remaking plates

`replate` gives the image model two pictures: the grey still (geometry, camera) and the old plate (materials, light,
mood). It writes `blockouts/scaled/<LOC>__<variant>.png` and `.overlay.jpg`, the blockout's edges drawn over the new
plate, with a rough 0 to 1 `geometry_match`. A person looks at the overlay. If the doors, walls and furniture sit on
the lines, `adopt` makes it the location master (the old one is kept in `blockouts/scaled/replaced/`), records which
blockout view it came from, and then: renew the bible lock, rebuild the stills on that plate, re-shoot their shots.
Variants (night, etc.) made from an adopted master afterwards inherit its camera.

## The checks

They run inside the normal checks whenever the film has a plan: all three on takes, `people` and `room` on stills
(a still has no layout clip). Each is skipped when it has nothing to measure. A face is the ruler: the distance between the eyes is about 63 mm in an adult and 56 mm in a
young child, so a face tells how many pixels a metre is at that person's depth.

| check | needs | what it measures | fails at |
|---|---|---|---|
| people | two standing people at about the same depth | the difference between their eye lines in metres, against the difference of their heights in the plan | 15 cm (flag 9 cm) |
| layout | a shot on a scaled layout (`control` from the blockout) | each face's size and place against where the dummy projects | size outside x0.78 to x1.28 |
| room | a scaled layout, or a location plate adopted from the blockout | each person's eye height above the floor from the camera's own geometry: "Kabir comes out 1.52 m tall, the plan says 1.78 m" | 20 cm (flag 12 cm) |

The room check on a plate first matches the frame to the plate, so a crop or a slow push-in still measures; a shot
whose camera really travels needs a layout instead. Sitting people are only measured on a layout (the dummy knows the
seat height). Thresholds are in `cfg.py` (`scale_*`).

## What it does not do
- It does not judge props a person holds (a phone, a cup). Those have no face to measure against.
- Old plates that were not remade from the blockout have an unknown camera: only the people check can run on them.
- A model can still ignore a layout. The layout check and the room check then fail the take; change the direction or
  the control strength, do not loosen the thresholds.

## What the grey set must get right (fixed 17 Nov 2026, after the first plates came out with doubled doors and stray handles)

The picture models copy whatever the grey picture shows, and invent whatever it leaves open. So:
- **Neighbouring rooms stand exactly one wall (0.1 m) apart** in the plan. Both rooms then describe the same wall and
  it is built once. Rooms that touch put each room's wall inside the other room: doubled walls, doubled door frames.
  `blockout build` reports this, and a doorway whose two rooms disagree about where it is, as problems.
- **Every door is a real door: closed, hung on hinges, with exactly one lever handle per face at 1.0 m.** An empty
  hole gets filled with an open door at some angle, a view into a room, and handles wherever. In the plan an opening
  of `kind` "door" may say `"hinge": "left" | "right"` (which end of the opening along its wall; the handle sits at
  the other end) and `"swing": "out"`. A plate opens a door with `--open FRONT_DOOR=85`; a shot with
  `"doors": {"FRONT_DOOR": {"open": 0, "moves": [{"frame": 30, "open": 85}]}}` in its blocking (positive degrees
  swing into the room that declares the door). "arch" is an open archway, "glass" a glazed door with two panes and
  an upright between them, "window" a window with a bar.
- **Loose props are not architecture.** Furniture marked `"prop": true` (moving boxes, a rolled carpet) is left out
  of plates and layouts, or it becomes a fixed pillar in every picture. A shot that needs one names it:
  `"props": ["BOXES"]` in its blocking.
- **Furniture must read as what it is.** A bed is a base, a mattress, pillows and a headboard (one plain block came
  out as a bench at the foot of the bed). Soft furniture has rounded edges.
- **Each kind of thing has its own grey and a dark outline** (floor, wall, ceiling, frame, door, handle, furniture,
  person), under an even light: with the default light every wall on one side was near black and read as a hole.
  All walls are one object, so no seam is drawn where two pieces of a wall meet.
- **The plate prompt names exactly what is in view** (`in_view` in the replate report: "a closed door (centre), a
  window (far left) ... exactly 1 door, one lever handle, nothing else"), taken from the blockout's own projection,
  and tells the model to take only materials and light from the old plate, never its doors or layout.
- `replate` marks a candidate that follows under 70% of the blockout's lines as a problem, and `adopt` refuses one
  under 60% unless `--force`. The number is rough: always count doors and handles against the grey picture by eye.

## Plates come from the grey picture and words, never from an old photo (17 Nov 2026)

Tried and rejected: giving the image model the grey still plus the old plate "for materials". It copies the old
plate's CONTENT too: a second archway, the front door at the edge of the frame, a second sofa, the moving boxes, a
bench at the foot of the bed. So `replate` now sends the grey still as the only picture. Materials and light come in
words from the plan:
```json
"sets": {"FLAT1104": {"look": {"materials": "walls and ceilings painted warm off-white, white skirting boards",
                                "light": "soft hazy daylight through the windows, no lamps on"},
  "rooms": {"LIVING": {"name": "the living room of flat 1104", "look": "floor of large pale beige polished tiles",
     "openings": [{"id": "FRONT_DOOR", "...": "...", "look": "a dark brown panelled wooden front door with a steel lever handle"}],
     "furniture": [{"id": "SOFA", "...": "...", "look": "a grey fabric two-seat sofa wrapped in clear plastic sheeting"}],
     "views": {"door": {"cam": [0.7, 5.3], "look": [5.0, 2.4, 1.15], "desc": "the living room seen toward the front door"}}}}}}
```
The prompt is built from these: the room's `name`, the `in_view` list (each thing with its own `look`, left to
right), the set's materials plus the room's `look`, and the light. One set of words for the whole flat is also what
keeps the walls and floors the same from room to room. `--look plate` (with `--style-from loc:ID` for a view that has
no plate) still sends an old plate as a second picture, for comparison only.

A view the bible does not know (a new camera position in a room) is replated the same way. `adopt` then creates the
location: the candidate becomes `refs/<LOC>.png` and the master, the entry goes into `bible.json` (variants copied
from the room's main location), and the room gets the view in `sets.json`. For any adopted master the other versions
(night ...) are remade from it by the bible's own variant edits, with the variant prompt cut down to "keep the exact
same room ... change only <the light>": the old variant prompts list things the old plate had (boxes, a half-open
door) and would paint them back. Old masters and variants are kept in `blockouts/scaled/replaced/`.
After any adopt the bible lock no longer matches (and the set lock, for a new view): nothing renders on the film
until `bible lock --by NAME` is run again. That lock is provisional; a person's approval is recorded separately.

## Lessons from the first real plates (17 Nov 2026)
- **A retry must be a different attempt.** The edit model returns the same picture for the same words and size. Each
  `replate` run now walks on through a pool of wording x size pairs (15 for the text look), remembers where it
  stopped, and keeps every attempt (`<LOC>__master.a<N>.png` and its overlay). `--seed N` picks the starting pair.
  `adopt --attempt N` takes the one a person chose, whatever the score said.
- **The geometry number is not a judge.** It passed a plate with doubled doors (0.73) and failed a clean one (0.59).
  It only orders the attempts and flags anything under 0.50. `adopt` no longer refuses on it.
- **Say how a door is seen.** In a corridor the side doors are edge-on. Told "a white door with a lever handle", the
  model turned one to face the camera and gave it two handles. The blockout now records how squarely the camera sees
  each opening (`turn_deg`), and `in_view` writes "in the left wall: a white panelled door, seen edge-on ... a narrow
  upright strip" and counts only the doors that face the camera for handles.
- **Look text names surfaces, not things.** "Daylight through the windows" made two windows appear in a view without
  one; "white light switches" made fifteen switch boards. Write "daylight from out of view"; leave out anything that
  is not in every view of the room. Things belong in the plan as openings or furniture with their own `look`.

## Stills straight from the blocking (17 Nov 2026)

A still with people used to be a chain of hand-tuned compose steps (crop, scale, x, y per person), tied to nothing:
three head-and-shoulders cut-outs lined up on the bottom edge, everyone the same height. Now a still can BE a frame
of the shot's blocking:

```json
"stills": {"D01_START": {"recipe": "blocking", "shot": "D01", "frame": "0"},
           "OPEN1_END": {"recipe": "blocking", "shot": "OPEN1", "frame": "last"}}
```
`python -m consistency.blockout <film> still <SCENE> <SHOT> [--frame 0|last|N]` shows the base and the report without
building the still. What happens:
1. That frame of the blocking is rendered in grey, with one mask per person (as far as furniture, door frames and
   nearer people leave them visible) and one of everything in front of them.
2. The camera at that frame must stand on a room view whose plate was adopted from the blockout. If it only looks
   elsewhere from the same spot, the plate is turned to match (exact). A camera that has travelled has no plate: use
   the first frame, or add a view at that position, plate, replate and adopt it.
3. Each person is laid onto the plate at the dummy's feet and height: a STANDING person seen from the front or the
   back is pasted from the full-length master of their costume, behind whatever stands in front of them; anyone
   sitting, lying or seen from the side, and anyone without a full-length master, goes on as the grey dummy. A door
   that stands differently from the plate (open in the shot, closed in the plate) goes on in grey too.
4. One edit makes it real: pasted people only get the room's light and a contact shadow, each grey dummy becomes its
   character (full-length master as the reference, look, costume, posture and how they are turned in words), the grey
   door becomes the real door in that state. Nothing else may change.
5. The still's checks include the scale block against the dummies (`layout`, `room`). Faces under about 20 px between
   the eyes, turned away or lying are judged by eye; the still's cast and those flags come from the blocking itself.
The shot then uses that still (and `end_still`) together with its `control` clip: frame 0 of both is the same layout.

Full-length masters: `python -m consistency.bible <film> bodies [CHAR] [--costume day]` makes `body_<costume>.png`
and `body_<costume>_back.png` with cut-outs from each costume's key master. Every costume must say what is worn below
the waist (`"legs"` in bible.json). Without them a person's legs and shoes are invented by the edit, per shot.
Look at every back master on the bible sheet for front details drawn on the back (a button placket or a chest pocket
down the back: 18 Nov 2026, ISHAAN night, NAINA day and night). Redo one alone with
`bodies CHAR --costume X --view back --force` (`bible_bodies(..., view="back", force=True)`): the front master is not
touched. Then accept it (`accept-bodies`) and renew the lock.

A full-length master that fails its face score but is plainly the person (munh, 18 Nov 2026: MAAJI's front body
failed at 0.38 against the bar 0.42, the second scorer gave 0.59; she is recognisably herself) can be accepted by a
person who has looked at it. Every candidate of a build, failed or not, stays in `bible/pending/<CHAR>/` as
`body_<costume>[_back].cand<N>.png` (the front ones with the master face already swapped back on), and the build's
record in `bible/state.json` (`bodies_pending`) keeps each candidate's scores (but not its prompt):

    $PY -m consistency.bible <film> accept-bodies MAAJI --costume saree --pick 1 --by NAME          # --view back for a back one
    # MCP: accept_bodies(film, ["MAAJI"], "saree", pick=1, by="NAME")

The candidate gets the same cut-out an accepted body gets and becomes the master; `state.json` records under
`bodies.<costume>.<view>.picked_by_eye` who picked it, which candidate, its scores and the bar it missed. `--by` is
required. The lock is not touched: renew it (`bible lock --by NAME`) after looking at the sheet. A back view can only
be made once there is a front (`bodies CHAR --costume X --view back`). A film whose cast is generally hard to score
(old faces, strong make-up) may instead lower the bar for itself in bible.json: `"thresholds": {"body_id": 0.38}`.

Dummy postures in a blocking: `standing`, `sitting` (on an edge, shins down), `sitting_up` (legs stretched out, as in
bed), `lying` (on the back at `seat_m`; `facing` is where the top of the head points). `facing` is in the room: 180
looks at the front camera, 0 at the back wall, 90 toward the left wall, 270 toward the right wall; the report's
`toward_deg` says how each person ends up turned to THIS camera (0 facing it, 180 back to it). Check it with `--dry`
on `blockout shot` before rendering: a family walking in from the right wall faces 90, not 180.

## What the first full shoot taught (17 Nov 2026, evening)

- **No edit may touch a pasted person.** The blocking edit re-scaled standing people by 1.4 to 1.7 and once turned
  Naina into a second Kabir. Pasted people are now laid on AFTER the edit (`blockout.lay_people`): the edit sees only
  the room and the grey things (`<name>.edit.png`), the still's final picture is `<name>.base.png` logic applied to
  the edit's result. A still with nothing grey in it needs no edit at all. The people are fitted to the room by plain
  image maths: brightness and colour cast from what surrounds them, a soft shadow at the feet, a soft edge.
  `"paste_only": true` on a still (from the Opus thread) still skips the edit even when something grey is left, and
  the still is then flagged with what is still grey.
- **A person the edit draws gets a clean reference.** The full-length master as a studio picture has a lit floor, and
  the edit painted it into the room as a white disc. The reference is now the cut-out on flat grey
  (`<name>.ref_<CHAR>.png`), and the prompt forbids backdrop, floor and discs of light.
- **Grey things sit in the room's light.** A bright grey mannequin or door in a night plate made the edit light the
  room. The grey overlay is toned to the plate's own level. The door overlay comes from a grey picture WITHOUT people
  (a dummy standing in the doorway used to leak into it).
- **Cut-outs need more than colour.** A grey t-shirt against a grey backdrop and pale trousers against a lit floor
  were cut full of holes. `compose.cutout_full` now takes its matte from a segmentation network when one is already on
  the machine (`~/.u2net/birefnet-general-lite.onnx`, then isnet, then u2net; CPU; nothing is downloaded) and only
  falls back to colour. `python -m consistency.bible <film> recut-bodies` makes the cut-outs of accepted masters
  again from their pictures; then renew the lock and rebuild the stills that pasted them. Always look at a cut-out on
  a plain colour before accepting a body.
- **Night is a grade, not an edit.** Night versions made by editing the day plate came out sunlit, with a window
  painted into a door. A location variant can now be `{"grade": "night"}` (also "dusk", "dim", or the numbers
  themselves): plain image maths in `consistency/grade.py`, so nothing can move. The night preset is measured from
  the hand-graded Flat 1104 plates (0.38 x day ^ 2.13, cold blue cast). `adopt` makes night, dusk and dim versions
  this way (`--edit-variants` for the old behaviour).
- **Every end-pinned take loses its last 9 frames.** A take pinned to an end picture snaps to it over the last latent
  frame (glitch spikes at frames 117 and 119 of 121). The usable part now stops before it for every shot with an
  `end_still`, not only chained ones (`"snap": false` to opt out).
- **Layout control plus an end picture crashed the runner** (17 against 16 latent frames): its second pass did not
  drop the end picture's extra tokens. `patches/ltx-runner-ic-lora-end-image.patch` fixes it in the runner checkout
  (`git apply`); until then such shots must drop either the control or the end picture.

## Size by the whole figure, and no silent skips (18 Nov 2026)

The three checks above all read FACES. In wide and medium shots faces are under the size they can be read at, or
turned away, and each check then skipped quietly: three accepted takes of Flat 1104 carried an empty scale record
while a seven-year-old was drawn 3.3 times the height the layout gave him. Two changes:

**`bodies`**: people measured by their whole figure. A segmentation matte gives the person areas of 11 frames of the
take (the same looks the presence check uses, so they are paid for once). Each area is matched to the dummy it
stands on in the layout's projection, and compared:

| what | against | fails at |
|---|---|---|
| a figure's height (as far as the frame shows it) | the dummy's height at the same frame | median outside x0.8 to x1.2, or two or more looks outside x0.68 to x1.45 |
| two figures, both whole in frame | the ratio of their dummies' heights | outside x0.8 to x1.25 |
| a person-sized figure | nobody in the layout there | on 2 or more looks |
| a person of the layout | no figure there | on a third of the looks |

**A second look for small people.** The matte is a salient-object network: it marks the picture's dominant figure,
not every person. In the round-2 street take (S02, 18 Nov 2026) it gave a 122 px boy beside a walking man 0.00 on the
whole frame (and on the left half alone it marked the car, still not him), and the take failed "nobody stands where the
layout puts ISHAAN". On a crop round where the layout puts him it found him exactly. So on every look, for every person
of the layout no area stands on, the matte runs again on a square crop round the wanted box (3 x its height); what it
finds there that stands on that person is used. The record says who was found only so (`bodies.second_look`: the
looks). A person who really is not there is still reported. Starts made from a blocking or staged get the same (there a
miss was silent: one look is too few to report anyone missing). The head count of the presence check does not: it only
asks for "at most" so many people, and a missed person can never trip it.

Two people who touch are one area; their joint extent is compared instead. A lying person is left out. Someone
sitting with the legs out is measured from the seat up. The same check runs on a start picture made from a blocking
(`"recipe": "blocking"`), which is where a grey dummy drawn up to adult size is caught before any take is spent.
On the real takes: C02R x3.27 and C03R x1.67 fail (their start pictures x3.28 and x3.25), D02R measures x0.99 and
passes (there the boy is the right size and only LOOKS tall: a child 1.7 m from a 28 mm lens against a door 4 m
away; that is staging, move him back or the camera up), the family shots measure x1.00.

**Which layout a take is held to.** With a layout clip (`control`): every look, against the clip's projection. With a
`blocking` but no clip: the blocking's own projection, written on the spot by a dry blockout run; if nothing in the
blocking moves, every look, otherwise only the first frames (the start picture is frame 0 of the blocking; after
that the take is not bound to its timing). Projection files now carry the blocking they were made from
(`blocking_sha`): a take judged against a layout clip made from an OLDER blocking fails with "render the layout
again" instead of being measured against the wrong staging.

**No silent skip.** A shot that has a layout or a blocking is not accepted when no face and no figure could be
measured: "nobody's size could be measured in this take". `"unsized_ok": "why"` on the shot is the written exception.
Every take record's scale block now says `"sized": true | false`.

## 18 Nov 2026: whole people are staged on photo plates now (read docs/STAGE.md)

The route in this file (grey blockout, replate, adopt, pasted cut-outs or grey dummies) gave true sizes and bad
pictures on Flat 1104: rooms like showrooms, people like paper dolls, and every sitting or lying dummy came back wrong.
Stills with whole people are now made with the `stage` recipe on the room's **photo** plate, whose camera is
calibrated from two things of known height (`consistency.calib`). What stays from this file:

- the plan (`bible/plan.json`): heights of the characters, the flat's layout;
- the blockout as a source of **layout clips** for shots where the camera or the people travel;
- every check in `scale.check_take` and `scale.check_still`. A staged still writes the same kind of layout record a
  blockout does, so `bodies` and `layout` read it unchanged. `room` needs a lens and is skipped there.

To take a location back to its photo: `python -m consistency.blockout <film> restore <LOC>` (the repainted pictures
are kept in `blockouts/scaled/unadopted/`), then `calib solve`, then a person renews the locks.

Smaller fixes of the same day: identity is compared as it is printed (0.4496 against a bar of 0.45 passed as "0.45"
and failed as "0.45 < 0.45"); the movement match of a layout that hardly moves is `None`, not a number from flow noise
(a near-static shot scored -0.92).

## 18 Nov 2026: faces are sized by the character's own master, and a turned head is not a small head

The layout check (`scale.against_layout`) failed the staged still A02_MOTHER_SON (living room, daylight) on two bodies
that were right (figures x0.90 and x0.88): "NAINA is x0.78" and "ISHAAN is x1.37 the size the scaled layout gives".
Two causes. The face size the layout record expects (`ipd_px`) came from textbook eye distances (63 mm, 56 mm for a
child); the approved cast is not the textbook: from the full-length masters the eye distance is 0.0406 / 0.0413 of the
body height for NAINA (day / night), 0.0386 / 0.0441 for KABIR and 0.0549 / 0.0555 for ISHAAN, a big-headed boy by
design (0.068 m at 1.22 m). And NAINA's head is turned and lowered, so her eye distance in the picture is foreshortened.

- `Bible.face_ratio(cid, costume)` reads that share from the front full-length master (kept in
  `bible/face_ratios.json` by the masters' sha; outside 0.025 to 0.075 it is not believed). `scale.ipd_for` turns it
  into metres with the plan's height (the textbook value when either is missing). A staged still's layout record and
  the stage's own face filters use it.
- The check measures a face by a size that does not shrink when the head turns (`facefix.face_size`: the eye distance
  or 0.95 x the eye line to the mouth line, the larger). Too big fails as before: a turned head only gets smaller.
  Too small fails only when the looks that face us and are level are too small as well, on at least 3 of them;
  otherwise it is a flag and the figure judges the size. The record says per person how many looks faced us (`facing`).
- A look faces us and is level when |yaw| <= 0.12, roll <= 0.15 (the eye line's drop over the eye distance) and the
  eye line to the mouth line is within 15 percent of the character's own, as the front master has it
  (`Bible.face_shape`: NAINA 1.01 / 1.04, KABIR 1.07 / 1.07, ISHAAN 0.94 / 0.94 eye distances, day / night). A staged
  still's layout record carries it as `mouth_ratio`; a record without it (a blockout's) uses a fixed 0.85 to 1.35.
  A fixed range was tried first and read A02 backwards: the boy, square to the camera with his mouth line 0.82 eye
  distances below his eyes, counted as lowered; the woman, turned and tilted (roll 0.35), counted as facing.
- A02 now: ISHAAN x1.15 facing on 7 of 7 looks, NAINA x0.91 facing on none, no problem. A head 1.5 times too big for
  its master still fails (x1.72); the boy's face made 1.5 times too small (x0.77) fails, because he faces us; the
  woman's made 1.3 times too small (x0.70) is a flag, because she does not.
- Blockout layout records are unchanged: their `ipd_px` still comes from the textbook constants in the Blender
  projection, so on a blockout the face size is not yet the character's own (the turned-head rule applies there too).
- The stage's own "is the face big enough to check" (`chars[...].face`, 20 px between the eyes) uses the character's
  own eye distance too.
