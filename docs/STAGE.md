# Stage: whole people in a real room, at their true size

Read this before putting anyone into a wide or medium shot. It replaces the grey-box route (blockout plate, replate,
pasted cut-outs, grey dummies) as the way stills with whole people are made. The blockout stays for what it is good
at: layout clips for camera moves and a plan of the flat.

## Why (Flat 1104, 17 to 18 Nov 2026)

Three things went wrong at once and the film looked worse than before the scale work:

1. **Rooms repainted from grey boxes look like showrooms.** One frontal camera, bare walls, generic furniture. The
   original photo plates of the same rooms look lived in. The room must stay the photo.
2. **Pasted people look like paper dolls.** A cut-out laid onto a plate has the light of its own master, no weight and
   no shadow.
3. **Drawn people had no ruler.** A grey dummy handed to an edit of the whole frame came back as an adult where a
   child sat, cross-legged on the covers, twice, or not at all, and nothing measured what came back.

The edit model is good at one thing here and bad at another. It draws a person who belongs in the light, sits with
weight and casts a shadow. It has no idea how big that person should be. So the model draws and arithmetic sizes.

## The two numbers that size everything

A photo plate has a camera, and for people standing on its floor only two things about that camera matter: where the
**horizon** is in the picture (`horizon_y`, share of the height from the top) and how high the camera stood
(`cam_height_m`). Then for a floor point at row `y`:

    picture heights per metre at that point = (y - horizon_y) / cam_height_m
    a person h metres tall with feet at y has the top of the head at  y - h * (y - horizon_y) / cam_height_m

Both numbers come from **two things of known height that stand on the floor at different distances** (a bed 0.5 m, a
door 2.1 m, a table 0.75 m, a kitchen counter 0.9 m, a chair seat 0.45 m): for each, the row where it meets the floor
and the row of its top.

    PY=~/jstest/work/local-avatar/.venv/bin/python        # from ultron-engine/src
    $PY -m consistency.calib <film> solve BEDROOM --ref bed:0.5:0.865:0.645 --ref bedside_table:0.55:0.785:0.585
    #                                              what:height_m:floor_y:top_y   (rows as shares of the picture height)
    $PY -m consistency.calib <film> show

It writes `bible/calib.json` and a check sheet `bible/sheets/CALIB_<LOC>.jpg`: the horizon and poles of 1.78, 1.65 and
1.22 m standing all over the floor. **Look at the sheet.** A pole next to a door must end 30 to 45 cm under the door's
top; a pole at the bed must be about three and a half beds high. If the poles look wrong, the references were read
wrong. `fit_cm` is how far the references disagree; over 5 cm, read them again.

One calibration serves every variant of a location (day, night, lamp on): they are the same picture relit.
A plate adopted from the blockout can take its numbers from the blockout camera: `calib <film> from-blockout <LOC>`.

## Going back to the photo plate of a room that was repainted from the blockout

    $PY -m consistency.blockout <film> restore <LOC>      # the originals come back from blockouts/scaled/replaced/

Nothing is deleted (the repainted pictures move to `blockouts/scaled/unadopted/`). Then `calib solve` for the
location, look at the sheet, and a person renews the locks (`bible lock --by NAME`, `sets lock --by NAME`). Stills and
takes that were made on the repainted room are stale.

Flat 1104, read on 18 Nov 2026 from the original plates (rows are shares of the picture height):

| location | horizon_y | cam_height_m | references (what : height m : floor row : top row) | they agree within |
| --- | --- | --- | --- | --- |
| BEDROOM | 0.404 | 1.05 | bed 0.5 : 0.865 : 0.645, bedside table 0.55 : 0.785 : 0.585 | 0 cm (two references) |
| HALLWAY | 0.515 | 1.14 | far door leaf 2.05 : 0.79 : 0.295, horizon from the corridor's own edges (0.514 and 0.519 by hand, 0.518 by `calib horizon`) | door handles come out 0.95 to 1.04 m |
| LIVING | 0.503 | 1.02 | right switch 1.3 : 0.951 : 0.37, balcony railing 1.05 : 0.70 : 0.497, left switch 1.3 : 0.89 : 0.405, glass door 2.25 : 0.745 : 0.205 | 3 cm |
| KIDROOM | 0.580 | 0.75 | window sill 0.9 : 0.775 : 0.545, bedside stool 0.53 : 0.795 : 0.645, wardrobe handle 1.05 : 0.86 : 0.465, wall switch 1.3 : 0.93 : 0.33 | 1.5 cm |

The two door views (BEDROOM_DOOR, KIDROOM_DOOR) have one sure reference each (the door, 2.1 m) and no second one at
another depth: calibrate them with the door and `--horizon` read from the sheet, and treat people near the camera
there with more caution (a wrong horizon costs up to 10 percent close to the camera, nothing at the door).

## A staged still

    "stills": {
     "BED_NIGHT": {"recipe": "stage", "plate": "loc:BEDROOM/night_lamp",
       "light": "late night: warm light from the bedside lamp on the right, cool dim light from the window on the left",
       "people": [
        {"char": "NAINA", "at": [0.50, 0.905], "posture": "sitting", "on": "the foot end of the bed", "seat_m": 0.5,
         "facing": "camera", "doing": "her hands rest on her knees, she looks down"},
        {"char": "KABIR", "at": [0.17, 0.86], "posture": "standing", "facing": "right"},
        {"char": "ISHAAN", "at": [0.875, 0.80], "posture": "standing", "facing": "camera", "holds": "DOLL"}]}}

- `at` is where the **feet touch the floor** in the picture (x, y as shares of width and height). It may be over 1 for
  someone whose feet are below the frame.
- `sitting_up` (in bed, under covers): `at` is the floor point under the hips and `seat_m` the height of the bed. Only
  the upper body is drawn, from the waist up, in a cut that shows the headboard behind it; the covers hide the rest.
  Measured by how high the head is above the seat. (Asked for the whole figure with the legs stretched out, the edit
  drew a new bed and sat the person cross-legged on top of the covers.)
- `lying` (in bed, under covers): `at` is the floor point under the **head**, `seat_m` the height of the bed. What is
  drawn is the head on its pillow and the tops of the shoulders, nothing more. Asked for a whole woman lying in the
  bed, the edit drew her on top of the covers, across the pillows, twice, and as large as the bed (three tests). A
  head on a pillow it draws as asked, and under a blanket no more of a person shows anyway. Measured by the **face**,
  the one thing of known size: a face turned away or covered cannot be measured, the person is then taken as drawn and
  the still says so in its flags. Say in `doing` what shows, in plain words: asleep or awake, eyes open or closed,
  which way the face is turned. A try with two faces in it is thrown away.
- `facing`: `camera`, `left`, `right`, `profile_left`, `profile_right`, `away`, `away_left`, `away_right`.
- `holds`: a prop of the bible, with `"size_m"` on the prop in bible.json (its longest side). The prop's own master
  picture is cut out and laid on the person at that size, in front of the chest (`"holds_at": "chest"`, the default)
  or hanging from a hand (`"left"` / `"right"`, the side of the picture). Then one small edit of that picture alone
  draws the hands round it. Why this way: described in words, a 35 cm doll came out 60 cm three times; with its master
  as a second picture or its description in the prompt, the doll's plaits grew on the boy. The step checks that the
  prop is still as it was laid on and that the person's size did not change.
- `frame`: `[x0, y0, x1, y1]` (shares of the plate): a closer framing from the same camera position. That part of the
  plate becomes the picture and the calibration is carried over; `at` then means the closer picture. Not below 0.45
  of the plate's width (the room goes soft). A close-up of one face is the `compose` recipe.
- `doing` describes this one person only. Never name anyone else in it: "he looks at his mother" made the edit draw a
  mother behind the boy (the two-people check threw every try away). Say where they look: "looking toward the left".
- `covered`: for someone in bed, what the covers do ("the grey blanket is pulled up to her chin"). It is its own small
  edit after the person is accepted: asked for in the same edit that draws the person, the covers are ignored.
- `exposure`: 0.7 makes the figure darker by hand. Without it a figure more than three times as bright as the
  brightest tenth of its surroundings is brought down to that (a boy in pale pyjamas glowed in a moonlit room).
- `costume` is taken from the scene's cast. The reference for who they are is the full-length master
  (`bible bodies`), the back one for `away`.

Preview before spending an edit, then build:

    $PY -m consistency.stage <film> <SCENE> <STILL> --dry      # only the guide picture: a box per person where the camera puts them
    $PY -m consistency.stills <film> <SCENE> <STILL> --force

## What happens for each person (far ones first)

1. The plate is cut to a square around the person's target box, so the figure should fill it.
2. One edit draws the person into that cut, with the full-length master as the second picture.
3. **The figure is measured** (segmentation matte; the before/after difference only says which matte area is new) and
   compared with the size the calibration demands where its feet actually are. Inside 0.92 to 1.09 it is accepted.
   Otherwise the cut is made larger or smaller by exactly the error and the person is drawn again (up to 4 tries; the
   best outside 0.86 to 1.16 fails the still).
4. The prop, if any, in its own edit; the figure is measured again.
5. The master face is swapped on, in the cut, where the face is large. Identity is measured there too
   (`people[].identity` in the still's record), which is the only place a face in a wide shot can be measured at all.
6. The cut's exposure and white balance are brought back to the plate's (the model always shifts them).
7. Only the figure is laid onto the untouched plate, plus the darkening around it that the edit drew: the shadow.

The still gets a layout record `stills/<NAME>.scale.json` in the same form as a blockout's projection file, so every
size check that exists reads it: `scale.bodies` on the still, and on every take that starts from it.

## Dressing a room, lighting it

The plate is a photo and stays one, but it need not stay bare. A location variant in bible.json that is an edit of
the master with the camera kept ("Keep the exact same room and the exact same camera. Add a framed family photograph
on the wall above the bed, a steel cupboard in the corner, a small brass lamp on the table, switched on.") gives a
lived-in room, and **the calibration still holds**, because the camera did not move. A person approves the dressed
plate like any other, the lock is renewed, and people are staged on `loc:<LOC>/<that variant>`. Name what a real home
of that family has; do not ask for "more details".

## Shots on a staged still

A shot whose `still` is a staged still needs no `blocking`. The people of the still are its layout:

- by default they are taken to stay where they are (`"staging": "held"`): the figure check runs on the whole take;
- `"staging": "moves"` on the shot when people walk: the check then holds for the first frames only.

### The take is held on its still (`consistency.hold`)

The video model was told the camera is locked and pushed in 6 percent in five seconds anyway, and as the picture
crept it re-imagined its edges: a framed picture grew on a wall, a glass appeared on the floor. Sizes stayed right;
the room did not stay the room. So a take on a staged still with held people is held before it is judged:

1. every frame is matched to the start still (background features; people drop out as outliers) and warped back, so
   the camera stands still; the thin border this uncovers is filled from the still;
2. away from the people, wherever a frame clearly differs from the still, the still's pixels are used. People and the
   strip round them where their shadows fall are never touched (what is brighter than the still there is put back, a
   shadow is darker and stays). What is put back comes and goes over a few frames, so nothing blinks.

Where the take agrees with the still its own pixels stay: it still looks like video. The raw render is kept as
`clips/_raw/<take>.unheld.mp4`, the record gets `hold` (how far the camera had gone, how much was put back) and
`camera` (where the camera is after: it must be within 3 percent in size and 2 percent of the width of the still, or
the take fails). A take that needs more than 16 percent of its room put back has wandered too far and fails.
`"camera": "free"` on the shot switches all of this off (a push-in you asked for).

## What fails, and what to do

| the record says | do this |
| --- | --- |
| `X could not be drawn at the right size in 4 tries` | move `at` so the whole figure fits the frame, or name what they stand next to in `doing` |
| `X was not drawn by the edit` | the spot is hidden behind furniture in the plate: move `at` forward |
| `the edit drew two people where one was asked for` (in the log, every try) | simplify `doing`; for someone in bed say which pillow and "only her head shows" |
| `the doll could not be put in his hands` | drop `holds` and say it in `doing`, or stage the person nearer the camera |
| `X: identity 0.4 < 0.58 ... in the staged crop` | the face is turned too far for a swap: use `facing: left/right`, not `profile`, when the face must hold |
| `the plate ... is not calibrated` | `calib solve` for that location, look at the sheet |

## What it cannot do

- A person whose feet are hidden by furniture is measured by the top of the head against the frame, which is weaker.
- Two people who overlap in the picture are drawn one after the other; the nearer one is drawn second and may cover
  the first. Hugging or carrying needs one person staged and the other described in `doing`.
- The camera of a staged still does not move. A push-in is a crop and is fine; a camera that travels needs a layout
  clip from the blockout.
- A plate whose camera looks steeply down or up breaks the two-number model. Keep the horizon inside the picture.
