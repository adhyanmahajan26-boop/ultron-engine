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
another depth worth trusting. Read: BEDROOM_DOOR 0.455 / 1.05 m (door 2.1 : 0.795 : 0.115, horizon from the room's
own camera height), KIDROOM_DOOR 0.547 / 0.92 m (door 2.1 : 0.905 : 0.085, wardrobe handle 1.0 : 0.955 : 0.51). Treat
people near the camera there with more caution: a wrong horizon costs up to 10 percent close to the camera and nothing
at the door. All six are in `videos/flat-1104/_proof/stage/calib.json` with their sheets.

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
- `posture`: `standing`, `sitting` (on an edge, feet on the floor; give `seat_m`, the height of the seat),
  `sitting_floor`, `kneeling`, and for any place `walking`, `running`, `crouching`, `leaning` (see "Places that are
  not rooms"). All of them touch the floor, which is what the calibration measures from (or a level above it:
  `level_m`). Someone IN bed is not staged: see "People in bed" below. Any other pose, and every animal: `free`
  (see "Free poses, animals, people with no readable face").
- `facing`: `camera`, `left`, `right`, `profile_left`, `profile_right`, `away`, `away_left`, `away_right`.
- `holds`: a prop of the bible, with `"size_m"` on the prop in bible.json (its longest side). The prop's own master
  picture is cut out and laid on the person at that size, in front of the chest (`"holds_at": "chest"`, the default)
  or hanging from a hand (`"left"` / `"right"`, the side of the picture). Then one small edit of that picture alone
  draws the hands round it. Why this way: described in words, a 35 cm doll came out 60 cm three times; with its master
  as a second picture or its description in the prompt, the doll's plaits grew on the boy. The step checks that the
  prop is still as it was laid on and that the person's size did not change.
- `frame`: `[x0, y0, x1, y1]` (shares of the plate): a closer framing from the same camera position. That part of the
  plate becomes the picture and the calibration is carried over; `at` then means the closer picture. Not below 0.45
  of the plate's width (the room goes soft). A close-up of one face is the `compose` recipe. People are staged on
  the whole plate, enlarged so that the frame comes out at the film size, and the frame is cut out afterwards. So
  someone whose feet are below the frame but inside the plate is measured in full, like anyone else.
- `doing` describes this one person only. Never name anyone else in it: "he looks at his mother" made the edit draw a
  mother behind the boy (the two-people check threw every try away). Say where they look: "looking toward the left".
- `exposure`: 0.7 makes the figure darker by hand; it overrides both brightness rules (see step 8 below).
- `costume` is taken from the scene's cast. The reference for who they are is the full-length master
  (`bible bodies`), the back one for `away`. A back master with the front of the garment drawn on it (buttons down the
  back) carries that into every still: redo it alone with `bodies CHAR --costume X --view back --force`, accept, renew the lock.

Preview before spending an edit, then build:

    $PY -m consistency.stage <film> <SCENE> <STILL> --dry      # only the guide picture: a box per person where the camera puts them
    $PY -m consistency.stills <film> <SCENE> <STILL> --force

## Places that are not rooms (street, courtyard, forest path, shop, office, a seat in a car)

The arithmetic was never about rooms: a ground plane and a camera height. Only the words assumed a home ("sits on
the edge of the bed, feet on the floor", "Keep ... the room, the furniture"). Since 18 Nov 2026 the words come from
the place. A still that uses none of what follows gets exactly the prompt and the numbers it got before: the picture
model is deterministic per prompt, so one changed character would redraw a finished film.

**Words.** A location in bible.json may say what people stand on there and what the place is; a still may override
either with its own `"ground"` / `"place"`:

    "locations": {"STREET": {"desc": "...", "seed": "refs/STREET.png", "ground": "pavement", "place": "street"}}

- `ground` (default `floor`): "sits on the pavement", "kneels on the grass, upright", "feet on the sand". A leading
  "the " is dropped ("the wooden deck" gives "on the wooden deck").
- `place` (default `room`): the prompt keeps "the street and everything in it, the light" instead of "the room, the
  furniture, the light", and a still without `light` says "The light of the street falls on her".
- `on`: in a room a sitter without `on` still sits on "the edge of the bed". Anywhere else a sitter without `on` is
  refused, with what to write (`"on": "the bench"`). A leaner always needs `on`.

**Postures for any place.** Heights are estimates from body proportions (18 Nov 2026), to be checked on real stills:

| posture | words | top of the head | eye height (layout record) | width of the target box |
| --- | --- | --- | --- | --- |
| `walking` | walks, in mid-stride | 0.97 h | 0.906 h | 0.55 of its height |
| `running` | runs, in full stride | 0.93 h | 0.866 h | 0.80 |
| `crouching` | crouches low, knees deeply bent, feet on the {ground} | 0.60 h | 0.536 h | 0.80 |
| `leaning` | stands leaning against {on} (`on` is required) | 0.97 h | 0.906 h | 0.50 |
| `sitting` with `"feet": "off"` | sits on {on} (no feet phrase) | seat + 0.52 h, as sitting | seat + 0.456 h | as sitting |

Eye heights in the layout record follow one rule for every posture: level + the posture's base raise + the top of
its head - 0.064 h (standing 0.936 h, sitting seat + 0.456 h, kneeling 0.676 h, sitting on the floor 0.486 h; before
18 Nov 2026 kneeling and sitting on the floor were given the eye height of sitting on a 0.45 m seat).

`"feet": "off"` is for a seat the feet do not reach the ground from: a high wall, a bicycle, a car seat, a swing. It
is accepted only with `sitting`. Then `at` is **the point on the ground straight below the seat**, not the feet (they
hang anywhere, or are hidden in a car). The target box and the cut reach down to that ground point, so the thing sat on
is in the cut for the edit to seat the person on; the prompt asks only for the head just under the top edge; the size
is read from the head alone, its height above that ground point against the calibration's (a figure drawn exactly
right reads 1.000 on a bicycle saddle, a scooter, a 1.0 or 1.2 m wall and a car seat; one drawn 10 percent too small
reads 0.90); the contact shadow is kept from the ground up to just above the seat. The layout record's `feet_y` is
the lowest row of the drawn figure (that is what the figure checks compare with) and `ground_y` the ground point. One
thing the head cannot tell apart: a body drawn 10 percent too small but sitting on the right seat raises the head only
a little less, and reads 0.94 to 0.96 (the seat's part of the height is right), so it is accepted. The "two people"
width check (a standing figure wider than two thirds of its height
is thrown away) stays for `standing` only: a runner or someone crouching is that wide.

**Levels.** `"level_m"` on a person: their feet (or the base of their seat) are that many metres ABOVE the calibrated
ground: a step, a kerb, a low stage, a rock (negative: below it, a sunken path). `at` stays what you see: where the
feet are in the picture. The ground row straight below them follows from the calibration
(`ground_row = (feet_row - L * horizon_y / cam_height_m) / (1 - L / cam_height_m)`), and the person is sized there.

Worked example, horizon 0.50, camera 1.50 m: a 1.70 m man stands on a 0.5 m step whose foot meets the ground at row
0.90. The top of the step is at 0.90 - 0.5 x (0.90 - 0.50) / 1.50 = 0.767, so

    {"char": "KABIR", "at": [0.5, 0.767], "posture": "standing", "level_m": 0.5}

puts his feet at 0.767 and his head at 0.313: 0.453 of the picture height tall, exactly as tall as the same man
standing on the ground at 0.90 (both are at the same distance). Without `level_m`, `at` 0.767 would be read as ground
farther away and he would be drawn a third smaller (0.30 of the height). The layout record keeps `feet_y` at the
feet's own row and gives `eye_m` with the level in it (2.09 m here).

Refused: a level within 15 percent of the camera height (`|1 - level_m / cam_height_m| < 0.15`, 1.28 to 1.72 m
for a 1.5 m camera): feet at the camera's own height lie on the horizon at every distance, so their row says nothing
about size. A level above the camera works (someone on a roof seen from the street: the feet are above the horizon).

**Slopes are not modelled.** The ground is one plane. On a hill, calibrate on the level ground near the camera and
give each person a `level_m` (how far their feet are above or below that plane where they stand).

**Calibrating outdoors.** The same `calib solve`:

    $PY -m consistency.calib <film> solve STREET --ref door:2.05:0.80:0.39 --ref car_roof:1.45:0.70:0.507
    $PY -m consistency.calib <film> solve BEACH --ref adult:1.70:0.86:0.456 --horizon 0.48

- Two references at **different depths** (different floor rows) give both the horizon and the camera height. Two at
  the same depth give nothing (their equations are the same line): references whose floor rows all lie within 0.03 of
  each other are refused unless `--horizon` is given. Two references always fit exactly (`fit_cm` 0); a
  third is what tells you whether they were read right.
- With one reference, give the horizon by hand: the sea line, or the row where parallel lines on the ground meet
  (kerb edges, road markings, rails, the base of a long wall). `calib <film> horizon <LOC>` reads it from the picture
  where there are enough such edges. A horizon read 0.02 off with a reference at row 0.80 moves the camera height
  by about 7 percent.
- The camera height must come out between 0.3 and 3.5 m (`calib.solve` refuses outside that): a shot from a balcony
  or a drone is beyond this model.

Usual heights to use as references (metres, from the ground to the top):

| thing | m | thing | m |
| --- | --- | --- | --- |
| door (top of the opening) | 2.05 | bench or chair seat | 0.45 |
| car roof: hatchback | 1.50 | table | 0.75 |
| car roof: sedan | 1.45 | shop counter | 1.05 |
| car roof: SUV | 1.70 | bicycle saddle | 1.00 |
| auto-rickshaw roof | 1.70 | motorbike seat | 0.80 |
| kerb | 0.15 | one storey, floor to floor | 3.0 |
| an adult already standing in the plate | 1.65 to 1.75 | | |

## Free poses, animals, people with no readable face (18 Nov 2026)

    {"char": "DOG", "at": [0.58, 0.86], "posture": "free", "pose": "stands on all four legs", "tall_m": 0.75, "wide_m": 1.0, "facing": "profile_left"}
    {"char": "KABIR", "at": [0.55, 0.9], "posture": "free", "pose": "crawls on hands and knees", "tall_m": 0.5, "wide_m": 1.2, "facing": "left"}

- `"posture": "free"` is for any pose the list does not have, for animals and for people. `"pose"` says it in words
  and goes into the prompt as it is: "{He} {pose}, {facing}." `"tall_m"` is the height in metres from the ground to
  the top of the head (or the highest point) in that pose: the top of the target is `tall_m` above `at`. A medium dog
  standing is about 0.75 there (its back about 0.5; round 3: 0.6 made a small dog). The `--dry` guide labels a free
  figure with its `tall_m`. The size is fitted by arithmetic
  as for the ground postures (scale 0.25 to 1.35 about the feet); nothing posture-specific is checked (no standing
  width check, no seat). Missing `pose` or `tall_m` is refused with what to write. `"wide_m"` (optional) is how far
  the figure reaches across the picture in metres (a dog side-on 0.9, a crawling man 1.2): the target box takes its
  width from it (without it, half of `tall_m`), the cut is made to hold both the height and that width, and the size
  is still read by height. Give it for anything long: without it a dog side-on gets a cut sized by its height and may
  be drawn small and corrected in a second try.
- An animal (`"kind": "animal"` in bible.json, `docs/CONSISTENCY.md`) may only be `free`; any other posture is refused
  with an example. Facing `left`, `right`, `profile_left` or `profile_right` it is drawn from its side master (which
  faces the left of the picture); facing to the right that master is mirrored left to right (`cv2.flip` about the
  vertical axis, written to the still's work folder, the record says `"ref_mirrored": true`), and the prompt says the
  direction in words anyway. `camera` uses the front master, `away` the back. When the master a view wants does not
  exist, the nearest one is used AND said: the person's record has `"ref_fallback"` and the still the flag
  "<CHAR>: no side master, the front master was used" (round 3: a profile dog was drawn from the front silently). Its prompt says "{It} looks exactly as
  in the second picture." where a person's says "wears exactly the clothes of the second picture", and "falls on it"
  for the light. An animal cannot `hold` a prop (that step draws hands round it): refused.
- Someone whose face cannot be read in the costume worn (an animal, `"face": false` on the character or the costume):
  drawn, measured, fitted, toned and clothes-checked like anyone; no face lock, no identity score, no "two people"
  rejection on their account; the record says `"face": "no readable face in this costume: not locked, not scored"`,
  the still's cast says `{"face": false, "why": "no face"}`, and the still is flagged
  "<CHAR>: no readable face in this costume: who it is, is checked by eye".
- A PERSON whose face is hidden (`docs/CONSISTENCY.md`): the bible's `"hidden"` words come right after the facing in
  the prompt, and a face the face network finds on the drawn figure (detection 0.6, at least 12 px in the cut) throws
  the try away, "her face is showing: it is hidden in this costume"; the next cut is a little smaller, as after any
  rejected try. The finished still fails with the same words when a face is found on her figure. Without `"hidden"`
  the still is refused before anything is drawn.
- What the checks then do and do not say: the size of the figure against the still's layout record is checked
  (`scale.bodies`); identity, the face size and the same face twice are not, and each says so in a flag. A `"turn"`
  shot naming them is refused. Look at every such still and take for who it is.

## What happens for each person (far ones first)

1. The plate is cut to a square around the person's target box, so the figure should fill it.
2. One edit draws the person into that cut, with the full-length master as the second picture.
3. **The try is thrown away** when the edit painted a new room instead of adding to this one (the light-and-dark
   pattern away from the figure no longer matches the cut: kept rooms measure 0.57 to 0.87, a new room 0.04, the bar
   is 0.35), when there are two faces in the new figure, or when a standing figure is wider than two thirds of its
   height (two people from behind).
4. **The clothes are checked** when the still has more than one person (18 Nov 2026). FOREST_TWO's boy, drawn second,
   wore the woman's mustard kurta and white leggings (already in the cut) on two of three tries, and that still
   passed. A colour signature (`continuity`'s histogram, the one `costume_dist` uses) of the torso band (0.22 to 0.50
   of the figure's height from the top) and the legs band (0.55 to 0.92) of the figure's own mask (no face needed: back
   views work) is compared with the same bands of the full-length master cut-out (`body_<costume>[_back].rgba.png`)
   of this person and of every other person in the still. **A figure nearer to someone else's master than to its own
   is in the wrong clothes and the try is thrown away**; no number to tune. The two bands' distances are averaged.
   Measured on every saved try of Flat 1104 and the lab (43 figures, 42 with a master): every correct figure is
   nearer its own (own 0.13 to 0.84, nearest other 0.61 to 0.97; the thinnest margin is a night back view, B02 0.84
   against 0.90), and FOREST ISHAAN's two copied tries are nearer NAINA's (0.59 and 0.44 against 0.85 and 0.81 to his
   own). What it does not catch: half a costume copied. The rebuilt FOREST_TWO (18 Nov 2026) drew the boy in his own
   striped T-shirt but in mustard shorts, NAINA's colour, where his are navy: own 0.55, NAINA 0.81 (torso 0.40 / 0.87,
   legs 0.69 / 0.66). Judging each band alone would catch it but would also reject the boy's own navy shorts next to
   KABIR's dark trousers from behind (legs 0.40 to 0.54 own against 0.40 to 0.47 KABIR, A03 / A04). Look at the legs.
   A person without a full-length master (munh MAAJI) is not checked, and the record says so (`clothes_check`).
   **People after the first are drawn alone** (18 Nov 2026), because the check cannot catch half a costume: each
   later person is drawn into the cut of the room with NOBODY in it, and the prompt does not ask to keep "the people
   already there". The figure is laid in as always; people are drawn far ones first, so a nearer person covers a
   farther one. Only when a person's target box overlaps the target box of someone already drawn by more than 15
   percent of its own area are the people already drawn shown, as before (two people that close must not be drawn
   through one another); then the clothes check guards, and a try in someone else's clothes switches the rest of
   that person's tries to alone. The first person of a still is drawn exactly as before. Today's stills: A01 NAINA
   alone (0 percent), ISHAAN with the others (KABIR 24, NAINA 20); A02 ISHAAN with NAINA (20); STREET KABIR, FOREST
   ISHAAN, CAFE NAINA alone (0); KITCHEN MEERA alone (MAAJI 8).
5. **The figure is measured** (segmentation matte; the before/after difference only says which matte area is new) and
   compared with the size the calibration demands where its feet actually are, and **where its feet are** against
   `at`: e = (drawn lowest row - target bottom) / target height. The good figures of Flat 1104 lie at +0.03 to +0.14
   (toes and shoes reach below the contact point), the lab's at -0.03 to +0.16. Allowed: -0.10 to +0.20.
   - Size inside 0.92 to 1.09 and e inside the band: accepted, exactly as before (to the byte).
   - Otherwise, for people who touch the ground (`standing`, `walking`, `running`, `leaning`, `crouching`, `kneeling`,
     `sitting_floor`), **the figure is fitted instead of drawn again**: one scale about its feet and one shift, applied
     together to the figure, its edge, its mask and its shadow. Feet inside the band stay where they were drawn and
     only the scale is solved (size, read the usual way, 1.00). Feet outside it: the lowest row goes to target
     bottom + 0.06 x target height, the middle of its lowest rows to `at`'s x (only when it was more than half the
     target's width off), and then the scale. Moving in-band feet to + 0.06 raised the size wanted: beside the kids'
     room's 0.75 m camera a figure reading 0.914 at e 0.00 needed x1.21 and could not be fitted. Allowed: scale 0.25
     (0.40 until 18 Nov 2026: a figure drawn four times too large and scaled down is still sharp) to 1.35, as long as the figure ends up no larger than the edit drew it (scale x cut size in the plate / edit
     picture size <= 1; where that would hold only below 1.12, 1.12 as before), the fitted figure inside its cut, feet
     moved at most 0.75 x target height or half the cut's side, whichever is more (a 148 px figure drawn in a 495 px
     cut may land 95 px below its mark at the plate's bottom edge and some way off centre). The edit draws at 1024 px and a cut is 220 to 500 plate px, so enlarging in
     the cut still shrinks the drawing: the boy beside adults came back small every time (A01 0.82 / 0.79, B02 0.83 /
     0.86, A04 0.91) and each such try cost another edit. Measured on the saved records (18 Nov 2026): A01 ISHAAN
     tries 0 and 1 x1.22 / x1.27 (product 0.38 / 0.48), B02 tries 0 and 1 x1.21 / x1.17 (0.41 / 0.48), B04 try 1 x1.15
     (0.93), A04 try 0 x1.09 (0.74) are now fitted; FOREST ISHAAN at x0.73 needs x1.37 and is not. The fit is one
     resampling from the edit's picture to the plate, laid at a whole pixel. Outside that the try fails and the next cut is
     corrected by the size error as before (up to 4 tries; the best outside 0.86 to 1.16 fails the still; a figure
     outside the band is never kept as "the best").
   - **Everyone who sits on something** (`sitting`, feet on the floor or `"feet": "off"`; 18 Nov 2026) is sized by the
     HEAD over the floor point: `at` is the floor point under the front of the seat, the top is `seat_m` + 0.52 h above
     it, and the drawn lowest row plays no part (in CAFE_TWO the table hid NAINA's legs, her figure ended at the
     tabletop, and a good drawing read x4.77 and "feet 230 px above" on all four tries). Accepted from 0.88 to 1.12
     (seat heights are estimates and people slouch: FOREST_SIT's NAINA on the bench read 0.90 and 0.905, good, and was
     drawn twice more); never fitted. The place check is across only: the figure's centre within 0.6 x the target's
     width of `at`, else "not seated where "at" says (N px to the left/right)". A sitter's cut always holds the whole
     target box and the floor point, whatever a size correction says (CAFE_TWO tries 1 and 3 had their bottom edge
     60 px above `at` and could never pass). The layout record keeps the floor point as `ground_y` and the drawn extent
     as `feet_y`, as for `"feet": "off"`. A sitter cut in two by a tabletop is one figure: the edit drew CAFE_TWO's
     NAINA whole, but the matte split her into torso and lap-and-legs and only the torso was laid (floating behind the
     table over an empty chair). Every new part below the first that overlaps her target is laid with it, and the
     still's `bodies` check takes the extent of a sitter's parts (a part covering 30 percent of the wanted width counts).
   - People the plate's own bottom edge cuts: as before (their lowest row says nothing).
   - The edit is deterministic: a cut already sent is never sent again (it would come back the same picture), nor one
     within 4 px of it on every edge (FOREST_SIT: two cuts 2 px apart, both paid for). Four tries of the same clamped
     cut used to return four identical figures (STREET_TWO first run, FOREST NAINA).
   - **After "the edit painted a new place"** the next cut is larger: its side x1.5 about the target, clamped to the
     plate, but never so large that the fit would have to shrink the figure below 0.28 (side at most target height /
     (0.86 x 0.28); 0.45 until the fit's lower limit went from 0.40 to 0.25); the figure is then fitted down to its mark. A cut that cannot grow ends the tries. A small figure on
     bare ground has nothing to hold on to: FOREST_SIT's crouching boy (148 px) was repainted in four cuts of 220 to
     378 px; FOREST_SIT_B's (229 px) was kept only in a 584 px cut (room kept 0.83) and fitted x0.77. With this rule
     their cuts go 220 -> 330 -> 495 -> 615 and 266 -> 399 -> 599 -> 898 (18 Nov 2026: with the 0.45 guard the boy
     stopped at 383 px while the room kept rose with the cut, 0.06, 0.19, 0.33).
   **Far, small figures can now be staged.** The smallest cut is still 220 px of a 1024-wide plate (smaller ones are
   repainted), so a person under about 190 px tall comes back too large for that cut, and too low. That is now fitted:
   STREET_LAB ISHAAN at [0.40, 0.70], 123 px tall, came back x1.18 with his feet +0.27 low and was fitted at x0.73;
   FOREST NAINA (115 px) at x0.74. The limit is the fit's 0.25: the edit draws a figure about 0.8 of the 220 px cut, so
   figures down to about 45 px tall (a thirteenth of the picture height) can be staged. Their faces are too small to
   measure; look at them.
6. The prop, if any: laid on at its size, then (at the chest) one small edit for the hands; the figure is measured
   again.
7. The master face is swapped on, in the cut, where the face is large, with no detail carried over from the drawn
   face (that brought the drawn face back: 0.68 without, 0.40 with). Identity is measured there too
   (`people[].identity` in the still's record), which is the only place a face in a wide shot can be measured at all.
   On a face turned to us, under 0.50 fails the still and under 0.58 is flagged.
   Which swap (18 Nov 2026): every candidate is tried on the cut and the one the independent scorer (glintr100) rates
   highest is kept: hyperswap from the gallery mean (the old swap, which keeps a tie), hyperswap from the front master
   view, and, only when the face is under 110 px wide in the finished still, inswapper from both. inswapper is a
   128 px model and soft on a large face, hence the limit. No one recipe wins: on V1_ARRIVAL A02 the child ISHAAN (99
   px in the cut) read 0.45 / 0.54 (gallery / glintr100) with hyperswap from the mean, which fails, 0.73 / 0.72 from
   his front view and 0.87 / 0.84 with inswapper; NAINA (91 px) 0.70 / 0.69, 0.67 / 0.65, 0.77 / 0.80; KABIR (A01, 84
   px) 0.80 / 0.81, 0.78 / 0.79, 0.86 / 0.88. The still's record keeps what was tried and kept as `people[].face_lock`.
   An inswapper face is sharpened and its colour moved most of the way to the drawn face's; a face over 110 px that
   no hyperswap candidate holds at 0.50 is tried with inswapper as well (identity first; see FINISH.md).
8. The cut's exposure and white balance are brought back to the plate's (the model always shifts them), and a figure
   far brighter than its surroundings is brought down. The slow brightness correction is read from the room round the
   figure and carried smoothly into it; it used to switch to "no correction" where no room was within reach, which put
   a pale patch with a hard edge in the middle of large figures (an oval on NAINA's kurta in V2_NIGHT1 B03_DOORWAY).
   **Dark places** (18 Nov 2026): people glowed. Median brightness of the figure against the plate round it: daylight
   figures 0.16 to 0.79 of the ring's 75th percentile; FOREST NAINA 3.1, KITCHEN MAAJI 6.9, Flat 1104 night B02 4.1.
   The old cap (3 x the 90th percentile of the whole cut + 12) is far too loose where a window or the sky is bright.
   The new cap: 1.8 x the mean of the 50th and 75th percentile of the PLATE (nobody in it) in a ring 0.6 figure-heights
   wide round the figure (other people grown by 20 px and pixels over 235 left out; for a closer `frame` only what the
   frame shows), + 12. The figure gets min(1, cap / its median), and never more than the old rule gives. `exposure` on
   the person overrides both. The record keeps both rules' values (`exposure_rules`). The figure's colours are never
   moved toward the plate's: an ambient tint was tried on 18 Nov 2026 and dropped (B04_TURN, B02_WINDOW: a dark
   room's ring is neutral and the boy's blue pyjamas went grey-green; weighted toward the bright pixels they went
   teal). A costume's colour must not depend on the plate.
9. Only the figure is laid onto the untouched plate, plus the darkening around it that the edit drew: the shadow. It is
   read from the room's pixels only, never from the figure's own: blurred over both, dark hair against a pale wall
   drew a dark glow round the silhouette (A02_MOTHER_SON, 18 Nov 2026). It is read before the figure is made darker
   (step 8): read after, the darkening of the whole cut counted as shadow round the feet.
   The shadow is kept only where the person touches the room: in full up to 0.25 m above the feet (or above the seat
   of someone sitting), fading out by 0.60 m, measured in metres through the calibration. Higher up the plate stays as
   photographed: there the map only kept what the edit repainted beside the person (a white line along KABIR's sleeve
   and greyer glass beside him in A01_FAMILY; with no map the edge was clean). `"shadow"` on a person: `true` (the
   default, this contact shadow), `false` (none), `"all"` (the drawn darkening at every height, for someone against a
   wall under a hard light).
   **A minimum contact shadow** (18 Nov 2026): figures the edit drew no shadow under read as stickers (STREET_TWO,
   STREET_WALK, A01_FAMILY, FOREST_SIT_B). After the person's own shadow, the darkening of the plate is measured in an
   ellipse under the feet (centre: the middle of the figure's lowest 6 percent of rows, 1 percent of its height above
   its lowest row; half-width 0.62 x the width of those rows, at least 8 px; half-height 3 percent of its height, at
   least 3 px). Under 12 percent on average, a soft ellipse of that shape (Gaussian edge, sigma 1.8 percent of the
   height, at least 2 px) darkens the PLATE by up to 22 percent at its centre: never the figure, never another person.
   Not for feet outside the picture, `"feet": "off"` or `"shadow": false`; a sitter whose legs are hidden gets it at
   the floor point `at`. The record says `contact_shadow`: `{"added", "was"}`. Of Flat 1104's eight stills, read from
   the finished stills: A01 KABIR (own darkening 0.07), NAINA (0.06), ISHAAN (0.06), A03 ISHAAN (0.05), B01 NAINA
   (0.03) and B02 ISHAAN (0.09) gain one; A02, A04, B03, B04 have the feet below the frame.

**What is recorded** (`stills/_work/<NAME>/stage.json`, and the `stage` block of the still's record), per person and
per try: the full prompt sent, the cut (`crop`), whether the person was drawn `alone`, `room_kept`, the clothes
distances to every master compared (`clothes`), `size_x`, the feet offset `e`, the `fit` tried
(`scale`, `shift_px`, `ratio_before`, `e_before`, `ratio_after`) and `why` the try was thrown away, fitted or accepted
(`not_sent` for a cut already tried). Per person: `used_try`, `room_kept` of that try, `fit` when it was fitted,
`exposure` (applied), `exposure_rules` (old, new, figure median, ring percentiles), `drawn_with_others` and
`alone_why` (and per try `alone`, `alone_why`). When a person fails, the
still's message names every try and why.

The still gets a layout record `stills/<NAME>.scale.json` in the same form as a blockout's projection file, so every
size check that exists reads it: `scale.bodies` on the still, and on every take that starts from it.
The face size it expects (`ipd_px`) is the character's own, as their full-length master has it (`Bible.face_ratio`,
eye distance as a share of body height), not the textbook 63 mm: ISHAAN's is 0.068 m at 1.22 m (docs/SCALE.md).

## People in bed (lying, sitting up under the covers): not with this recipe

`"posture": "lying"` and `"sitting_up"` are refused, with a message that says what to do instead. Three ways were tried
on the Flat 1104 night bedroom on 18 Nov 2026, each on real edits:

| way | what the picture model did |
| --- | --- |
| a cut filled by the body or the head (160 to 230 px of the plate, blown up 4 to 7 times) | painted a new room over the blur: another bed, another window, the woman on top of the covers |
| a cut showing the whole bed (400 px) | drew her at about the right size (0.91 to 0.93 by the face) but repainted the bed under her, so she cannot be laid back onto the real bed; ignored the covers |
| the whole picture in one edit | kept the room exactly (0.99) and drew two women across the pillows, or one woman three times too large sitting on the foot of the bed |

The reason is the same each time: in a wide picture the bed is small, a person in it is smaller, and the model has
nothing to hold on to. What the new checks do about it is the real gain: every one of those pictures is now thrown
away (the room is not the room, two faces, a size off by a factor), where before they were accepted.

How to shoot it: someone in bed is a **closer shot of the bed**. Make that still with the `edit` recipe, the plate cut
to the bed as the first picture and the character's master as the second. The person is then large, belongs to their
own bed, and the model draws beds and sleepers well at that size. Keep the wide for people on their feet, on the
floor or on the edge of the bed (a boy standing at the foot of the bed in the wide, then the cut to the mother's face
on the pillow, is also the better film).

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

A shot in which someone starts with their back to the camera and turns round needs only `"turn": true` on the shot.
The people the start still has turned away from the camera are the ones the master face is put on (with anyone who
already faces the camera), and their identity is then judged on the frames where the face shows. You do not need to
add `"chars"` to the shot for this. A turn shot on which the master face went onto no frame at all fails, and so does
one that finds nobody to put the face on: then name the people in the switch, as `"turn": ["NAINA"]`.

### The take is held on its still (`consistency.hold`)

The video model was told the camera is locked and pushed in 6 percent in five seconds anyway, and as the picture
crept it re-imagined its edges: a framed picture grew on a wall, a glass appeared on the floor. Sizes stayed right;
the room did not stay the room. So a take on a staged still with held people is held before it is judged:

1. every frame is matched to the start still (background features; people drop out as outliers) and warped back, so
   the camera stands still. The border this uncovers is filled from the room with nobody in it. Where a person is
   actually cut off by that border (their own pixels reach it on three frames or more: hands or a kurta at the bottom
   edge of a knees-up shot), nothing can be filled in under them, so the whole take is framed a little tighter
   instead, by one fixed amount, until nobody stands in an uncovered border (`hold.view` in the record; the first
   turn shot needed x1.07). Over x1.12 the take fails. The checks read that view, so sizes, places and the camera are
   judged against the still as the tighter framing shows it;
2. away from the people, wherever a frame clearly differs from **the room with nobody in it** (`stills/<NAME>.room.png`,
   kept when the still is staged), the room's pixels are used. Never the still's: the still has the people where they
   started, and in the first closer take the mother's head stayed behind as she leaned forward. People now, the
   places the still has them in (`stills/<NAME>.people.png`), and the strip round both where shadows fall are never
   touched: there the take's own pixels stay. What is put back comes and goes over a few frames, so nothing blinks.

Where the take agrees with the still its own pixels stay: it still looks like video. Its **fine detail** does not: the
video model softens the background as a take goes on, held or not (the car in the round-2 street take: 1216 in the
still, 884 / 667 / 394 in the raw take at frames 0 / 60 / 120; the bed of A03: 129 in the room picture, 76 to 73 in the
held take). So each held frame keeps its own slow part (the picture blurred at 4 px: its light, flicker and soft
shadows) and takes the room's fine detail instead, brought to the frame's exposure, wherever nobody is (the put-back
guard and 18 px more), nothing lives (`alive`), the take rendered the place, and the slow parts agree (within 8 grey
levels in full, nothing from 14 up: a moving shadow edge or a new object keeps the take's own detail). The weight is
feathered and smoothed over frames, so nothing blinks; people's pixels are exactly the take's. `hold.detail` says
"room" and `hold.detail_share` how much of the picture got it. `"detail": "take"` on a shot keeps the take's own detail
everywhere; without a room picture it does not run. The raw render is kept as
`clips/_raw/<take>.unheld.mp4`, the record gets `hold` (how far the camera had gone, how much was put back) and
`camera` (where the camera is after: it must be within 3 percent in size and 2 percent of the width of the still, or
the take fails). A take that needs more than 28 percent of its room put back has wandered too far and fails (the wide proof take needed 16).
`"camera": "free"` on the shot switches all of this off (a push-in you asked for).

**A camera that travelled fails.** A zoom or a push-in only enlarges the picture, and one warp takes it back. A
camera that moves through the place does not: near things grow more than far ones and slide past them. The forest lab
take (FOREST_LAB F01, 18 Nov 2026) dollied forward along the path: the near bench and the boy grew x1.2 while the far
trees hardly changed. One fit over the whole frame follows the far features and read x1.02, the hold took 2 percent
back and put the room back where the frame differed, and the held take showed two benches (the room's at its old
place, the take's own beside the boy). It passed. Four tests now catch a camera the hold cannot take back:

1. **Near things grow faster than far ones.** The camera is also fitted on the still's far features (above the
   horizon + 0.10 of the height) and on its near ones (below the horizon + 0.30), people left out, on every frame where
   both fit, and the ratio near scale / far scale is followed through the take (`hold.travel_per_frame`). Its RATE
   decides (the median of all pairwise slopes over every measured frame, at least 6 frames spanning 15;
   `hold.travel_rate_per_s`): near things growing or shrinking more than **5 percent a second** against far things
   fail the take: *the camera travelled (near things grew N percent a second against far things) ... render again*.
   A zoom or a push-in reads about 0. The rate, not the ratio at the end: on most real takes the near matches stop
   after the first 27 to 39 frames as the ground slides. Real takes, 18 Nov 2026: the forest dolly about 7 percent a
   second; the good push-ins of A03 2.4 to 2.8, P01 under 1. The near band has a keypoint search of its own (the
   camera fit's 3000 strongest keypoints were all trees on the forest and street stills, none on the ground); the far
   side uses the camera fit's matches, or a search of its own where the floor took them (`hold.travel_keypoints`).
   This is for the measure only: the camera that is taken back is fitted as before. The horizon is the location's
   calibration, carried through the still's `frame` (`hold.horizon_y`, `hold.horizon_from`; 0.5 of the height when
   the plate has no calibration). `hold.travel` (the median ratio over the last third) is kept for information.
2. **The near ground slides past the far background.** A camera that rises or tracks sideways changes no size: in
   the round-2 forest take (F02, 18 Nov 2026) the bench slid 81 px down by frame 80 while the trunks held within
   1 px, the size rate read -0.2 percent a second, and it passed. The middle of the near band is mapped by the near
   fit and by the far fit on every measured frame; when the distance between the two grows by more than **1.5
   percent of the picture's height a second** (`hold.slide_rate_per_s`, same slope and same 6 frames over 15), the
   take fails: *the camera moved through the place (near ground slid N percent of the picture's height a second
   against the far background) ... render again*. This sees a dolly, a rise and a sideways track alike. Measured:
   F02 3.4, F01 2.6 (bad); A03 1.0 to 1.26, P01 0.14, P02 and T02 0.0 (good). Where `alive` covers most of the
   picture (over 80 percent, or `"all"`), these measurements keep the living keypoints: trunks, benches and ground
   are all there is to tell that the camera moved (`hold.travel_kept_alive`).
3. **The camera pulled back.** Under **x0.84** against the still the take fails: *the camera pulled back x0.NN:
   taking it back would enlarge the picture and blur it*. Between x0.84 and x0.92 it is held, the background gets the
   room's detail like any held take, and the record says `hold.flags`: *the people are enlarged by that much*. Most of
   the softness of such takes is the video model's own, held or not (the round-2 street take, x0.835: the car 1216 in
   the still, 884 / 667 / 394 raw at frames 0 / 60 / 120); the walker, enlarged x1.17 to x1.2, measured about what the
   raw take has (S02: 270 / 214 held against 331 / 200 raw at frames 60 / 120) and is soft but clean. A push-in (up to
   x1.30) shrinks the frame and loses nothing.
4. **The room keeps changing more and more.** Always, measured travel or not: when the share put back over the last
   third of the take is more than **0.17** above the first third's and over **0.20**, the take fails
   (`hold.put_back_first_third`, `hold.put_back_last_third`; the forest dolly +0.21 to 0.25, good takes up to +0.13).
   It is counted only inside the part of the picture the take rendered (`hold.put_back_inside`): the border a push-in
   uncovers is filled from the room by design and is not the place changing (a synthetic push to x1.20 climbed from 4
   to 22 percent in all, from 0.5 to 0.8 inside). The 28 percent limit still judges the whole share.

The fix is the prompt (a camera that stays where it is),
not `"camera": "free"`, unless the move is wanted: then it needs a layout clip from the blockout.

**Living backgrounds.** Trees, water, a fire, a screen, a flag, curtains in wind move by themselves, and the room put
back froze them: 3.3 percent of the moving tree pixels in the street lab take, 18 percent of the forest canopy, whose
motion halved. Say where the place is alive, on the location in bible.json:

```json
"locations": {"STREET": {"ground": "pavement", "place": "street", "alive": [[0.05, 0.0, 0.42, 0.55]]},
              "FOREST": {"place": "forest", "alive": "all"}}
```

`"alive"` is `"all"` or a list of boxes `[x0, y0, x1, y1]` as shares of the **plate** (not of a closer frame). A
still or a shot may give its own `"alive"` instead (`false` switches off what it would inherit). The stage keeps the
living parts beside the still (`stills/<NAME>.alive.png`, white where alive, cut to the still's frame like
`room.png`); the hold reads the scene as it is when the take is held, so a declaration added later counts. Inside the
living parts the take's own pixels stay unless a **mass** changed: there the frame and the room are compared blurred
at 2 percent of the width, with the same threshold, so a new object (or one that went away) is still put back and
leaves, ripples and flames are not. People and the strip round them are protected as everywhere. The still's features
in living parts are left out of the camera fit while 60 or more remain elsewhere. The record says `hold.alive`,
`hold.alive_share` (of the picture) and `hold.alive_put_back` (the median share of the living parts that was put
back). Declare only what really moves: a wall marked alive keeps whatever the model paints on it, short of an object.

Prompt for such a take: say what stays as well as what moves, and never name a thing you only want to hear. "A wall
clock ticking" in the sound line put a wall clock on the wall behind her; "the wall behind her stays bare and dark"
and "deep night silence" did not.

What it does not do: something the model grows right beside a person (within about 20 px) stays, because that strip is
the person's (except on a room object the matte joins to a person, below: there 4 px). In the wide proof take a pale shape grows at the door's edge next to the boy's sleeve in the last second.
Keep people a hand's width away from busy edges of the plate when you place them.

### Anchors: the start still pinned again later in the take (19 Nov 2026)

The prompt's "the camera stays locked" does nothing: tonight's takes pushed in, panned and travelled (V1_ARRIVAL A01
x1.15 with the near ground sliding 1.8 percent of the height a second, A01 s2134 a room that changed from 2 to 36
percent, V2_NIGHT1 B03 x1.27 with the woman cut by the border it uncovered, A03 x1.15 to x1.18 on all three takes).
The hold takes a zoom back but not travel, so the fix has to be in the render. ltx-2-mlx takes more than one picture:
`--image PATH FRAME STRENGTH`, frame 0 replaces the first latent frame, any other frame is added as guide tokens with
a denoise mask of 1 - strength. Only whole pictures: there is no mask, so the EMPTY room picture cannot be used (the
model would be asked to make the people vanish at that frame). The start still is passed again:

    "anchor": {"frames": [60, 120], "strength": 0.7}      # pixel frames, or "middle" / "end"; false = none

Every held TALK shot (`takes.hold_applies`: a staged still, `"staging": "held"`, no `"camera": "free"`, no layout
clip; and `"kind": "talk"`) gets `{"frames": ["middle", "end"], "strength": 0.7}` without asking. Any other held shot
gets one only when it says so, because the anchor also pins the people (A03 below: the boy never picked the doll up).
A shot with keyframes, a layout clip or an end picture of ANOTHER still gets none. The anchor is part of the take's tag (a new render), but a take accepted before
anchors existed stays accepted. The hold now also runs on shots whose `end_still` or keyframes are the start still
itself (they pin the same view).

Measured on real renders (same seed as the failed take, 121 frames; camera = the hold's fit against the still;
grain = mean |picture - its blur at 1.5 px| on a plain wall, frames 30 to 96; brightness = mean grey of the frame):

| take | anchor | camera | hold | grain | brightness f0 -> mid -> f120 | QC |
| --- | --- | --- | --- | --- | --- | --- |
| A01 s1134 | none | x1.15, slide 1.8 %/s | fails (travel) | 0.39 to 0.42 | flat | camera x1.07 fail, travel fail |
| A01 s1134 | [60, 120] at 0.5 | x0.9995, shift 0.0001 | 0.1 % put back | 0.53 to 0.65 | flat | PASS (words 0.89) |
| A01 s1134 | [60, 120] at 0.3 | x0.9997 | 0.1 % put back | 0.98 to 1.44 (visible speckle) | flat | PASS (words 0.89) |
| B03 s1155 | none | x1.27, shift 4.3 % | fails (border x1.22) | 0.16 to 0.19 | 40.7 -> 40.2 -> 39.4 | camera x0.82 fail |
| B03 s1155 | [60, 120] at 0.3 | x1.0019 | 1 % put back | 0.50 to 0.61 | 40.7 -> 53 to 57 -> 48.5 | fails: "the picture changes right after the first frame (brightness +17)" |
| B03 s1155 | [60, 120] at 0.5 | x1.0015 | 0 % put back | 0.23 to 0.38 | 40.7 -> 47 to 49 -> 41.5 | camera passes (words 0.92) |
| B03 s1155 | [60, 120] at 0.7 | x1.0001, shift 0.0005 | 3 % put back | 0.19 to 0.21 | 40.7 -> 41.5 -> 40.1 | camera passes (words 1.00) |
| A03 s1148 (beat: he is to pick the doll up) | [48, 96] at 0.7 | x0.9998 | 0 % put back | | | PASS, accepted: but he never picks the doll up |

(Every B03 take, anchored or not, also fails "NAINA: face visible in only 0/20": her face at night is under the
identity check's size. That is not the anchor's doing.)

The camera stops at every strength tried, 0.3 to 0.7. What the strength changes is the picture: a weak guide makes the
model add grain (salt-like speckle on plain walls, three times the unanchored level at 0.3) and pump the brightness
up between the anchors and back down at them (+17 grey levels at 0.3, +8 at 0.5, +1 at 0.7). 0.7 is as clean as no
anchor. Hence 0.7.

What it costs: the people move less. Motion of each person in the held take (mean change between frames two apart
inside their figure, minus the same in a ring round them, which is what the camera's leftover adds; grey levels;
`film/tools/motion_cmp.py`):

| take | KABIR (speaks) body / head | NAINA body / head | ISHAAN body / head |
| --- | --- | --- | --- |
| A01 s1134 none (held by force) | 5.5 / 9.6 | 3.9 / 5.2 | 6.9 / 7.8 |
| A01 s2134 none (held by force) | 4.3 / 9.6 | 4.8 / 7.4 | 5.4 / 7.3 |
| A01 s1134 at 0.5 | 1.7 / 4.3 | 0.2 / 0.1 | 0.2 / 0.4 |
| A01 s1134 at 0.3 | 1.0 / 3.3 | 0.5 / 0.1 | 0.2 / 0.5 |

| take | NAINA (speaks) body / head |
| --- | --- |
| B03 s1155 none | 1.6 / 1.9 (the camera's push dominates) |
| B03 s2155 none (held, passed the camera) | 4.6 / 5.5 |
| B03 s1155 at 0.3 / 0.5 / 0.7 | 1.4 / 2.8, 1.5 / 3.1, 1.2 / 2.5 |

The speaker still speaks (the words check reads 0.89 to 1.00, the mouth opens and closes in the strips), the father
lifts a hand; the mother and the boy in A01, who only "smile and look around", barely move: by eye they stand like
a photograph with blinking eyes. The unanchored numbers are inflated by the travel the hold could not take back, but
not by that much. Lowering the strength does not buy the motion back (0.3 moves no more than 0.5 or 0.7 on the same
seed: the performance is the seed's, the anchor only pins the camera and the room). For a shot where someone has to
DO something the anchor is worse: A03 at 0.7 held the camera (x0.9998) and the doll (outline 0.92 of its start), and
the boy stood at the window for four seconds holding nothing; the doll stayed on the floor beside him. The take passed
every check and was accepted ("must_see" is read by eye). That is why only talk shots get the anchor by default. When
people must move more than the anchor lets them: `"anchor": {"frames": ["end"]}` (one guide, untested) or no anchor
and another seed.

Renders, strips and records: `opus-fix/film-camera/review/opus_camera/` (R1 to R6 strips, `run_R*.log`) and the takes
in `scenes/*/clips` (A01_s1134_61bba2 at 0.5, A01_s1134_f48adc at 0.3, B03_s1155_b023cd / 0a3766 / 1541a1 at 0.3 / 0.5
/ 0.7, raw renders in `clips/_raw/*.unheld.mp4`).

### Overscan: rendered wider than the frame, held, cut back (19 Nov 2026, `consistency.overscan`)

Anchors stop the camera and freeze the people with it. Without them the hold fails on talk shots because the video
model pushes in or drifts (B03 s1155 x1.27, A01 s1134 x1.15) and taking that back uncovers a border the take never
rendered; where someone's body reaches that border nothing can fill it, the take is framed tighter, and over x1.12 it
fails. Overscan gives the take rendered pixels outside its frame:

1. A still with a `"frame"` is staged on the whole plate enlarged so that the frame is film size. `stage.build` now
   keeps that whole staged picture (`stills/_overscan/<STILL>.canvas.png`, `.canvas_people.png`, `.canvas.json`).
   For a still staged before 19 Nov it is rebuilt: first by replaying the staging from its kept edits
   (`stage.build(replay=_work/<STILL>)`, no image model; used only if its frame is the still pixel for pixel), else by
   extending the still: the still itself inside the frame, the enlarged plate outside, and every person the frame cuts
   continued past its edge from the edit their staging used, laid on its recorded cut and toned to the still on the
   person's own pixels. The step at the frame's edge is measured (mean grey levels over the 24 px inside the edge, on
   the person) and refused over 12. Flat 1104's stills (staged at 11:3x on 18 Nov, the fit and the contact shadow came
   later that day) do not replay; extended: B03 NAINA 4.8, A02 NAINA 2.3, ISHAAN 1.2 grey levels, invisible by eye
   (`film-overscan/review/*_render_still_frame.jpg`).
2. The render still is the largest box up to the factor (default 1.25) round the frame, in multiples of 64 px
   (`ltx-2-mlx generate --distilled` is two-stage and snaps to 64), moved to lie inside the plate: 1280x704 round a
   1024x576 frame, x1.25 across and x1.22 down, nothing resized, so the frame inside it is exactly the film's pixels.
   Margins may differ (A02: 163 px left, 93 right, 64 top and bottom).
3. LTX renders 1280x704 on it. The hold fits the camera on the whole wide take against the wide still, its wide room,
   people, living parts and horizon, and cuts the held frames to the frame (`hold.hold_frames(keep=...)`). Everything
   the hold judges is judged inside the frame: the share put back and its climb (same bars, MAX_REPAIR 0.28, CLIMB),
   who is cut by an uncovered border, the tighter view (in the frame's pixels). The wide shares are reported as
   `put_back_wide`. MAX_SCALE (1.30) is unchanged: a take that pushed in further is refused, overscan or not.
4. The face lock, the mouth guard, QC, the layout and scale records read the cut take in the frame's coordinates as
   before. Only the hold sees the wide pictures.

The switch: `"overscan": true | false | <factor>`. On by default for a held shot (`takes.hold_applies`) rendered
with LTX, without a layout clip, whose still has a frame leaving room for at least x1.12 on both axes. With overscan
on, the default anchor is off; an `"anchor"` written on the shot still applies (its picture is the wide still too).
The render box is part of the take tag. A still WITHOUT a frame (the whole plate, A01_FAMILY) has nothing outside
it: no overscan, the hold and the default anchor stay as they were. Overscan does not outpaint.

Measured on real renders (8 LTX takes, one at a time through the heavy lock; Flat 1104 copies in
`opus-fix/film-overscan`). Camera = the hold's fit of the raw wide take; residue = the final cut take fitted against
the still (scale, largest shift). Motion = `motion_cmp.py`'s measure (mean change between frames two apart inside the
figure, minus a ring round it), body / head, grey levels. "Old unanchored" are the takes Addy found expressive
(A02 s2141_c6cf89, B03 s2155_6a9d23; B03's was held with a x1.10 reframe, which its residue shows).

| take | camera (raw) | residue | NAINA body / head | ISHAAN body / head | QC | face lock p20 (2nd scorer) | mouth ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A02 old unanchored s2141 | | x0.9999 | 2.93 / 4.34 | 4.97 / 8.78 | | | |
| A02 anchored mid+end 0.7 s1141 | | x1.0000 | 1.51 / 2.67 | -0.03 / -0.03 | | | |
| A02 end-only 0.4 s1141 (film-loose) | | x1.0001 | 4.73 / 7.10 | 3.01 / 4.78 | mouth guard 0.64 | | |
| A02 overscan s1141 | x1.0006 | x1.0000, 0.0 px | 5.00 / 7.17 | 4.82 / 4.92 | PASS, accepted | N 0.80, I 0.77 | N 0.88 (speaker), I 0.80 |
| A02 overscan s2141 | x1.0104 | | | | hold refused: room changed 29 % (last third 41 %) | | |
| A02 overscan + end 0.4 s2141 | x0.9999 | x1.0001, 0.1 px | 3.62 / 5.24 | 5.35 / 6.04 | FAIL: glitch spike at frame 119 | N 0.78, I 0.82 | N 0.96, I 0.81 |
| B03 old unanchored s2155 | | x1.0997 (reframed) | 4.55 / 5.51 | | | | |
| B03 anchored mid+end 0.7 s2155 | | x1.0087 | 0.96 / 2.29 | | | | |
| B03 end-only 0.4 s1155 (film-loose) | | x1.0093 | 2.07 / 3.62 | | PASS | | |
| B03 overscan s1155 | x1.3705 | | | | hold refused (over x1.30) | | |
| B03 overscan s2155 | x1.3024 | | | | hold refused (over x1.30) | | |
| B03 overscan s3155 | x1.5564 | | | | hold refused (over x1.30) | | |
| B03 overscan + end 0.4 s1155 | x1.0010 | x0.9991, 1.9 px | 4.16 / 5.05 | | PASS | 0.81 | 0.80 (raw mouth kept) |
| B03 overscan + end 0.4 s2155 | x0.9989 | x0.9996, 0.3 px | 2.38 / 3.39 | | PASS | 0.83 | 0.72 (raw mouth kept) |

What it showed:
- Where the take holds, the camera is gone: residue 0.00 to 0.09 percent of scale and under 2 px, no border, no
  seam at the crop (strips and side-by-sides in `film-overscan/review/`).
- A02 without any anchor is what Addy asked for: steady and free. The mother walks, gestures and turns to the boy;
  the boy turns, looks up, grins. Against the old unanchored take NAINA is 171 / 165 percent, ISHAAN 97 percent of
  body and 56 percent of head (his head moves out of the still's figure box, which the measure reads less well; by
  eye he moves more than in the old take). One take of two; the other changed the room too much and was refused.
- On a wider picture the model pushes in FURTHER, not the same: B03 s1155 x1.27 at 1024x576 became x1.37 at
  1280x704, s2155 x1.10 became x1.30, s3155 x1.56. Every pure overscan B03 take was refused by MAX_SCALE. Overscan
  alone does not hold B03.
- Overscan with a light end anchor (`"anchor": {"frames": ["end"], "strength": 0.4}`) holds every take tried (x0.999
  to x1.001) and passes QC on both B03 seeds; s1155 keeps 91 / 92 percent of the old unanchored motion (end-only
  without overscan: 45 / 66 percent; the full anchor: 21 / 42), s2155 52 / 62 percent.
- The end anchor has a cost of its own: the LAST frame snaps back to the start still. Frame 119 -> 120 changes by 9.7
  to 18 grey levels on average against 0.3 to 1.3 between other frames (B03: darker and grainier; A02: both people
  jump back to their start poses). QC's glitch check caught it on A02 s2141 (peak 18) and not on B03 (peaks 10.0
  and 10.4). The coordinator's end-only takes without overscan have the same snap (B03 s1155 11.8, A02 s1141 10.7).
  Trim the last frame in the edit, or render a frame more and drop it, before using end anchors.

So the default stays as built: overscan on and no anchor for held shots on framed stills. B03 (one person, small in
the frame at night) needs `"anchor": {"frames": ["end"], "strength": 0.4}` written on the shot and its last frame
trimmed; A02 does not.

### Room objects the matte takes for a person (19 Nov 2026)

A01's rolled floor mat lies under the father's left shoe. Measured on A01 s1134 and s2134, frame by frame: every pixel
of the mat that differed from the room lay inside the father's OWN matte (the fast matte network joins the mat to his
legs), not in the 20 px strip round him. So nothing was put back there and the mat turned into whatever the take drew.
Now (`hold.room_objects_of`): what the matte calls a person on the first three held frames (0, 2, 4, all three) more
than 7 px from where the still has people (its exact masks, `people.png`), in pieces of at least 0.03 percent of the
picture, is a room object. It is left out of every frame's people, and on it only 4 px round people stay the take's
(not the 20 px strip). On a frame where the object SLID (its first-frame patch is found again clearly better more than
4 px away: the camera slid the near ground) it is left to the take as before: put back where it was, A01 s2134 showed
two mats, the room's at its old place and the take's slid copy under it. `hold.room_objects_share`,
`room_objects_put_back`, `room_objects_slid_frames` in the record; `room_objects=False` (or `--no-room-objects`) as
before. Measured: A01 s1134 (no anchor) 0.24 percent of the picture found as room objects (the mat), a median of 34 percent of it
put back on the 106 frames where it had not slid (15 slid); A01 s2134: it slid on 36 frames and nothing was put back
on the others, so the take is as before. On those two takes the mat's "ball" was mostly the camera's travel (the mat
seen from elsewhere), which only the anchor cures. What it does not do: a person who steps onto such an object has those pixels unprotected (none of tonight's
takes did). And with an anchored take the mat simply stays a mat (A01 s1134 at 0.5 and 0.3: nothing to put back).

### Props that change (19 Nov 2026, `consistency.props`)

A held prop is laid on from its master when the still is staged and the video model sees it only in the start still.
In A03 the doll was picked up and came back larger with a different face and hair on all three takes, and they
passed. The take checks now follow every prop a staged still's people hold through a held take:

- where it starts: `stills/<NAME>.props.png`, written by the stage since 19 Nov 2026 (only what shows, not the part
  behind the hand); for a still staged before, the prop's master, matted, matched in the still at the size the
  calibration gives it (A03_WINDOW and B02_WINDOW: found again at 0.89 and 0.91);
- how it is followed: by colour. On the take's first frame the prop's pixels, the people's and the room's give three
  histograms (hue, saturation, a little brightness, spread one bin); a pixel is the prop's where its histogram gives it
  60 percent. The colour model must find the prop on that first frame with an IoU of 0.6 or nothing is judged ("checked
  by eye"): A03 by day 0.74 to 0.75, B02 at night 0.50 to 0.52 (it also takes the floor's shadows). On every third frame
  the prop is the group of prop-coloured pieces nearest where it was; its area, its outline (IoU centre on centre) and
  its colours (Bhattacharyya) are compared with the first frame, and a prop-coloured piece of 0.3 of its size that was
  not there on the first frame, away from it, counts as a second one;
- it fails a take when over the last third the area is outside x0.55 to x1.7, the outline under 0.40, the colours over
  0.55, or a second one shows on more than a quarter of the frames ("render again (another seed)").

| take | area | outline | colour | second | result |
| --- | --- | --- | --- | --- | --- |
| A03 s1148 (held) | 0.33 | 0.28 | 0.41 | 0 | fails: size, shape |
| A03 s2148 | 0.20 | 0.19 | 0.42 | 0 | fails: size, shape |
| A03 s3148 | 0.36 | 0.24 | 0.36 | 0 | fails: size, shape |
| B02 s1148 / s2148 / s3148 | | | | | not judged: the colour model cannot tell the doll at night (0.51, 0.50, 0.52) |
| A03 s1148 anchored at 0.7 (the doll stays on the floor, untouched) | 1.00 | 0.92 | 0.22 | 0 | passes |

Be honest about what that measures: in A03 the boy PICKS THE DOLL UP, so its area and outline change for two reasons
at once, being turned and covered by his arms and being redrawn. The numbers fail all three, which is right by eye, but
the bars were read off these three takes only and no good take of a handled prop exists yet to show where a good one
lands (the anchored A03 take, where the doll is not touched, reads 1.00 / 0.92 / 0.22: a prop left alone is far
from the bars; one turned in the hands is not known). The doll grew in the picture while the measured area fell (0.2 to 0.36): the redrawn doll's hair and frock
came out in other colours, so less of it reads as the doll. The "second doll near the wardrobe corner" of A03 is a
teddy and a mobile in other colours: the second-prop rule does not see it (0 on all three). Off with `"props_check":
false` on the shot. A repair (the still's prop pixels moved along with the tracked prop) was not built: the one prop
that barely moves (B02's doll hanging from the hand) is the one the colour model cannot follow, and A03's doll is
picked up, so the still's pixels are not what should be there.

## The proof (Flat 1104, original night bedroom with the lamp on, 18 Nov 2026)

Scene files, stills, takes (raw and held), records and the six calibrations with their sheets are in
`videos/flat-1104/_proof/stage/`. Everything below was made from scratch by this code in one run.

| what | result |
| --- | --- |
| BED_NIGHT, wide: mother sitting on the foot of the bed, father standing at the window, boy standing by the lamp with the doll | drawn at 0.94 / 0.99 / 0.95 of the size the room demands (first try, first try, second try); the same figures measured again on the finished still: 0.94 / 0.99 / 0.94; doll laid on at 0.35 m; identity in the staged cuts 0.77 / 0.59 (in profile) / 0.55 |
| take P01 from it, 121 frames | camera had gone x1.064, after the hold x1.000; 16 percent of the room put back; three people in every look; figures 0.95 / 0.99 / 0.95 through the take; no fails, no flags |
| BED_NIGHT_MS, the same room framed closer (`frame`, 0.6 of the width): mother and boy | 1.04 / 0.98, both first try; faces now large enough for the main check: 0.72 / 0.73 |
| take P02 from it | camera x0.998, after the hold x1.000; 3 percent of the room put back; two people in every look; figures 0.95 / 0.97; passes, flagged: faces under 90 px are judged by eye, and the take has no sound. By eye: the room and sizes hold; the mother ends with her head bowed and the doll changes shape in the boy's hands in the last second (the video model's doing: the still pins the doll only at the start) |
| FLOOR: father kneeling, boy sitting cross-legged on the floor | 1.00 / 1.00 (first try, third try) |
| boy from behind at the foot of the bed, the doll hanging from his hand | 1.00 on the third try; the doll is its master picture, no edit |

## What fails, and what to do

| the record says | do this |
| --- | --- |
| `X could not be drawn at the right size in 4 tries` (each try and why follow) | move `at` so the whole figure fits the frame, or name what they stand next to in `doing`; "no fit: it needs x1.30" means the edit drew them far too small for the cut |
| `he wears NAINA's clothes, not his own` (a try) | nothing: the next try is drawn alone. If every try fails so, look at the masters: two costumes that look alike cannot be told apart |
| `not seated where "at" says (N px to the left)` | put `at` at the floor point under the front of the seat, look at the `--dry` guide |
| `the same cut as an earlier try` | the cut is at its smallest (220 px) and the figure could not be fitted: stage the person nearer the camera |
| `X was not drawn by the edit` | the spot is hidden behind furniture in the plate: move `at` forward |
| `the edit drew two people where one was asked for` (in the log, every try) | `doing` names somebody else ("looks at his mother"): describe only this person |
| `the edit painted a new room instead of adding to this one` (in the log, every try; "the cut cannot grow further" at the end) | the person is too small, or the ground round them too plain, for the edit to hold on to: stage them nearer the camera, beside something (a bench, a tree), or use a closer `frame` |
| `X is "lying": someone in bed cannot be staged ...` | make it a closer shot of the bed with the `edit` recipe |
| `the doll could not be put in his hands` | drop `holds` and say it in `doing`, or stage the person nearer the camera |
| `X: identity 0.49 < 0.50 ..., measured in the staged crop` | the face is raised, lowered or in bad light: have them face the camera (`doing`: "his face toward the camera"), or stage them nearer the light |
| `the plate ... is not calibrated` | `calib solve` for that location, look at the sheet |
| `X is an animal: an animal's posture is "free" ...` | write `"posture": "free", "pose": "stands on all four legs", "tall_m": 0.75, "wide_m": 1.0` (to the top of its head in that pose, its length side-on: a medium dog) |
| `X is "posture": "free" without "pose" / a "tall_m" over 0` | say the pose in words and its height from the ground to the top of the head (or the highest point) in metres |
| `X: her face is showing: it is hidden in this costume` (a try, or the still) | the next try is made by itself. If every try shows it: the picture model draws a face on anyone who faces the camera, whatever the words say (HALL_GHOST, 18 Nov 2026: 8 tries of 8, with the hidden words and with the head bowed). Stage her from behind (`"facing": "away"`): accepted on the first try. A master that shows the face carries it into every still: look at her masters too |
| `X: no side master, the front master was used` (a flag) | build the side (`bible bodies X --view side`, or `"seed_view": "side"` when the seed is side-on), accept, lock, stage again |
| `X: no readable face in this costume: who it is, is checked by eye` (a flag) | look at the still: nothing measured who it is |

## What it cannot do

- People in bed: see above.
- For `"feet": "off"`, `at` is the point on the ground straight below the seat, not where the feet hang: put at the
  feet, the person is sized for a spot farther away and drawn too small.
- A person whose feet are hidden behind furniture is measured from where the figure ends, which is too short: stage
  them where the feet show.
- A person whose feet are below the plate's own bottom edge is measured by the head's height above that edge only.
  The still says so in its flags; look at it, because the edit may squeeze the whole figure in. This was found on
  18 Nov 2026: a woman drawn at 0.63 of her size was accepted as 0.94 when only the frame cut her feet off. That case
  is fixed by staging on the whole plate. This one, with the feet below the plate itself, is not.
- Two people who overlap in the picture are drawn one after the other; the nearer one is drawn second and may cover
  the first. Hugging or carrying cannot be staged (a second person named in `doing` is drawn unmeasured): shoot it
  closer with the `edit` recipe.
- Faces in a wide take are 40 px wide: the take checks cannot read them (identity was measured in the staged cut of
  the still). A shot about a face needs a closer `frame`. Since 19 Nov 2026 a face 40 to 90 px wide is locked to the
  master on every frame and judged by the second scorer on the locked frames (docs/FINISH.md, "19 Nov 2026: a face
  lock for every shot whose people face the camera"); under 40 px it stays a flag for the eye.
- The camera of a staged still does not move. A push-in is a crop and is fine; a camera that travels fails the hold
  (near things growing more than 5 percent a second against far ones, `hold.travel_rate_per_s`) and needs a
  layout clip from the blockout. Since 19 Nov 2026 held shots are rendered with anchors (the start still again at the
  middle and the end, 0.7), which stopped the camera on every take tried; the price is that people move less (in A01
  the two who do not speak barely move). See "Anchors". A held shot on a still WITH a "frame" is rendered with
  overscan instead (no anchor by default, see "Overscan"). A still WITHOUT a frame (the whole plate, A01_FAMILY) has
  no picture outside it, so it cannot have overscan: it keeps the anchor. Nothing is outpainted. To give such a shot
  overscan, stage its still with a "frame" a little inside the plate (at most 0.80 of its width leaves room for x1.25).
- A prop that is handled (picked up, turned) is judged by its colours, area and outline against the first frame: a
  redrawn doll and a doll turned in the hands are not told apart, and at night the colours cannot follow the prop at
  all (it is then left to the eye). A second prop-like thing in other colours (A03's teddy and mobile) is not seen.
- A plate whose camera looks steeply down or up breaks the two-number model. Keep the horizon inside the picture.
- A free pose has no body part at a known height: when the plate's bottom edge cuts it, the words only say that its
  lowest part is not in the picture. Its eye height in the layout record (`eye_m`) is `tall_m` less 0.064 of the
  character's height, which for an animal means nothing (no check reads it for someone with no readable face).
- Nobody and nothing measures who an animal or a hidden face is. The clothes check only says the colours are its own.
- A hidden face cannot be drawn from the front. Facing the camera, the picture model draws a face whatever the prompt
  says; the checks refuse every such try, master and still (18 Nov 2026: GHOST, hair over the face: all three front
  bodies and 8 staged tries of 8). Such a character is staged from behind, or far and small. Its key master (head and
  shoulders) did come out hidden.
- Someone walking toward a locked camera makes the video model pull the camera back (STREET S02 x0.84, S03 x0.86,
  18 Nov 2026). Down to x0.84 the take is held and flagged (the people are enlarged by that much and are soft);
  further it is refused. Let the walker cross the frame or walk away, or shorten the take.
- On a path or a road that runs away from the camera the video model often travels or rises along it: of four forest
  takes two were refused (near things growing 6.6 percent a second; the ground sliding 3.4 and 5.3 percent of the
  height a second) and one held clean. Render another seed; do not loosen the rule.
- The picture model lights a person from the front whatever the place. In dusk and backlit places the figure is
  brought down to the plate's level by the brightness rule, but its light still comes from the wrong side: say the
  light in `light`, lower `"exposure"` by hand where it shows, or stage the person where frontal light is believable.
- Models: Krea-2 is listed by the model server but its weights are not on this machine (`NoWeightFiles`).
  MiniMax-H3 needs about 74 GB free and this machine idles at 65 to 67: it starts only with other apps closed, waits
  at most three minutes and then says so. Its path is wired and tested on stand-in data, never on a real take.
