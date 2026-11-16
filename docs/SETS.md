# Sets: a house with rooms, a map and props that stay put

A character bible stops a face changing between shots. A set does the same for a place.

| Level | What it is | ID |
|---|---|---|
| set | the building | `HAVELI` |
| room | a room in it | `HAVELI/KITCHEN` |
| exits | which room each door leads to: the map of the house | `"doorway behind the camera": "CORRIDOR"` |
| view | a locked picture of the room from one side. `front` is the room's location master; other views are made once, as an angle reshoot of a locked view, and then locked | `front`, `reverse`, `left` |
| variant | the same view in another light or state | `master`, `night`, `night_blood` |
| item | a fixture (never moves) or a prop (belongs to the room), with an ID, a description and a box in a view. `variants` limits it to some states, `"lit": true` marks a fire or lamp that must stay burning | `STOVE_FIRE`, `MEAT_PLATE` |

Everything lives in `<film>/bible/sets.json`; the sheet is `bible/sheets/SET_<NAME>.jpg` (map, then every view with its
items boxed: blue fixture, orange prop). `sets lock` records the file hashes in `bible/sets.lock.json`.

```
python -m consistency.sets <film> status | sheet | lock --by NAME | verify
python -m consistency.sets <film> locate <image>                         which room, view and variant is this?
python -m consistency.sets <film> inventory <image> <SET/ROOM> [view] [variant]
python -m consistency.sets <film> view <SET/ROOM> <name> --yaw 180        make a new view once (image edit), then list its items and re-lock
python -m consistency.watch sets <film>            python -m consistency.watch room <film> <image-or-clip> <SET/ROOM>
```
MCP (ultron-director): `watch_set`, `watch_room`, `add_room_view`.

## How the checks work (no extra model)
- **Which room.** SIFT features of the frame are matched to every locked view; a view counts when 14 or more matches
  agree on one camera position (scale, turn, shift). Measured on Munh Dikhai: kitchen stills and takes 27-257 matches,
  including close-ups and the push-in; the old film's bedroom and corridor 3.
- **What is in place.** The locked view is laid over the frame with that camera position. Each item's box is then
  compared (structure, lighting ignored): `present`, `hidden` (a person or other large foreground covers it),
  `out_of_frame`, `unclear`, or `changed`. A `lit` item is checked for bright pixels: a fire that goes out is `changed`.

## Limits, measured
- Small items in dark or blurred frames often read `unclear`; in close-ups (room enlarged past 1.2x or under 40
  matches) nothing is called `changed`. Treat the item report as a pointer for the eye, not a verdict. It is NOT wired
  into take QC as a hard fail yet.
- Only the kitchen is locked for Munh Dikhai. Corridor, bedroom and courtyard are on the map as `planned`.
- Other views of a room are invented by the image model the first time (it cannot know what is behind the camera).
  That first picture becomes the truth; get it approved before shooting toward it.
- Boxes are drawn by whoever authors the set (usually Claude, looking at the gridded plate). There is no object
  detector.
