# Cinema Studio and 3D Angles

A film-language layer on top of the stills and LTX: pick a camera look, lens, shot size, angle, up to two camera moves,
light, genre, decade, colour grade and an emotion, and the engine writes the still prompt and the LTX motion prompt.
Nothing here is a trained model. The catalog holds tested phrases, `compose.py` joins them by the LTX rules, and Claude
can rewrite the draft at runtime from the same brief.

## Where it lives

| Piece | File |
|---|---|
| Options (camera, lens, focal, aperture, shot size, angle, 35 moves, tempo, light, genre, decade, 14 grades, emotion wheel) | `src/cinema/catalog.json` |
| Prompt composer, warnings, brief for Claude | `src/cinema/compose.py` |
| 3D Angle wording (no dependencies) and the reshoot tool with identity scoring | `src/cinema/angle_prompt.py`, `src/cinema/angles.py` |
| Web UI tab and routes | `src/studio/web/cinema.js`, `src/studio/web/cinema_routes.py` |
| MCP tools for Claude | `cinema_options`, `cinema_brief`, `reshoot_angle` in the studio server |

## Rules the composer enforces

* Options describe the **look**, never the gear. "Shot on a <camera>" makes image models draw a camera into the frame.
* The motion prompt says what **changes**; it does not re-describe the still.
* At most **two camera moves** per clip, in the order picked. A third is dropped with a warning.
* Moves that circle the subject (arc, orbit, robot arm, bullet time, snorricam, whip pan, dolly zoom) are marked risky:
  LTX tends to change the room or the face. The safer route is **3D Angle**: make the still at the new camera position
  first, then animate it with a simple move.
* Tempo options that ask for cuts inside one clip are marked; cut in the edit instead.
* Colour grades exist twice: a phrase for the prompt and an exact ffmpeg filter for the edit (`/api/cinema/grade`,
  or `"grade"` in a scene's `edit` block).
* Emotions come in three strengths and are restrained on purpose. A big expression costs identity (see CONSISTENCY.md).

## 3D Angle

`python -m cinema.angles still.png out.png --yaw -45 --pitch 20 [--distance closer] [--film <film> --char MEERA]`

Measured on Mage-Flow Edit Turbo (Arjun's kitchen still, 16 Nov 2026): the camera position changes reliably (three-quarter,
profile, high, top-down). The face holds on small turns (0.59 at 25 degrees) and slips on big ones (0.43-0.47 at 45
degrees, profile cannot be measured). With `--film` and `--char` the tool scores the result against the bible and says
when it failed, so a wrong face is not silently used. For bible characters in a film, prefer a `compose` still built
from the character's own left or right master view.

## Camera-move lab

`videos/_cinema_lab/moves_lab.py` renders one still with several move phrases and records motion and background
change (`moves_lab.json`). Use it before trusting a new phrase.

First run (16 Nov 2026, wide kitchen still, 3 s, same seed):

| Move | Rated | What LTX did | Motion mean / peak | Room held |
|---|---|---|---|---|
| Dolly in | ok | clear push-in | 1.91 / 2.23 | yes |
| Truck left | ok | camera slides left, window enters frame | 3.04 / 6.15 | yes |
| Handheld push-in | ok | clear push-in | 1.79 / 2.20 | yes |
| Pan right | ok | slight pan | 0.90 / 1.51 | yes |
| Crane up | ok | weak, mostly static | 1.17 / 1.80 | yes |
| Arc left | risky | not executed (stayed put) | 0.92 / 1.41 | yes |
| Drone orbit | risky | not executed (stayed put) | 1.09 / 1.99 | yes |

So on this still the circling moves were ignored rather than destructive; an earlier lab saw them jump to another room.
Either way they cannot be relied on, which is why the panel points to 3D Angle for them.

## Web UI

The Studio page (`~/ai/content-studio/web`, port 8790) has a **Cinema** tab: scene and action boxes, grouped chips for
every catalog section, ordered multi-select for moves (two at most), an emotion wheel with strength, a 3D Angle pad
(needs a start still), a live prompt preview that you can edit, **Make the still** and **Render the shot**. In the
gallery lightbox, images get **Cinema** (use as start still) and images and videos get **Grade** (ffmpeg preset, saved
as a new copy). Jobs go through the Studio queue; the engine's `heavy.py` now takes the same lock file, so a film run
and a job from the phone cannot render at the same time.
Backups of the files replaced on 16 Nov 2026: `app.py.bak-2026-11-16-before-cinema`, `index.html.bak-2026-11-16-before-cinema`,
`server.py.bak-2026-11-16-before-cinema`. Restart only the web app with
`cd ~/ai/content-studio/web && NO_TUNNEL=1 nohup uv run --script $PWD/app.py >> app.log 2>&1 &` (run.sh also kills the tunnel).
