---
name: studio-consistency-qc
description: Keep characters, costumes, props and locations identical across every shot of a film made with the local studio, and stop bad takes from reaching the edit. Use for any multi-shot story (short film, series episode, ad with a recurring character), when faces change between shots, when hands or props look wrong, or before reshooting an existing film. Character bible with locked masters, stills as edits of masters only, identity checks against the masters, hand checks, hard-fail takes, per-scene review sheet and a gate in front of the edit. No model or LoRA training.
---

# Consistency and QC layer (`src/consistency`, built 2026-11-16 after the Munh Dikhai review)

Read `docs/CONSISTENCY.md` and `docs/CONTINUITY.md`. This is the working order and the lessons.
**Use the `ultron-director` MCP server when it is connected: call `guide`, then `watch_scene` before and after every
change. It reports problems and next actions in JSON, so you do not have to be told what is inconsistent.**

## Joins come first (the user's rule)
A big cut (new angle, new size, another character) is fine. A small scenario cut is not: the same person in about the
same framing (a head-spin), an action that is skipped (crouching with her back to us -> standing facing us), or any
cut while two characters are in contact. Run `judge_cuts` BEFORE rendering. Fix a jump cut or a contact cut with
`chain_shot` (B starts on `frame:A:last`), a skipped action with `add_bridge` (a `bridge` shot from A's last frame to
B's first frame that plays the action). Declare `state_in`, `state_out`, `shot_size`, `angle`, `contact` on shots.
For one long unbroken take, chain everything: a 30 s single take is six chained 5 s takes.

## Order of work
1. **Bible** (`<film>/bible/bible.json`): every character gets a seed portrait, a `look` line, a `keep` sentence and
   costumes; locations get a master plate and variants (night, blood on the floor...) as edits of the plate.
   `python -m consistency.bible <film> build`, then LOOK at `bible/sheets/*.jpg` before `lock`.
2. **Scene file** (`<film>/scenes/<SCENE>.json`): stills + shots. You (Claude) write this from the story.
3. `consistency.stills` -> `consistency.takes` -> `consistency.review sheet` -> look at the scene sheet ->
   `consistency.review record` -> `consistency.review gate` -> `consistency.assemble`.
Run everything from `src/` with the avatar venv python. One heavy job at a time is enforced by `heavy.py`.

## Still recipes (measured on Mage-Flow Edit Turbo)
* A two-reference edit ("put the person from image 2 into the room of image 1") holds identity at only **0.42-0.51**.
  Use it only when the face cannot be read anyway (wide shot, back view), with the **location plate first** so the
  room stays pixel-true.
* For any shot where the face matters use **`"recipe": "compose"`**: the character's grey-backdrop cut-out is placed on
  a crop of the locked location plate (raw composite 0.78-0.93), then one small relight edit (0.60-0.71) and optional
  `then` steps that change ONE thing each.
* Single-reference edits that change only the background or only the costume hold **0.70-0.90**.
* Big expressions cost identity score: wide bloody smile 0.42, scream 0.31-0.36 as a plain edit. Start the take from
  a calm face and let LTX act the expression; build a scream end-frame with `compose` at scale ~2.5 (0.49).
* The edit model has **no seed**; candidates vary size and wording and differ by only about 0.05. If a recipe fails,
  change the recipe, not the candidate count.

## Prompt wording that bit us
* "keep his light stubble exactly as light as it is" turned the stubble **white** and aged him 20 years (ArcFace still
  said 0.61). Say "short dark stubble, smooth cheeks, no beard, 29 years old".
* "lit by a flashlight" / "a hard white light from behind the camera" draws a flashlight, a candle or a glowing niche.
  Describe where the light falls ("her face and chest are lit softly from the direction of the camera").
* "red sindoor in her hair parting" drew a red line down the forehead. Leave marks that are already right alone.
* "teeth bared in a snarl" gave fangs. Say "ordinary human teeth".
* Edit prompts accept "add no new objects, no flame, no lamp". LTX prompts still must not use negations.

## What the numbers cannot see
ArcFace does not notice a beard changing colour, skin getting paler, an added earring or a candle that was not in
the plate. The scene sheet puts the master next to every shot for exactly this reason: look at it, and reject takes
in `review record` (a rejected take is never reused).

## Thresholds (cfg.T, override per film in bible.json "thresholds")
stills 0.58, takes 0.55 close-up / 0.50 medium or action on the 20th percentile, floor 0.40, margin 0.15 over every
other cast member, drift 0.14, 6 takes per shot. A lowered `id_min` needs a `why` in the scene file.
Measured on the first scene: talking 0.60, frozen bloody smile 0.48, gasp 0.53, scream lunge 0.44.

## Directing lessons from the first scene (17 takes for 5 shots, 12 rejected)
* "Her smile slowly widens into a grin" made LTX play a happy laugh and the face drifted (0.40-0.44, blocked after
  6 takes). "Her faint closed-lip smile stays frozen, lips closed, almost no movement" passed first take and is scarier.
* Action words stack up into chaos: "jerks backward, stumbling, light swings wildly, camera jolts" warped the face and
  changed the room. "Flinches hard and takes one quick step backward ... The camera stays locked" worked.
* "The flashlight beam flaring across her face" put a lens flare over the face for the whole shot.
* Lunge: 33 frames, `still` = `frame:<prev>:last`, `end_still` = scream close-up, prompt of two plain sentences, camera
  locked. 49 frames with a busy prompt melted the face mid-move.
* Use `"use": [in, out]` to keep only the good window of a take; QC, the edit and `frame:<shot>:last` all follow it.
* Never start a second `consistency.takes` run while one is alive (`pgrep -f consistency.takes`); they share take files.
* Launch long runs with nohup. A background tool call is killed after 10 minutes.

## Scares and action
`"kind": "scare"` with `still` = `frame:<previous shot>:last` and `end_still` = the lunge end frame makes LTX
interpolate real motion. It must pass the motion check (mean and peak frame difference); a zoom on a still cannot.


## Long unbroken shots (chained takes): lessons from 16 Nov 2026
- Chain everything: each shot's still is `frame:<previous>:last` with `use_ref_as_is`. A bridge that ends on a still and
  a next shot that starts FROM that still is a match cut, not a continuous shot: detail and tone differ across it.
- The runner tunes each chained start frame for detail (`handoff`), the edit carries brightness, tone and speed across
  (`joinfix`). Never pre-lift brightness on the start frame.
- A shot pinned to an end frame snaps to it in its last frames. If the next shot is chained to it, its usable part stops
  9 frames early automatically. Add `"snap": false` to the shot only after measuring that its last 8 frames are level.
- An end frame at strength 0.6 on a held close-up or a talk shot keeps framing and identity from drifting
  (identity 0.56 with it, 0.48 without).
- A scare that starts from a close-up: the lunge is over in 5 frames. Growth is measured from frame 0, and its first
  frames are not judged for the hand-off.
- Name the things that must stay put in a move prompt ("the small fire keeps burning in the clay stove, the plate of
  meat stays on the floor"). Without that the fire went out for two seconds while she stood up.
- After `assemble`, read the join audit (`watch final`). A continuous take is done when it is clean AND you have looked
  at the frames around each join.
- Places: `docs/SETS.md`. Check a take against its room with `watch room` before the review.

## Layout control (installed 16 Nov 2026): read docs/LAYOUT.md
Put `"control": "<grey clip>"` on a shot and the take follows that clip's camera and movement frame by frame, while the
start still sets the look. Use a Blender blockout for true room geometry and camera paths; use footage with
`"control_from": "footage"` to copy a performance onto another character. The start still must be a checked scene still
showing the blockout's first-frame view. QC adds a layout check (movement match, fail under 0.35).

## Presence and sound (17 Nov 2026)
A take can pass identity and still be wrong: a person twice, a grey mannequin left in, a head that pops in, a look
change after frame 0, clipped or missing sound. Read `docs/PRESENCE_AND_SOUND.md`. These now fail the take or still
on their own; do not work round them. The usual causes and fixes:
- "N people ... but the shot has M": the shot pins one person with too many pictures (start + middle + end). Keep the
  start and one more; give the path to the layout clip.
- "the grey mannequin was not painted": rebuild the still (another attempt); never `paste_only` a still that has a
  grey dummy or door in it.
- "changes look right after the first frame": the start picture and the plate disagree about the light (a day plate
  under a night shot, a still made before a plate was regraded). Rebuild the still on the right variant.
- "a pop at the start" / "size wanders": the start picture and the layout clip disagree; make the still from the
  blocking (`recipe: blocking`) so frame 0 of both is the same layout.
- Sound: the edit levels every clip and fills silence; a clipped take must be re-shot.
