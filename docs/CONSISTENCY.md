# Consistency and QC (character bible, hard-fail takes, scene review)

Built after the first cut of *Munh Dikhai* came out with faces, costumes, props and rooms changing from shot to shot.
No model or LoRA is trained anywhere in this layer: identity is carried by locked reference images and measured with
an ArcFace gallery.

## What was wrong, and what replaces it

| Old pipeline | Now (`src/consistency`) |
|---|---|
| 51 of 91 stills were fresh text-to-image, so each scene got a new face | **Character bible**: every character, costume, prop and location has locked masters; every scene still is an **edit** of them. `stills.py` has no text-to-image path at all |
| Identity was compared with the shot's own start still | Identity is compared with the **master gallery** (seed portrait + verified views + costumes) |
| Thresholds 0.4 / 0.5 against the shot's own still | Against the master: 0.55 close-up, 0.50 medium or action beat (20th percentile), no frame under 0.40, must beat every other cast member by 0.15, no drift inside the take. Stills 0.58 |
| No anatomy, prop or location checks | Hands (MediaPipe): extra hands fail, malformed or melting hands are flagged. Costume and location colour signatures. Place-jump check inside each take |
| All takes failed? the best failed take was used. 2-3 takes | **Hard fail**: 6 takes, a failed take is never linked, the shot is blocked and written to `qc/flags.json` for a person |
| Nothing looked at whole scenes | **Scene contact sheet** with masters on top, every shot in order, zoomed faces and hands. `review.py gate` must be open before `assemble.py` will cut anything |
| Jump scares were a 0.75 s zoom on a still | Scares and action beats are real LTX motion between a start frame and an end keyframe, and must pass a motion check (a still cannot pass) |

## Folder layout in a film project

```
bible/bible.json            authored: characters (seed portrait, look, costumes), props, locations (plate + variants)
bible/masters/...           built: views, costume masters, location variants, prop masters
bible/sheets/<CHAR>.jpg     one reference sheet per character, LOCATIONS.jpg
bible/bible.lock.json       sha256 of every master; scene work refuses to run if a master changes after the lock
scenes/<SCENE>.json         authored: stills (refs + prompt + who must be in frame) and shots
scenes/<SCENE>/stills|clips|qc|sheets|final   built
```

## Commands (run from `src/` with the avatar venv python)

```
python -m consistency.bible   <film> build            # views, costumes, locations, props, gallery, sheets
python -m consistency.bible   <film> lock --by NAME   # after looking at bible/sheets
python -m consistency.bible   <film> approve --by NAME  # a person signs the bible off (needed for --final edits)
python -m consistency.stills  <film> <SCENE>          # scene stills as edits of masters, each checked
python -m consistency.takes   <film> <SCENE>          # LTX takes, QC, hard fail
python -m consistency.review  <film> <SCENE> sheet    # scene sheet + per-shot sheets
python -m consistency.review  <film> <SCENE> record --by NAME --verdicts verdicts.json
python -m consistency.review  <film> <SCENE> gate     # exit 0 only when every shot may be used
python -m consistency.assemble <film> <SCENE>         # edits only if the gate is open
python -m consistency.audit   <film>                  # re-check an old-format film's shipped takes with the new QC
```

## Rules the code enforces

1. A still needs `refs`. Refs may only be bible masters (`char:MEERA/night`, `loc:KITCHEN/night`, `prop:NECKLACE`),
   a checked still of the same scene (`still:NAME`) or a frame of an accepted take (`frame:T03:last`).
2. A still is used only if it passed identity, face-count and hand checks, and its file hash still matches.
3. A take is linked as `clips/<shot>.mp4` only if it passed every automatic check. Otherwise nothing is linked.
4. Flags (things the machine is unsure about) do not reject a take, but the reviewer must confirm all six checks
   (identity, hands, costume, props, location, motion) for exactly that take before the gate opens.
5. A take rejected in review is never reused; the runner renders new seeds.
6. `heavy.py` adds a machine-wide lock on top of `heavy_guard.sh`, so two scripts cannot start GPU jobs in the same second.

## What the first test scene measured (Munh Dikhai, KITCHEN_NIGHT, 16 Nov 2026)

* Cast look-alike ceiling (how similar two different characters score): 0.34. Old stills scored 0.2-0.5 against the masters.
* Stills built with `compose`: 0.60-0.66 against the masters (raw cut-out on the plate 0.78-0.93).
* Takes: talking close-up 0.60, frozen bloody smile 0.48, gasp and flinch 0.53, scream lunge 0.44.
* 5 shots took 17 takes: 12 were rejected automatically (third hand, face drifting into a grin, warped face in a
  flinch, face smeared in a lunge, a light flare over the face). One shot was blocked outright after 6 takes and had
  to be re-directed (frozen smile instead of a widening grin) before any take passed.
* Re-checking the old film's 87 shipped takes with `audit.py`: see the numbers in the film's `qa/audit_new_qc.json`.

## Shot fields worth knowing

* `"use": [in, out]` seconds: only this window of the take is judged, cut in, and used for `frame:<shot>:last`.
* `"id_min"` with `"why"`: lower the identity bar for one shot (blood makeup, a scream). Printed on the sheet.
* `"hands": {"expected": true, "count": 2, "max": 2}` for hand close-ups. The landmark model only reports hands it can
  fit, so a three-handed close-up reads as "found 1, needs 2"; that is a flag for the reviewer.
* `"kind": "action"` and `"scare"` are sampled every other frame, skip motion-blurred frames for identity, fail when
  the face breaks up mid-move, and must pass the motion check. A scare with an `end_still` must also grow the face.
* Take files carry a hash of the prompt and start/end frames: change the prompt and the old takes are never reused.

## Honest limits

* The edit model (Mage-Flow Edit Turbo) has no seed. Candidates are made by varying size and wording.
* Hand checks find missing, extra and melting hands. They do not prove a hand is perfect; the scene sheet shows zoomed
  crops for the reviewer.
* Costume and location signatures are colour statistics. They catch gross jumps and flag borderline cases; fine prop
  continuity (is the necklace there?) is checked by the reviewer against the `must_see` list printed on the sheet.
* A lowered identity threshold (`id_min`) needs a written `why` in the scene file and is shown on the sheet.
