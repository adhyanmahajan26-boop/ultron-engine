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

## Characters with no readable face: ghosts, veils, masks, animals (18 Nov 2026)

Everything above assumes a human face the face network (InsightFace / ArcFace) can read. A film also has characters
without one. Declare them in `bible/bible.json`:

```
"GHOST": {"face": false, "hidden": "her long wet black hair hangs straight down over her whole face; no part of her face can be seen",
          "who": "the woman in white", "pos": "her", "subj": "she", ...}                         never readable (hair over the face, a mask always worn)
"MEERA": {..., "costumes": {"bride": {"face": false, "hidden": "...", ...}, "plain": {...}}}    hidden in that costume only (a veil down, a helmet on)
"DOG":   {"kind": "animal", "seed_view": "side", "who": "the dog", "pos": "its", "subj": "it", "keep": "...",
          "costumes": {"coat": {"seed": true, "desc": "a short golden-brown coat with a white chest patch"}}}
```

A **person** whose face is hidden must say what hides it, in `"hidden"` (on the costume when only that costume hides
it), written as a statement. Without it the bible refuses to build or stage them and says what to write. A hidden
face must stay hidden and be said: round 3 (18 Nov 2026) the GHOST's seed had her hair over the whole face, and her
key, all her front bodies and her staged still showed the full face, because the generic key prompt said "Keep the
person exactly the same: same face, ..." and nothing looked. Now:

* Every edit prompt for that person in that costume carries the `hidden` words as a sentence of their own: the
  costume master (after the clothes), the key (her own `keep` text in place of the generic "same face, hair, ..."
  sentence, then the hidden sentence, then the backdrop words), the front body (after the clothes; the back needs
  none) and the stage prompt (after the facing). Characters with a face, and animals, get the prompts they had.
* And it is checked, the one place the face network still runs for such a person: a face found on a master candidate
  (detection at least 0.6, at least 2 percent of the picture's width) makes it not whole ("the face is showing"); a
  face on the figure in a staged cut (detection 0.6, at least 12 px) throws the try away ("her face is showing: it is
  hidden in this costume") and the next try is made as usual; a face found on that person's figure in a finished
  staged still fails the still with the same words (and such a person no longer allows "one extra face" as a back
  view does). When the face network cannot run, the master check is noted and the staged check is flagged for the eye.

`"kind"` is `"person"` (the default) or `"animal"`; an animal never has a readable face. `Bible.reads_face(cid,
costume)` and `Bible.kind(cid)` answer it for the code. A character or costume that says nothing new is built and
checked exactly as before.

What is built for them:

* **No face at all** (`"face": false` on the character, or an animal): the seed needs no face; the head-and-shoulders
  views are not made (they only feed the face gallery); the character is not in `gallery.npz`, so it has no look-alike
  score. Its costume masters, cut-out sources (keys) and full-length bodies are the same edits as for anyone. A number
  may only judge like against like (18 Nov 2026), so:
  * **BY EYE**: the costume master (edited from the seed into its clothes: a costume change is a change by design)
    and the FRONT body (edited from the waist-up key, see the measurements below). The first three candidates are
    made, the first whole one is kept (a figure found against the backdrop, not cut off; for a person the
    full-length shape check of the front body) and the others stay on disk (`body_<costume>.cand<N>.png` for
    `accept-bodies ... --pick N`; `costume_<costume>.cand<N>.png` beside the master, swapped by hand). None whole is
    the failure. The state records `"judged": "by eye"` with the look distance for information only; the sheet says
    **BY EYE: look at it**. A person costume with `"face": false` that is not `"seed": true` is allowed and built by
    the edit, by eye; the log says so.
  * **BY LOOK**: the key against its costume master (both head and shoulders), and the BACK and SIDE bodies against
    the front body (full length against full length): the clothes signature of the stage recipe's clothes check
    (`stage.clothes_sig`: colour of the torso band and the legs band of the cut-out) of each candidate against that
    picture's. The nearest is kept; one within `costume_dist` (0.38) stops the search; over twice that (0.76) it
    fails. The state records `"judged": "by look"` with `"look_dist"` and `"bar"`; the sheet labels them **BY LOOK**.
  No face swap, no face score, the back view is not rejected for showing a face, and the front body's words leave out
  "neutral calm expression, mouth closed" (they ask the edit for a face). The key is cut out by colour
  (`cutout_full`), since the head-and-shoulders cut-out needs a face.
* **An animal** also gets a third full-length view, `side` (`body_<costume>_side.png`, standing side-on, facing the
  left of the picture, drawn on a landscape picture), because that is how an animal is mostly seen
  (`bible bodies DOG --view side`, `accept-bodies DOG --costume coat --pick N --view side`). With `"seed_view": "side"`
  (default `"front"`) the seed IS its side view: the side body is the seed cut out, no edit (`"judged": "seed"`), the
  front is edited from it and the back from the front. Round 3: six side edits made from the front all came back as
  close-ups of the chest and collar while the seed was a perfect side view. Its body prompts have no
  human words ("standing on all four legs, seen from the front ...", "It looks like this: <desc>"), it needs no
  `"legs"`, and its costume must be `"seed": true`: the seed picture is its look (the costume edit is a portrait
  prompt of a person and is refused for an animal).
* **A costume with `"face": false`** on a normal character: that costume's master, key and bodies are judged as above;
  the character keeps its gallery and face checks from its other costumes. A costume that was already in the gallery
  stays there (nothing that exists changes); one built new is not added.

What the checks do with them (everywhere a scene's cast is read, `Scene.face_of` turns such a character into
`{"face": false, "why": "no face"}`, treated like a back view):

* Stills and takes: no identity, no face size, no face-based clothes check, no same-face-twice check for them; each of
  these says so as a flag ending in "checked by eye". The count of people, the size of the whole figure against the
  layout (`scale.bodies`), the hands, the room and the motion are checked as for anyone. When no figure of them was
  measured either, the flag says their size is checked by eye.
* Hands: an animal adds no hands to the number allowed; a veiled or masked person adds two as before.
* `"turn"` (face-first) on a shot is refused when it names them: a face that cannot be read cannot be locked. The
  automatic turn list leaves them out.

What a person must check by eye: who it is (on the character sheet and on every still and take: nothing measured
it), and for a by-eye or by-look master that it is the right animal or person in the right look, whole, nothing cut off.
The look distance only says the colours of the clothes or coat stayed; it cannot tell two white saris apart.

Measured on the real accepted masters of Flat 1104 and munh (18 Nov 2026): the look distance of a key (head and
shoulders) against its own accepted front body is 0.54 to 0.88 (KABIR day 0.88), and of one character's front body
against another's 0.73 to 0.97. The key's bands fall on the face and the chest, the body's on the chest and the legs,
so no number can judge the front body against its key: it is judged by eye (above). Front against back is 0.05 to
0.40: the back and side are judged by look against the front.

On the character sheet a full-length body tile shows the WHOLE picture, fitted inside the tile (round 3: the landscape
crop of a tall body showed a chest or a back, so what was marked "BY EYE: look at it" could not be looked at). The
head-and-shoulders tiles are as they were.

The ad-hoc tools that pick a character by its face do not recognise a character without a face: `watch.frame`
(`watch_frame`), `refsheet.py`, `creator/motion.py` and `cinema/angles.py`. Use them for characters with a face only.

## Honest limits

* The edit model (Mage-Flow Edit Turbo) has no seed. Candidates are made by varying size and wording.
* Hand checks find missing, extra and melting hands. They do not prove a hand is perfect; the scene sheet shows zoomed
  crops for the reviewer.
* Costume and location signatures are colour statistics. They catch gross jumps and flag borderline cases; fine prop
  continuity (is the necklace there?) is checked by the reviewer against the `must_see` list printed on the sheet.
* A lowered identity threshold (`id_min`) needs a written `why` in the scene file and is shown on the sheet.
