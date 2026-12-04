# Finish: realism and face identity on an approved take

`src/consistency/finish.py` (pipeline and checks), `src/consistency/facefix.py` (face swap and second scorer, written by
the "Test LTX add-ons" thread on 17 Nov 2026, adopted unchanged apart from one mux fix).

```
render -> approve (identity vs master, hands, motion, ...) -> finish (refine and / or facefix) -> finish checks -> review -> edit
                 a failed take is never finished                 a failed finish is never used: the take stays
```

Steps
- `refine`: Lightricks Refine Details IC-LoRA with the take as its reference. `mode: redraw` is the runner's two-stage
  path (strong, re-draws faces, needs `facefix`, not on chained shots); `mode: single` is one full-size pass with the
  take's first frame pinned (keeps faces, adds little). `prompt: look` uses only rendering words, as the add-on's card
  requires; `prompt: story` adds the shot prompt (the 17 Nov test). The take's own sound is put back.
- `facefix`: every face is matched to the shot's characters (tracked from frame to frame), aligned, and replaced by the
  character's master identity (`model: hyperswap | inswapper`); `detail` 0..1 lays the clip's own fine detail back
  (in frame space, everything finer than face width / `detail_scale`, default 40).
  CPU / CoreML, about 35 s for 97 frames.

Checks (`finish.check`), all against the UNFINISHED take as well as the master
| Check | Passes when | Threshold key |
|---|---|---|
| take checks | the finished clip passes `qc_take` like any take | - |
| identity | not more than 0.05 below the take, against the master | `finish_id_drop` |
| second scorer | glintr100 (another network) agrees: not more than 0.05 below the take | `finish_id_drop` |
| position | face centre within 2% of the frame width (90th percentile) | `drift_pos` |
| size | face width 0.9-1.1 of the take | `drift_size` |
| shape | five landmarks, normalised to the face box, within 0.035 | `drift_shape` |
| mouth | for the shot's speaker: mouth-patch movement correlates 0.5+ with the take (lip-sync). For silent characters a mismatch is a note, not a failure | `drift_mouth` |
| lost | face found in 90%+ of the frames where the take has it | `drift_lost` |
| detail | reported; softer than the take is a note for the eye | - |

Records: `qc/<shot>.json` gets `"finished": {clip, sha, steps, opts, ok, checks}`. When `ok`, `Scene.accepted()` returns
the finished clip (with `raw_take` / `raw_sha` kept), so the review gate, `assemble`, `frame:<shot>:last` and the join
checks all use it. With `--variant NAME` nothing is recorded: the clip is written beside the take for comparison.

Usage, findings so far and rules: `skills/studio-finish/SKILL.md`.

## Was the picture or the face resized? (added 17 Nov 2026)
Two more numbers in every finish report, because a redraw can change size without moving the face box:
- `frame`: the whole finished picture matched against the take. `scale` must stay within 0.985 to 1.015 and `shift`
  under 1.2% of the frame width, otherwise the finish zoomed or moved the shot (it would jump in the edit).
- `drift.<CHAR>.face_x`: how large the face itself is redrawn (eye distance and eye-to-mouth length against the take;
  `face_x_far` is the worst stretch). Fails outside 0.95 to 1.05; beyond 2.5% it is a note to compare the head by eye.
Measured on Flat 1104 E03: the refine does not zoom the picture (x0.997) but redraws Kabir's face about 1.5% larger,
up to 3% in places; with a brighter face and a wider beard that reads as a bigger head.

## Do the lights stay lit? (added 17 Nov 2026)
`lights` in every finish report: each bright patch of the take (a torch, a lamp, a screen, a window) is looked up at
the same place in the finished clip. `dimmed` is the share of the lit area that lost its brightness; above 50% the
finish fails ("a light in the take went dark"), above 20% it is a note. `luma_x` is the whole picture's brightness
against the take and must stay within 0.88 to 1.14 or the shot would jump in the edit.
Measured on Flat 1104 E03 (Kabir holds a phone torch): the look prompt puts the torch out in every variant (kept 0.65,
100% dimmed); the story prompt keeps it (0.98); the face swap alone does not touch it (1.00). The look prompt names
only texture, so the model is free to redraw a light as a dark object. Two ways out: the story prompt, or the new
`keep` option (`--keep "the phone torch glows bright white"`, or `"finish_opts": {"keep": "..."}` on the shot), which
adds those words to the look prompt. `keep` is untested on a render as of this note.

## A face that only appears during the shot: "turn" (added 17 Nov 2026)

"Approve first, finish second" cannot work for a shot in which someone turns from a back view to the camera. The
start picture has no face, so the video model invents one (0.13 against the master on Flat 1104 A05R), no take ever
passes identity, and the finish step never gets to run. For these shots only, the order is turned round:

```json
{"id": "A05R", "turn": true, "...": "..."}        also: "turn": ["ISHAAN"], or {"chars": [...], "detail": 0.8}
```
(`"facefix_before_qc": true` means the same.) After a candidate renders, the master face is swapped onto it
(detail 0.8; which swap, see "18 Nov 2026: which swap" below), the raw render moves to `clips/_raw/<take>.mp4`, and the fixed clip takes the take's place, so
the checks, a shot chained to it and the edit all read the fixed clip. Then it must pass:
- every normal take check, at the NORMAL identity bar (take `id_min` off the shot: a lowered bar is ignored here);
- a second, independent face network (glintr100) on the frames where the face is turned to the camera, at the same
  bar. The swap is built on the same kind of network as the main identity check, which alone would be marking its
  own homework;
- the same performance as the raw take: faces where they were, the size they were, and the speaker's mouth moving
  as it did.
A face the main check cannot read because it is small (under 90 px: a child across a room is 50 to 75 px) no longer
fails a turn take when the second network has read it on eight or more frontal frames at the normal bar; the take is
flagged "identity read by the second scorer" for a person to look at.
With a layout clip on the shot, faces are matched to characters by WHERE the layout puts each person and how large
the face should be, not by likeness: an invented face looks like nobody, and a doll's face is a face too. On the
first test the swap went onto a doll with a human-looking face in a take whose boy was drawn twice the size; that
take failed anyway, and the size test now passes such a face over.
The finish step skips its own face swap on a take that was fixed this way. Measured on the four A05R takes that
existed: two wild renders still fail (as they should), one good take goes from failing to passing (main check 0.01
to 0.34 before, 0.51 to 0.67 after on frames it can read; second network 0.61 against a bar of 0.50).

## 18 Nov 2026: the face must go onto every frame that shows it (turn shots)

On A05R and E04R the master face went onto 2 to 57 of 121 frames. Cause: faces were matched to the layout by the
distance between the eyes, which halves when a head turns 60 degrees, so a turning face was "too small for this
person" and skipped. Now: face size is the larger of the eye distance and the eye-line-to-mouth-line distance (the
same on a frontal face, unchanged by a turn); a person the layout knows whose face is not where the layout says is
followed on from the frame it was last fixed on; and the record of a face-first take has `by_char` (frames fixed) and
`left_unfixed` (frames with a face that fits this person and got none). A take fails when a quarter or more of a
person's face frames were left unfixed. Face lock by place also works on takes that start from a staged still
(people held in place), with `"turn": true` on the shot.

## 18 Nov 2026: which swap is put on (turn shots and staged stills)

The face swap was always hyperswap (256 px) from the character's gallery mean. Measured on staged crops of V1_ARRIVAL
(gallery score / glintr100): the child ISHAAN (A02, 99 px) 0.45 / 0.54 that way, which fails the 0.50 bar, 0.73 /
0.72 from his front master view, 0.87 / 0.84 with inswapper (128 px) from the mean; NAINA (91 px) 0.70 / 0.69, 0.67 /
0.65, 0.77 / 0.80; KABIR (84 px) 0.80 / 0.81, 0.78 / 0.79, 0.86 / 0.88. No one recipe is best, so the candidates are
tried and the independent scorer (glintr100, a different network from the swap's) keeps the best: hyperswap from the
mean (the old swap; it keeps a tie and is used when nothing can score), hyperswap from the front master view, and
inswapper from both, the last two only for a face under 110 px wide in the final picture or frame (inswapper is a
128 px model and was judged soft on large faces).

A turn shot's "model" is now "auto" unless the shot names one. Before the swap the take is scanned once, faces matched
to characters exactly as the swap does; for each character up to three frames where their face is frontal and large
are swapped by every candidate and scored, and the best average is used for that character on the whole take (the
median face width of those frames sets the 110 px limit). A character never matched keeps hyperswap from the mean. The
record beside the raw (`.facefix.json`) keeps "model": "auto" and adds "lock": per character the model, the source,
each candidate's mean score ("probe") and the frames used. On the raw TURN_B take (NAINA turns to the camera, face
about 66 px): inswapper from the mean was chosen (probe 0.87 against 0.76 for the old swap), and on the frontal
frames the second scorer reads mean 0.86, p20 0.84, against 0.74 and 0.73 with the old swap. It is softer: the inner
face measures 78 on a Laplacian sharpness measure against 121 with hyperswap (the raw render: 123).

Follow-up the same day:
- an inswapper face is sharpened (unsharp mask 0.5 at its own 128 px) and its colour moved 0.7 of the way to the face
  it replaces (Lab means of the inner face). On TURN_B the inner face goes from 78 to 107 (hyperswap 121) and the
  second scorer from 0.861 / 0.844 to 0.866 / 0.853. On the four staged crops the scores move by 0.006 at most, and
  the inner face is 1.2 dE or less from the drawn one's colour (it was up to 2.2). A second swap by hyperswap on top
  of inswapper was tried for sharpness: it held identity but made the face softer still (72 on TURN_B), so it is not
  used. The drawing's rosy cheeks round a child's swapped face still show at the edge: a mean shift cannot remove that
- a face over 110 px that no hyperswap candidate holds at 0.50 on the independent scorer is tried with inswapper too,
  and the record says "inswapper above 110 px: no sharper candidate reached 0.50" when it wins (A01 ISHAAN at 200 px:
  0.47 at best with hyperswap, 0.85 with inswapper)
- the probe frames are spread over the take: the time a character is seen is cut into thirds, and the best frame of
  each third is taken (TURN_B: 59, 83, 91; before: 83, 82, 91)
- "model": "auto" works in the finish step's own face swap too (`finish_opts`)

## 19 Nov 2026: a face lock for every shot whose people face the camera

Talk shots on staged stills failed with "NAINA: face visible in only 0/20 sampled frames": faces 60 to 80 px wide are
under the main check's 90 px, so nothing measured them, while the video model redrew them (A02_s1141: the mother 0.53
against her master on frame 0, 0.05 to 0.37 from frame 8 on; the staged still had her at 0.77). So the turn machinery
(`face_first`, the best-of-candidates swap, the record beside the raw) now runs on these shots too.

```json
{"id": "A02", "facelock": true}      also ["NAINA"], {"chars": [...], "model": "auto", "detail": 0.0, "repair": 0.45}, or false
```
Without the key the lock is ON for a shot that starts on a staged still in which someone faces the camera (detail 0.0,
as the still's own face lock uses at this size); `"facelock": false` switches it off; `"turn"` keeps its own meaning
and gets everything below as well. Code: `takes.lock_spec`, `consistency/facelock.py`, `facefix._fix_clip(repair=)`.

After the swap (`facelock.repair`, recorded per person under "repair" in `clips/_raw/<take>.facefix.json`):
- **score**: every frame where the face shows is scored by the independent scorer (glintr100). Frames turned to the
  camera (|yaw| 0.38 or less) and 40 px wide or more are "readable"; under 0.45 they are bad.
- **another swap for the whole take**: with 4 or more bad frames, every candidate is tried on three of them; one that
  holds 0.45 there and beats the lock's swap by 0.10 is put on the whole take as a trial and kept when it leaves fewer
  bad frames without a lower 20th percentile. One look over the take, not two faces taking turns: hyperswap kept the
  boy's own light face on B04_s1162 and dropped to 0.34 to 0.49 whenever his mouth opened wide (frames 47 to 59 and 104
  to 115); inswapper held 0.82 to 0.86 on the same frames.
- **mouth**: the speaker's mouth opening (gap between the inner lips from the 106-point landmarks, `2d106det`, over the
  face size) on the raw and the locked frames. The span (90th less 10th percentile) decides; the std reads kinder
  (B04_s1162 with inswapper: std 0.76, span 0.57, by eye the lips opened half as wide). Under 0.70 of the raw, the raw
  mouth (lips and 0.12 face size round them) is Poisson-blended back into the locked face. A speaker still under 0.70
  fails the take.
- **frame by frame**: a frame still bad is swapped again on its raw frame by every candidate (inswapper at any size)
  and by the lock's swap twice over; the best is kept when it reaches the bar or gains 0.05, eased over 2 frames each
  side. Still under: the face of the nearest good frame within 8, moved onto this frame's five landmarks (with the raw
  mouth for a speaker).

Matching faces to people changed too (`facefix.place_follow`): each person first keeps the face they had on their
last fixed frame (box overlap 0.3+, of the layout's size or 0.8 to 1.25 of that face), and only the rest are matched by
place. By place first, A02_s1141 handed the mother's face to the boy on frames 101 to 111 when he stepped out of his
layout spot and she leaned into it (his master face on her, his own face left as drawn); and a camera that pushes in
(B04, `"camera": "free"`) grew the face past twice the layout size, so the last 11 (s2162) and 29 (s1162) frames were
never locked: those raw frames were the "min 0.33" and the drift of -0.20.

Judging a small face: a face the main check cannot read (under 90 px) is judged on the LOCKED frames by the second
scorer at the main check's bars (20th percentile 0.50, lowest frame 0.38, 5th percentile from 20 samples on, drift
0.14), with "master face on N of M face frames" beside it, instead of failing "visible in only 0/20". Under 40 px it is
a flag for the eye. Large faces keep every bar they had. The scale check also runs again on free-camera shots: a shot
"camera" of "free" was read as a lens override and threw AttributeError on every take.

Measured on copies (`python -m consistency.facelock FILM SCENE TAKE` writes `clips/<take>.locked.mp4`, the raw copy in
`_raw/`, `<take>.locked.strip.jpg` and `.report.json`):

| take | before (QC) | after: identity | mouth (speaker, locked / raw span) | result |
|---|---|---|---|---|
| A02_s2141 | NAINA, ISHAAN 0/20 | NAINA p20 0.77 min 0.76 drift 0.01 (61 px); ISHAAN 0.78 / 0.77 / 0.05 (77 px); lock 121/121 each | NAINA 0.78 (inswapper, no blend needed) | pass |
| A02_s1141 | NAINA 0/20, ISHAAN 1/20, figure x0.80 | NAINA 0.79 / 0.79 / 0.02 (67 px); ISHAAN 0.75 / 0.69 / 0.11 (77 px); 121/121 | NAINA 0.84 | fails on the figure size only (x0.80 of the layout) |
| B03_s2155 | NAINA 0/20, last word cut | NAINA 0.86 / 0.86 / 0.00 (73 px); 121/121 | 0.81 | fails on the cut last word only |
| B04_s2162 | p20 0.82, min 0.33, drift 0.20 | p20 0.83, min 0.82, drift -0.01 (139 px) | 0.78 (hyperswap) | pass |
| B04_s1162 | p20 0.36, min 0.31, drift 0.33 | p20 0.75, min 0.70, drift -0.02; whole take moved to inswapper (bad frames 15 -> 0) | 0.57 swap only -> 0.94 raw mouth kept (second scorer min 0.79 -> 0.73 for it) | pass |

The frame-by-frame step was not needed on these five (the matching fix or the whole-take swap removed every bad
frame first). Run alone on B04_s1162 (whole-take swap off, `facelock.RECHOOSE = False`): its 15 bad frames went from
0.36 to 0.44 to 0.74 to 0.79 (inswapper on the raw frame, raw mouth kept), 12 neighbours eased, min 0.36 -> 0.47, p20
0.49 -> 0.70, nothing under 0.45; but the boy then changes look on those runs of frames, which is why the whole-take
swap is tried first. The carry from a good frame has not met a real take yet.
Not solved: an inswapper face on a large face is softer than hyperswap (the
18 Nov note), and the boy in B04_s1162 now looks like his master (darker, older brows) where the take had drawn a
lighter child: correct by the scorers, a change a person should look at. The A02_s1141 boy still grows larger late in
the take: that is the video model's size, failed by the scale check, not by identity.
