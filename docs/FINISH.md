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
