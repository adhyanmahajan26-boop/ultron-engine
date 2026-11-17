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
