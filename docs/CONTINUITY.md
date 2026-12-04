# Continuity: invisible cuts, the cut judge, watchers and the director MCP server

Added on 16 Nov 2026 after the first test scene jumped from a woman crouching with her back to the camera straight to
her bloody close-up. Every shot had passed; the JOIN was wrong, and nothing looked at joins.

## How shots join without a visible cut

| Join | How it is made | In the edit |
|---|---|---|
| **continuous** | shot B's start still is `frame:A:last` | A is trimmed to that exact frame, B starts one frame in. Nothing repeats, nothing jumps |
| **bridge** | a shot with `"kind": "bridge"`: starts on `frame:A:last`, ends on `end_still` = the next set-up's first frame. LTX plays the move in between (she rises and turns; the camera pushes in) | the next shot joins it continuously; add the pair to `edit.match_cuts` so the least different frames are used |
| **match** | similar frames on both sides | the last / first half second of both takes is searched for the least different pair, preferring frames in motion; `edit.morph: {"A>B": 4}` adds flow-warped in-betweens |
| **cut** | a real change of set-up | plain cut |

A bridge is judged by whether it **arrives**: its last frame must be within `arrival` (9.0) of the still it ends on.
Measured on the kitchen scene: chained joins differ by 2.2 and 3.0 against 1.4 of ordinary motion, the bridge into the
close-up by 1.2. For one long unbroken shot, chain takes; each take is at most 10 s (241 frames).

## The cut judge (`consistency/cuts.py`, `python -m consistency.cuts <film> <SCENE> judge`)

| Verdict | Type | Rule |
|---|---|---|
| ok | continuous | B starts on A's last frame, or A ends on the still B starts from |
| ok | character cut | B shows different people than A |
| ok | big cut | same people, angle changes by 30 degrees or more OR size by two steps or more, and the state carries across |
| bad | jump cut | same people, about the same framing, not continuous (a head-spin). Fix: `chain_shot` |
| bad | skipped action | A's end state is not B's start state, or a back view turns into a face with nothing between. Fix: `add_bridge` |
| bad | contact cut | the characters are in physical contact and the join is not continuous. Fix: `chain_shot`; cut only once they separate |
| check | undeclared cut | same people on both sides and nothing declared: add `state_in` / `state_out`, `shot_size`, `angle` |

It runs from the scene file alone, so joins are fixed BEFORE anything is rendered, and it uses the measured report
(`qc/cuts.json`) once takes exist. Shot fields it reads: `setup`, `shot_size`, `angle`, `state_in`, `state_out`,
`contact`, `separated_at_end`. A scene can carry several edits (`"edits": {"one_take": {...}}`); every join of every
edit is judged, and `assemble --edit one_take` cuts that version.

The review now has seven required checks (continuity is the seventh), the scene sheet shows a strip for every join,
and a warned join needs a written `cut_ok` answer on the shot it leads into before the gate opens.

## Watchers (`consistency/watch.py`)

`python -m consistency.watch bible|scene|shot|joins|frame|films ...` prints one `JSON:` line with the same keys every
time: `ok`, `summary`, `problems`, `next_actions`, `look_at` (images worth opening) plus the details. Numbers are
ArcFace similarities against the master gallery. `frame` checks ANY image or clip against the bible. Faces narrower
than 90 px or turned past a three-quarter view are not measured (a correct wide shot read 0.2); they are reported as
"checked by eye" instead of producing a false fail.

## The director MCP server (`src/director/server.py`, registered as `ultron-director`)

AI-first: `guide` returns the map, the order of work, the rules and the tool list. Watchers: `films`, `watch_bible`,
`watch_scene`, `watch_shot`, `watch_joins`, `watch_frame`. Authoring: `read_bible`, `read_scene`, `write_scene`,
`scene_template`. Making: `build_bible`, `lock_bible`, `build_stills`, `render_takes`, `review_sheet`, `record_review`,
`gate`, `assemble`. Continuity: `judge_cuts`, `add_bridge`, `chain_shot`. Film language: `cinema_options`,
`cinema_brief`, `angle_reshoot`. Creator: `beat_reel`, `add_captions`, `thumbnail`, `carousel`, `ad_variations`,
`dub_transcribe`, `dub_render`, `enhance`, `restyle`. Long work runs in the background: `job_status`, `jobs`.
Registered with `claude mcp add --scope user ultron-director -- uv run --script <engine>/src/director/server.py`
(remove with `claude mcp remove ultron-director`).

## Studio web UI (port 8790)

Redesigned on 16 Nov 2026: sidebar (Image, Edit, Video, Cinema, Song, Director, Creator tools), a Director page that
shows the watcher reports (bible sheets, shots with identity bars, joins coloured by verdict, takes tried, cuts) and
starts the same background jobs, and a Creator tools page. The previous page is at `/classic`. Files replaced are
backed up as `*.bak-2026-11-16-before-cinema` and `*.bak-2026-11-16-before-redesign` in `~/ai/content-studio/web`.


## Invisible joins: what a chained join still gets wrong, and what fixes each part

Chaining (shot B starts on a frame of shot A) puts the same picture on both sides of a join. On 16 Nov 2026 a person
still saw the join in the kitchen scene. Measured causes, and the fix for each:

| What gave the join away | Measured | Fixed where |
|---|---|---|
| The edit dropped a frame and repeated the next one | `-ss 0.042` skipped frame 1; the encoder filled the hole | `assemble.py` counts whole frames (no seconds), and checks every segment's frame count |
| B is softer than A | B's frames held 70% of A's fine detail | `handoff.py`: the start frame is sharpened before the model sees it (start x1.35); take QC measures frames 4-7 of B against A's last frames and `takes.py` re-tunes and re-renders the same seed until it is within 0.84-1.18 |
| B's first frames are darker, then B settles at its own level | frames 1-3 dip 3-10% | `joinfix.py` in the edit: a gain per frame for the first 7 frames easing into one gain for the take |
| Region by region B sits lighter or darker than A | a one-frame pulse of about 1.5 grey levels | `joinfix.py`: the blurred difference at the join is added back and faded out over 12 frames |
| B moves at full speed from frame 1 while A ended still | 0.3 against 4.5 per frame | `joinfix.py`: B's first frames are played slowed (flow-interpolated) and brought up to speed over 14 frames; the shot gets about 6 frames longer. Not applied to talk shots (lip-sync) or fast beats |
| A take pinned to an end frame snaps to it over its last frames | brightness 17.5 to 12 in 3 frames | `scene.py`: such a shot's usable part stops 9 frames early when the next shot is chained to it (`"snap": false` on the shot opts out after checking) |
| The sound switched | separate room tone per take, 4 ms fades | `assemble.py`: 0.24 s equal-power crossfade on mirrored tails, room-tone level carried across |

Do NOT lift the start frame's brightness to cure the dip. It was tried (x1.04 to x1.17): the first frames then match on
average, and the rest of the take is that much too bright.

The check that would have caught it: `python -m consistency.cuts <film> <SCENE> final <tag>` (also `watch final`, MCP
`watch_final`, and it runs at the end of every `assemble`). It reads the finished file and reports, per join: repeated
frames, the change at the join against the changes around it, detail, brightness, colour and sound level before and
after, each compared with what the shots do on their own. `assemble --final` refuses to deliver a file that fails it.

The gate now covers one edit at a time: `review gate --edit one_take`, `assemble --edit one_take --tag one_take`.
