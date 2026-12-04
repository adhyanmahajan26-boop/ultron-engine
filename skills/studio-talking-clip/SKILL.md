---
name: studio-talking-clip
description: Make a talking-head clip of a real person from one still with LTX-2.5 (i2v speech + voice conversion, or audio-driven a2v), pick the still, scan seeds and the audio advance with SyncNet, and gate identity, eyes and words. Use for on-camera lines in reels and ads, client talking clips, or when lips must match a voice.
---

# Talking clip from one still (measured Nov 2026, M3 Ultra 96 GB)

Read `skills/studio-ltx-video/SKILL.md` for the runner and pack. This skill is the recipe that scored best, the numbers behind it, and the checks a take must pass. Quality checks are collected in `docs/QUALITY_CHECKS.md`.

## Which route
| Route | When | Sync (SyncNet conf, offset 0) | Time, 5 s | Voice |
|---|---|---|---|---|
| **LTX i2v, words in the prompt, then voice conversion** (default) | The words can be re-voiced | 6.5 (5 s), 8.0-8.2 (10 s, best seed) | ~135 s per seed | LTX delivery, the person's timbre via Chatterbox VC |
| LTX a2v (audio-driven) | Must keep the real recording | ~3.9 good seed, ~1.8 bad seed | ~5.5 min | The real recording |
| LatentSync on real footage (`lipsync-backends` branch) | There is source video of the person | 8.1 | - | The real recording |

i2v + VC beats a2v on sync because LTX makes the mouth and its own voice together, so they are locked; VC then swaps only the timbre and keeps timing. a2v has to make a mouth follow a recording that already exists, and does it loosely.

## 1. The still
- `python3 src/tools/pick_still.py source.mp4` ranks frames (frontal pose, closed lips, sharp face). Then look: the top three frames on C0656 all had clasped hands. Hands, mics and props in the first frame are carried into the clip (a lav mic stays as a static prop, which is fine).
- Scale to the LTX size with Lanczos, same aspect, no crop (1080x1920 to 576x1024).
- No real person's face without their consent; a client's own face is fine for their own clip.

## 2. The take (i2v + VC)
- Words: Whisper the source voice (`src/tools/asr_words.py`) and keep the exact words. Budget ~2.4 words/s English, ~2.7 Hindi, but a brisk speaker at ~3.1 words/s (31 words in 10 s) worked with "at a brisk natural conversational pace".
- Prompt: describe the **actual still** (clothes, background), never a generic room. Then the calm words: "speaks calmly in a steady, relaxed, composed manner, subtle restrained facial expressions, head almost still, natural blinks, eyes open and looking into the lens, static camera". Add the accent if there is one ("with an Indian accent").
- Run 2-3 seeds through the queue: `src/tools/ltx_take.sh OUT NAME prompt.txt still.png SEED 576 1024 121` (241 frames for 10 s; 10 s peaks at 69-78 GB system memory, so close other apps).
- Voice: `voiceconvert.py ltx_voice.wav REF.wav vc.wav`. The best reference is **the person's own voice from the same recording** (held-out similarity 0.83 vs 0.67 for an older studio reference). Use ~8 s of reference: the full 10 s once made a word come out wrong ("own beta").
- Loudness: linear gain to about -14 LUFS with a 0.89 limiter. Do not run single-pass loudnorm on a 5 s clip; it pumps.

## 3. The advance: measure it, do not assume it
`python3 src/tools/sync_scan.py raw.mp4 vc.wav scan/ --shifts -0.04,0,0.04,0.08,0.16,0.29` writes 25 fps copies per shift and scores each with SyncNet. Take the shift where the offset is 0; the final mux is 24 fps with that shift.
- On every C0656 take (i2v and a2v, 5 s and 10 s) offset 0 was at **+0.04 to +0.08 s**. The old "+0.29 s" rule was 5-6 frames late. Fallback without SyncNet: +0.08 s.
- Give the audio at least 0.3 s of lead-in, cut in a real pause, so an advance never trims a word.
- The mouth-vs-loudness lag metric reads -240 ms on a2v because LTX opens the mouth on breaths before words. Trust SyncNet over it.

## 4. Gate (every take; reject, never rescue)
- SyncNet conf at the chosen shift: **>= 6 for i2v+VC, >= 3 for a2v**, offset 0. Below that, next seed.
- Identity (`src/tools/id_check.py still.png clip.mp4 source.mp4`): mean >= 0.80 vs the still, p10 >= 0.75, no frame far below (seed 42's min 0.62 was an eyes-shut frame).
- Eyes and mouth by eye on a face sheet (one crop every 0.48 s): reject held-shut eyes (seed 23: 13 % of frames), half-closed eyes, big "O" pouts, squints, over-animated brows. Every seed has some rounded mouths on "o/oo" sounds; pick the one with fewest real pouts.
- Words: Whisper the final. LTX can drop or change a word (seed 7 dropped a leading "and"). VC can blur onsets ("closed giants" became "pure giants"): for longer voice-over use a Fish S2 clone with the same reference instead of VC.
- Seed variance is large: same prompt and still gave SyncNet 3.9 vs 1.8 on a2v. Always run at least two seeds.

## a2v notes (when the real recording must stay)
`ltx-2-mlx a2v --low-ram --model pack --audio clean.wav --image still.png --height 1024 --width 576 --frames 121 --frame-rate 24 --stage1-steps 12 --cfg-scale 1.0 --seed N`. `--frame-rate` is mandatory. ~5.5 min for 121 frames, ~45 GB system peak (22 GB over idle) with `--low-ram`. Output audio is the input re-encoded; replace it with the full-rate voice at mux.

## Delivery
Keep both the pick and the runner-up with their QA sheets. Report SyncNet, identity mean/p10 and the eye notes in one short table, and say plainly what is not the real voice.
