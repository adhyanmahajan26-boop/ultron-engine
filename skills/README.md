# Skills: which one for which job

Plain Markdown lessons for Claude Code (install with `python3 ultron.py setup --install-skills`, which never overwrites a skill you already have). Every skill's checks are also collected in [docs/QUALITY_CHECKS.md](../docs/QUALITY_CHECKS.md).

| Job | Skill | Main tools |
|---|---|---|
| A short film or series with recurring characters, sets and props | `studio-consistency-qc`, then `studio-stage`, `studio-scale`, `studio-cinema`, `studio-finish` | `src/consistency`, `src/cinema`, director MCP server |
| Put people into a real room or place at true size | `studio-stage`, `studio-scale` | `consistency.stage`, `consistency.scale` |
| Camera, lens, move, light and grade choices; 3D-angle reshoots | `studio-cinema` | `src/cinema` |
| Realism and face identity on an approved take | `studio-finish` | `consistency.finish` |
| A talking clip of a real person from one still | `studio-talking-clip` (recipe), `studio-ltx-video` (runner) | `pick_still.py`, `ltx_take.sh`, `sync_scan.py`, `id_check.py`, `voiceconvert.py` |
| Lip-sync onto real footage | `studio-face-lipsync-qa` (+ the `lipsync-backends` branch) | LatentSync, `sync_metric.py`, `facelock.py` |
| A cloned voice | `studio-voice-clone` | Fish S2, Chatterbox, `voicefit2.py` |
| Reels and shorts (talking head, captions, b-roll) | `reel`, `reel-engine` | HyperFrames, `src/creator` |
| A product ad or catalogue clip | `studio-product-ad` | `lockplate.py`, `partfix.py`, `facecrop.py`, `product_qa.py`, `tracked_crop_sheet.py`, `voice_unify.py` |
| Exact product geometry or a mechanism; many finishes from one model | `studio-blender-product` | `src/blender/render_frames.py` |
| 1080p/4K master, HD remake, best-of mix, client before/after | `studio-upscale-4k` | `upscale_seedvr2.sh`, `lockstill.py`, `pastecheck.py`, `sharpness.py`, `before_after.py` |
| Send files to the user, a client folder or another machine | `studio-delivery` | `deliver_split.sh`, `deliver_rejoin.sh` |
| Music, jingles, beds | `song` | ACE-Step |
| Images and edits | `image` | Qwen-Image, Mage-Flow, Qwen-Image-Edit |
| Quick video clips with sound | `video` | MiniMax-H3, LTX |
| A fight edit cut to music | `studio-anime-fight`, `studio-film-assembly` | `src/pipelines` |

Rules that apply to all of them: one heavy job at a time (`src/tools/heavy_guard.sh`), at least two seeds, a contact sheet of every take, never use a failed take, private delivery, and an honest list of what is not perfect.
