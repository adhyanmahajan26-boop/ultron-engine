# Models

Run `python3 ultron.py models` for the live table. Sizes are from our disks; `setup` asks the Hugging Face API for the real size before you confirm. Nothing downloads without a yes.

| key | what | source | notes |
|---|---|---|---|
| video_ltx | LTX-2.5 image-to-video + native speech | `mlx-community/ltx-2.5-mlx-ditq8` (transformer only) + `mlx-community/ltx-2.5-mlx-q8` (without transformers); runner github.com/xocialize/ltx-2-mlx | about 43 GB; peak RAM 52 GB (4 s), 85 GB (10 s); about 2 min per 4 s |
| video_h3 | MiniMax-H3 8-bit | `ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit` via mlx-serve | 70 GB; best action choreography in our tests; 13-20 min per 4 s |
| image_qwen | Qwen-Image 2.1 8-bit | `ddalcu/Qwen-Image-2.1-MLX-Serve-8bit` | 17.6 GB, about 22 GB resident |
| image_fast_edit | Mage-Flow Edit Turbo | `ddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit` | 9.7 GB, about 20 s per edit; weaker for two-reference composites |
| image_edit_qwen2511 | Qwen-Image-Edit 2511 8-bit via `mflux==0.22.0` | `mlx-community/qwen-image-edit-2511-8bit` | 5-8 min per edit, 39 GB peak; best at keeping identity |
| music_ace | ACE-Step 1.5 XL Turbo | `ddalcu/ACE-Step-1.5-XL-Turbo-MLX-Serve-8bit` | 5.4 GB |
| voice_fish | Fish Audio S2 Pro bf16 | `mlx-community/fish-audio-s2-pro-bf16` | research licence |
| voice_chatterbox | Chatterbox multilingual v3 + S3 tokenizer | `mlx-community/chatterbox-multilingual-v3`, `mlx-community/S3TokenizerV2` | MIT; used to turn LTX's native speech into a cloned voice |
| tts_qwen3 | Qwen3-TTS 1.7B | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` | |
| asr_whisper | Whisper large-v3-turbo | `mlx-community/whisper-large-v3-turbo` | |
| lipsync_latentsync | LatentSync 1.5 | `ByteDance/LatentSync-1.5` weights + an MLX port | the MLX port is not in this repo; optional |
| model3d_hunyuan | Hunyuan3D 2.1 | `ddalcu/Hunyuan3D-2.1-MLX-Serve-8bit` | optional |
| upscale_seedvr2 | SeedVR2 7B sharp fp16 (video restore / upscale) | ByteDance SeedVR2 via a community inference CLI, PyTorch MPS (not in the catalog yet; install by hand into `$ULTRON_SEEDVR2`) | 4K pass 48-92 min per 3-4 s vertical shot on the M3 Ultra; see `skills/studio-upscale-4k`. Check its licence before client use |
| blender | Blender 4.2+ (tested 5.1-5.3), Cycles on Metal, or the pip `bpy` module | blender.org | procedural product scenes, `src/blender/render_frames.py`; see `skills/studio-blender-product` |

Models we tried and dropped (so you do not repeat it): LongCat (quality and speed), Wan 2.2 and InfiniteTalk (replaced by LTX), a 4-bit H3 (lower quality), LatentSync 1.6 (we kept 1.5). LTX audio-to-video mode hallucinated props in 4 of 5 tests, so we use native speech plus voice conversion.

## Choosing models

What the film engine (`src/consistency`) may use is one table, `MODELS` in `src/consistency/cfg.py`, by short name:

| kind | name | model | for |
|---|---|---|---|
| edit | `mage` (default) | `ddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit` | every picture edit of a film: masters, set views, scene stills, staged people, replated rooms |
| t2i | `qwen` (default) | `ddalcu/Qwen-Image-2.1-MLX-Serve-8bit` | text to image: a location plate or a character's seed portrait, when there is nothing to edit yet |
| t2i | `krea` | `ddalcu/Krea-2-Turbo-MLX-Serve-mixed-4-8` | text to image (faster). Not an edit model: whether it takes reference pictures is not known yet |
| video | `ltx` (default) | the `ltx-2-mlx` command line (`cfg.LTX_RUNNER`) | takes, with layout control clips (`control`), middle `keyframes`, end frames |
| video | `h3` | `ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit` in mlx-serve | takes from a first frame (the start still) and an optional last frame (`end_still`), with sound; no control clips, no keyframes |

A film chooses in `bible/bible.json` (every key may be left out; nothing chosen = the defaults, and then every request, command line and take name is what it was before the table existed):

```json
"models": {"edit": "mage", "t2i": "qwen", "video": "ltx"}
```

A shot may choose its own video model with `"video_model": "h3"` (not `"model"`: a shot's `"turn"` block already has one, for the face swap). An unknown name is an error that lists the known ones; `h3` on a shot with `control` or `keyframes` is refused before anything is rendered.

- Edits: the film's choice is resolved once by its `Bible` (`bible.edit_model`) and passed to every edit. A scene still's json says `"edit_model"` only when it is not `mage`; a still drawn by one edit model is not current when the film asks for another, so it is drawn again (as-is, dim and paste-only stills are not drawn by the model and stay).
- Takes: an `h3` take's file name tag includes the model, so an LTX take of a shot is never taken for its H3 take. What H3 returns is kept in `clips/_raw/<take>.h3.mp4` (`.h3.json` says what was asked and what came back) and normalised to an LTX-shaped take: 1024x576, 24 fps, exactly the shot's frames (trimmed, or the last frame held), AAC 48 kHz stereo sound of the same length. H3 is asked for 896x512, the size content-studio has always run it at on this machine (`takes.H3_SIZE`). Hold, face-first, the checks and finish then read it as they read an LTX take. H3 runs under `heavy("h3")`: every other studio model is unloaded (H3 kept if it is loaded already), and the take starts only when 74 GB are available, counting H3's own resident memory (`bytes_resident` in /v1/models) when it is loaded; otherwise it waits at most 180 seconds for that memory (it once waited 23 minutes holding the machine-wide lock: this machine idles at 65 to 67 GB available, H3 needs 74), then fails saying how much is free, what holds the rest, and that on this machine H3 fits only with other apps closed. It is never started into swap.

Trying a model by hand (each command takes the heavy lock itself; run from `src`):

```bash
python -m consistency.imagegen generate "<prompt>" out.png [--size 1024x576] [--model qwen|krea] [--seed N]
python -m consistency.imagegen edit out.png "<prompt>" ref1.png [ref2.png ...] [--model mage] [--size 1024x576] [--seed N]
python tools/h3_take.py start.png "<prompt>" take.mp4 [--frames 73] [--end end.png] [--seed N]      # one H3 take through takes.render, no film needed
```

`edit --model` also accepts a text-to-image name or a full server id, only to test whether that model takes references; a film cannot choose it.
