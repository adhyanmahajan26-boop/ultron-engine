# Creator tools (`src/creator`)

All local, all runnable from `src/` with the avatar venv python, and all exposed through the `ultron-director` MCP
server and the Studio page's Creator tools.

| Tool | Command | Notes |
|---|---|---|
| Beat-synced reel | `python -m creator.reel out.mp4 --clips a.mp4 b.png ... --music song.wav [--aspect 9:16] [--seconds 20] [--shot 1.6] [--title T] [--captions pop]` | cuts every N beats on the strongest beat phase; photos get a slow push-in; -14 LUFS |
| Auto-captions | `python -m creator.captions in.mp4 out.mp4 [--lang hi] [--style pop\|karaoke\|clean]` | Whisper word timestamps; Hindi and English |
| Thumbnail / poster | `python -m creator.thumbs thumb out.png --image bg.png --title "THE *WORD*" [--size youtube\|poster\|...]` | type is set by code, so titles are never misspelt; Devanagari is shaped through libass because this Pillow has no HarfBuzz |
| Carousel | `python -m creator.thumbs carousel outdir --slides slides.json [--image cover.png]` | 1080 x 1350 |
| Ad variations | `python -m creator.ads product.png outdir [--scenes marble,festive,...] [--headline "..."] [--cta "..."] [--video]` | every variation is an EDIT of the product photo. Check that no label was invented (the splash scene added cap text in tests) |
| Dubbing | `python -m creator.dub video.mp4 outdir --from hi --to en` then again with `--translation segments.json [--voice clone] [--lipsync]` | Claude writes the translation; voice clone only on footage whose speaker agreed; LatentSync for lip-sync |
| Enhance | `python -m creator.enhance in.mp4 out.mp4 [--scale 2] [--fps 48]` | plain ffmpeg unless Real-ESRGAN / RIFE are installed; it sharpens and smooths, it invents no detail |
| Restyle | `python -m creator.restyle in.mp4 out.mp4 --style "..." --action "..."` | first and last frames restyled, LTX re-performs between them; not frame-accurate |

## Motion transfer (Genjutsu style)
**Since 16 Nov 2026 evening this runs on the layout-control model (see docs/LAYOUT.md): movement match 0.84, clothes
steady.** Pass `--first` with a checked scene still for a face that holds. The notes below describe the earlier
keyframe-only method (`--mode keyframes`).

`python -m creator.motion DRIVER.mp4 OUT.mp4 --action "what the performer does" (--film FILM --char MEERA/night | --face PORTRAIT.png) [--gap 24] [--seconds 5] [--background keep|"a new place"] [--audio driver|ltx]`
(MCP: `motion_transfer`.) The driving clip is sampled every `--gap` frames; in each sampled frame the performer is
replaced by the character (image edit, pose kept); LTX plays one shot through those keyframes. The report gives identity
against the character and how well the face path and overall movement follow the driver. Precision is about one second,
not frame by frame.
First test (16 Nov 2026, `videos/_creator_lab/motion/`): Arjun's 3-second flinch played by the priest. The head follows
the performer within 1.9% of the frame width at 0.93x size, movement match 0.44. Identity against the priest's master is
only 0.30 (0.40 is the bar for "the same person") and his clothes differ between keyframes (a saffron cloth appears
mid-move). So today this copies a performance, it does not yet hold a locked character. Two-reference image edits are
the weak link (they hold identity 0.3-0.5); `--repose` keeps clothes but loses the motion.
Frame-accurate control needs an LTX-2.5 control LoRA. On 16 Nov 2026 Lightricks publishes no pose or union control for
2.5 (only for 2.3, which does not match the installed 2.5 pack); the closest is
`Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render` (1.31 GB, gated: a Hugging Face account must accept the licence).
With that file on disk: `--control-lora PATH`.
What that model is (its card, read 16 Nov 2026): it turns a 3D viewport animation (a grey clay render or a blocky
playblast from Blender or Unreal, carrying the camera move and the objects) plus a styled first frame into a finished
shot that keeps the camera path and where objects sit. It is not a pose copier for a filmed performance. Its natural use
here is sets: block a house out once in Blender and every shot follows the real layout and camera. Control clip: 24 fps,
width and height divisible by 64 (1920x1088 known good), frames 8k+1. The gate needs the account holder's own click
("Agree and Access" shares their Hugging Face details).
