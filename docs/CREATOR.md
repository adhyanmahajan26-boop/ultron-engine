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

Not built: pose-by-pose motion transfer (needs a control model that is not installed).
