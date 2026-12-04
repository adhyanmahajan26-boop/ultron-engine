---
name: studio-upscale-4k
description: Restore and upscale finished video to 1080p or 4K with SeedVR2 7B on the Mac, build an HD first frame that keeps the source's product pixels, mix the best shot of each beat from several versions, and make client before/after comparisons. Use for a 4K master, an HD remake of a low-res clip, or a "best of" promo cut.
---

# Upscale, best-shots mix, before/after

## SeedVR2 (7B sharp, fp16, PyTorch MPS)
- Two passes: source to 1080 (`--resolution 1080 --max_resolution 1920`), then 1080 to 4K (`--resolution 2160 --max_resolution 3840 --temporal_overlap 4`). Batch 93 at 1080, 37 at 4K. `--color_correction lab --seed 7 --vae_encode_tiled --vae_decode_tiled`.
- `src/tools/upscale_seedvr2.sh IN OUT 2160 3840 37 --temporal_overlap 4`. Run it through `src/tools/heavy_run.sh`: the 4K pass took **48-92 min per 3-4 s vertical shot** on the M3 Ultra. Chain the shots and copy each finished one to its delivery folder as it lands, so a crash loses one shot, not the night.
- SeedVR2 output can be a few pixels off the target (2160x3810): scale to the exact size with Lanczos at assembly.
- What it does well: nozzles, digits, LEDs and edges came out 2-7x sharper than a plain resize. What it cannot do: tiny printed labels that are already smeared stay smeared. On a phone a 4K master looks the same as 1080p; say so to the client. It shows on a big screen or when zoomed.

## HD first frame that keeps the product (for remaking a clip at higher resolution)
- Upscale the real source frame with Lanczos as the base, generate an HD still with Qwen, then `src/tools/lockstill.py source.png qwen.png out.png dbg.jpg`: Qwen's fine detail is added **only where Qwen agrees with the source** in colour and layout (no invented LED, no changed icons).
- Check it with `src/tools/pastecheck.py source.png hd.png check.jpg`: SSIM after downscale, global shift (phase correlation), mean colour delta and the share of big-difference pixels, plus a heat map. Big-diff pixels should be a fraction of a percent and only where detail was added.

## Measure, do not eyeball, an A/B
- `src/tools/sharpness.py clip.mp4 x0,y0,x1,y1`: Laplacian sharpness and high-frequency flicker in a box. A version that gains sharpness but also boils (flicker up a lot) is inventing detail per frame: reject.
- `src/tools/product_qa.py` on each version: product regions must stay as stable as in the source.
- Look at 100 % crops of the same frame from every version in one sheet before choosing.

## Best-shots mix
When several versions of a promo exist (v1 restore, LTX remake, SeedVR2), pick per beat, not per version: for each shot write which version wins and why (sharper panel, real water, digits unchanged), then assemble one cut from the winners with the same EDL timing. Keep the audio mix from the approved cut. Encode the 4K master H.264 High 5.2, ~64-70 Mbps, `+faststart`; make a 1080 downscale beside it.

## Client before/after
`src/tools/before_after.py original.mp4 enhanced.mp4 out/client --labels "Original 480p,Enhanced HD" --beats 0:82,82:113,195:112,307:90`
- `_sbs.mp4` side by side with labelled pills; `_wipe.mp4` a soft line sweeps across at the start of every beat. Audio is the enhanced mix.
- Both inputs must be the same cut and frame rate; the original is scaled up with Lanczos so framing, not pixel count, is compared.
- Also give a still crop sheet (1080 vs 4K, every shot) for clients who will not watch a video twice.
