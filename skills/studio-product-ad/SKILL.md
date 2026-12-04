---
name: studio-product-ad
description: Make a product ad or catalogue clip (taps, sinks, shower panels, drains) where the product must stay exactly as the real one - approved stills as edits of the reference, LTX takes with verdict tables, locked-plate compositing, part fixes, presenter framing, clean audio, and a strict frame audit. Use for any client product video, ad variation or demo reel.
---

# Product ad: the product must not change

Product videos fail differently from films: the client knows every button. One extra spout, a redrawn logo, a knob that is not on the product or a camera that drifts is a fail even if the shot looks lovely. Every check below came from a real rejection. Thresholds are in `docs/QUALITY_CHECKS.md`.

## 0. Ground truth first
- Collect the real product photos and listing/catalogue facts into `ref/` and write `ref/FEATURES.md`: every part, its shape, colour, count and position, and every claim the ad may make. This file is the checklist for every still, take and the final.
- Use only the client's own photos, logo and claims. A third-party reel can be looked at for ideas but none of its footage, frames or music goes in. Logos as plain text unless the client supplied the logo file. No invented claims or numbers.

## 1. Stills (the first frames)
- Make the hero still as an **edit of the real product photo** (Qwen-Image-Edit 2511), then make every other still as an edit of the **approved hero**, never from scratch, so the product stays one product.
- For a tall 9:16 frame from a square photo: outpaint, then put the original pixels back over the product (SIFT + RANSAC homography, feathered seam), so the product region is the real photo, not a redraw.
- Clean a photo with no model when possible: fit the backdrop and replace stray objects with matched grain; rebuild a straight product edge as an anti-aliased line. Check at 100 %.
- Reject a still that changes the product (wrong faucet type, second spray head, invented extra tap, bottle-style dispenser, missing feature strip). Expect to throw away a third.
- One wrong part on an otherwise good still: `src/tools/partfix.py` cuts the correct part from another approved still and writes a patch mask for the video steps.
- Review candidates side by side: `src/tools/contact_grid.py sheet.jpg stills/*.png`.

## 2. Takes (LTX-2.5 distilled i2v)
- 768x1344 at 24 fps; 97 frames ~230 s, 241 frames ~10-16 min with 50-93 GB system peak. One job at a time: `src/tools/ltx_take.sh` (guarded, memory-logged).
- At least two seeds per shot (7 and 23 are the house pair; 11 and 42 as a second pair). Describe the mechanism, not the marketing: "a single fixed spout; the spray head stays docked; water falls in thin clear streams into the left bowl".
- Write a verdict table per shot (take, shape/logo, water, camera, verdict, usable window), like:
  | take | shape/logo | water | camera | verdict |
  |---|---|---|---|---|
  | P_s23 | FAIL: second spout grows | best water | stable | reject |
  | P2_s42 | holds | clear, bounces off steel | slight drift | PICK 0.6-3.0 s |
- Sheets for every take: `src/tools/tracked_crop_sheet.py take.mp4 qa/NAME x,y,w,h` (contact sheet + the key part tracked at 2x) and `src/tools/product_qa.py take.mp4 regions.json qa/NAME` (masked SSIM of each product region over time; run it on the approved source first as the baseline).
- Known LTX limits: it does not understand mechanisms that are hidden or reversed (jets up into an upside-down glass never came out right in four takes); it drifts the camera even when told "locked off"; it walks presenters toward the lens. For a mechanism it cannot do, use Blender (`studio-blender-product`) or real footage.

## 3. Locked plate (the camera cannot move, the product cannot change)
`src/tools/lockplate.py take.mp4 approved_still.png out.mp4 --static "x0,y0,x1,y1;..."` aligns each frame to the plate on static rectangles, colour-matches, and takes from the video only what really moves (hand, water). Everything else is the approved still, pixel for pixel. Details and limits are in the script and below.
- `--to_plate` when the take's first frame is framed differently from the still; `--zoom/--cx/--cy` for a digital punch-in in the same resample.
- `--force_plate mask.png` keeps corrected or removed parts (a fixed part, an invented knob painted out) from the plate in every frame.
- It prints the drift it removed (`cam_scale_range`, `cam_shift_max_px`): put that in the notes.
- Not for whole people (the mask covers everything): use `facecrop.py`. Soft water edges: `--thr 16-20`, larger `--dil`.
- `patchvideo.py` keeps the take's own framing but pastes one patched region, following the camera.

## 4. Presenter shots
- Face lock first (studio-finish), then `src/tools/facecrop.py take.mp4 out.mp4 --zoom 1.3|1.65|1.9` so the presenter keeps one size and place; vary framing per line (medium, medium-close, punch-in). After cropping: ArcFace 0.84-0.86 and SyncNet 7.5-7.8 at offset 0 were reached.
- A background-locked composite of a person leaves seams (hose, glass edges): avoid it.

## 5. Sound
- Each line in its own LTX voice, unified with `src/tools/voice_unify.py` (pitch to the common median, EQ to one reference), written as 32-bit float. No VC when it costs clarity.
- SFX: a fixed gain to about -30 dBFS RMS per shot, capped at +12 dB, and **never amplify a shot whose own audio is below -50 dBFS** (loudness-normalising a near-silent take turned it into +40 dB of crackle). 40 ms equal-power crossfades at cuts, a soft limiter on the SFX stem, float mix bus. Replace a bad LTX sound (a "click" that came out as a chirp) with clean audio from another take.
- Final: -14 LUFS integrated, true peak below -1.5 dBTP, zero clipped samples in every stem, Whisper hears every script word. Look at a spectrogram of the SFX stem.

## 6. Audit and the honest score
- Every frame at 4 fps at full size, with crops of the face, hands and the product hardware, against `FEATURES.md`. First/middle/last frame of every shot on one sheet.
- Cut a shot rather than ship it (a redrawn faucet, water missing the hand, produce merging in hands, a dry bowl right after water). A shorter clean ad beats a longer flawed one.
- Write `NOTES.md` with the timeline, the QA table, a "Not perfect (honest list)" and a score out of 10 with the reason it is not higher.
- Deliver a full-quality master and a ~12 MB `_share.mp4`, both 1080x1920, H.264 + AAC 48 kHz. See `studio-delivery`.

## Licences
LTX-2.x outputs are under the LTX-2.x Community License (it has revenue thresholds). Do not tell a client that commercial use is fine unless you are sure: point them to the licence file in the pack and to Lightricks.
