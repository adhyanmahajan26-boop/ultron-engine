---
name: studio-blender-product
description: Build a procedural Blender product scene from photos and measurements (taps, sinks, drains), with switch controls for animation, and render catalogue stills, orbits, exploded views and "inside" moves on the Mac GPU. Use when a product needs exact geometry, a mechanism LTX cannot animate, or many finishes and SKUs from one model.
---

# Blender product scenes

Use Blender when the product must be exact or the action is mechanical (an exploded view, a lever quarter-turn, a glide into a bowl to the logo). Use LTX (`studio-product-ad`) for water, hands and life; many ads mix both.

## Build
- Write the scene as a Python build script (bpy), not by hand: `build_scene.py` makes the geometry, materials, lights and cameras and saves the `.blend`. A change is a re-run, and the script is the record of every measurement.
- Measure from the real product: catalogue dimensions first, otherwise scale from a known part in the photo (the 24 mm aerator). Write every number used into the README (wall thickness, slot pitch, logo width and height). Say what is approximate; a CAD file or dimension drawing makes it exact.
- No downloaded textures, HDRIs or add-ons: build lights and materials in the file so there are no third-party asset licences.
- Put the product in one collection shared by every scene (packshot on a seamless backdrop, a lifestyle set), so a fix shows everywhere.
- Controls on an empty (`*_CONTROLS` custom properties) driven by simple expressions, so they work without "Auto Run Python Scripts": `tap_on` 0-1, `flow`, `flow_stop`, `finish` 0-4 (chrome, matte black, brushed gold, gunmetal, rose gold), `stream_length`. Keyframe a demo (open, water lands, close, tail falls).
- Logos: the client's official logo file only, as an alpha mask printed on the face where the real product has it.
- Match the packshot camera to the reference photo (lens, aperture, height) so photo and render can be compared side by side.

## Render
- `blender -b scene.blend -P src/blender/render_frames.py -- out/ 128` (or the pip `bpy` module with `python render_frames.py -- scene.blend out/ 128`). Cycles on Metal, adaptive sampling, OIDN denoise, resumable: a re-run skips finished frames.
- Samples: 128 spp for animation, 512-1024 for stills; stills 4000 px wide or more for a catalogue. AgX, Medium High Contrast.
- Always through the queue (`src/tools/heavy_run.sh`): Blender is a heavy job and must not run beside LTX or SeedVR2.
- Check visibility keyframes before a transparent-background render: a floor's `hide_render` keyframes overrode the script and made a "transparent" top view opaque.
- Glossy perforated parts reflect the lights as blotches: a slightly rougher strainer floor gave one soft highlight.

## Photo to mesh (Hunyuan3D 2.1, tested 30 Nov 2026)
- Shape model only, on Apple MPS. Turn on FlashVDM (`pipe.enable_flashvdm(mc_algo='mc', replace_vae=False)`): the default decoder took ~5 min, FlashVDM 8 s with the same shape.
- Python 3.11 venv (scipy 1.15 on Python 3.10 does not load on macOS 27); add `timm`. Skip the repo's CUDA requirements.
- Chrome is the weak point: background removal loses most of a chrome body. Hand-check the matte. The mesh is a stand-in for layout and reflections, not a replacement for a measured build; Blender QuadriFlow refused it as non-manifold.

## QA
- Photo vs render side by side at the same camera; list every visible difference.
- Contact sheet of each animation (one frame every 0.5 s) and a verdict line per file (USE / alternative / reject, and the usable window), as for LTX takes.
