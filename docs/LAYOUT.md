# Layout control: a shot that follows a grey layout clip

Installed 16 Nov 2026: Lightricks "LTX-2.5 22B IC-LoRA Layout to Render", 1.31 GB, at
`~/jstest/work/ltx/extra25/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors` (LTX-2.x community licence; the
Hugging Face repo is gated, the account holder accepted it).

A shot normally gets its movement from the prompt. With a layout it gets it from a clip:

| You give | It decides |
|---|---|
| a grey layout clip | the camera move, the framing, where things are and how they move, frame by frame |
| the shot's start still | who is in the shot and how everything looks (face, clothes, light, room) |
| the prompt | what is happening, in words, and the sound |

The layout can be
- a **Blender or Unreal viewport render**: grey "clay", or just blocky shapes. Build a room once as a blockout and every
  shot in it has the true walls, doors, furniture and camera path. This is what the model was trained on;
- **filmed footage made grey** (`"control_from": "footage"`): a real or generated performance is copied onto another
  character. This is the studio's motion transfer.

## In a scene file
```json
{"id": "S07", "kind": "beat", "still": "KABIR_CORRIDOR", "frames": 121,
 "control": "blockouts/corridor_walk.mp4",
 "control_from": "footage",
 "control_strength": 1.0, "control_start": 0.0,
 "prompt": "Kabir walks slowly down the corridor toward the camera ..."}
```
`control` is absolute or relative to the film folder. Leave out `control_from` for a grey blockout. Everything else about
the shot is unchanged: `end_still`, `keyframes`, chaining (`frame:<prev>:last`), `use`, the six takes, hard fail, the
review gate.

What `consistency.takes` does with it
1. conforms the clip to the shot: centre-crop and scale to 1024x576, 24 fps, exactly the shot's frame count (a clip much
   shorter than the shot blocks the shot; the last frame is held for a few missing frames);
2. renders with `ltx-2-mlx ic-lora --lora <model> 1.0 --video-conditioning <clip> <strength>` and the still on frame 0;
3. names the take after the clip too (a changed blockout means new takes);
4. QC as always, plus **layout**: optical-flow agreement between the layout and the take where the layout moves.
   Under 0.35 fails, under 0.55 is flagged, a layout that hardly moves is not judged.

## Making layouts
- Blender: any size works, the runner conforms it; 24 fps; frame count 8k+1 (25, 49, 73, 97, 121 ...) or longer than the
  shot. Grey materials, simple shapes are enough. Never use the grey frame as the start still: make the start still the
  usual way (compose on the locked plate) so it shows the same view as the blockout's first frame.
- From footage: `python -m consistency.layout clay IN.mp4 OUT.mp4 [--frames 121]`, or just point `control` at the footage
  with `"control_from": "footage"`.
- Check a result by hand: `python -m consistency.layout check LAYOUT.mp4 TAKE.mp4`.

## Measured
| Test | Result |
|---|---|
| Arjun's 3 s flinch copied onto the priest (footage layout), 73 frames | movement match 0.84-0.86, head within 0.5% of the frame width, clothes steady; 135 s to render |
| Same shot with keyframes only (no layout) | movement match 0.44, clothes change between keyframes |

Limits
- It keeps what the start still gives it. A weak start still (identity 0.31) gives a weak take (0.31). Use a checked
  scene still.
- The start still must show the same framing as the layout's first frame, or the first frames slide.
- One more model in memory for the render: it runs through the same heavy lock, about the same time as a normal take.
- Speech: the audio is generated as usual from the prompt; a layout made from footage does not carry the sound across.

Motion transfer as a one-off tool: `python -m creator.motion DRIVER.mp4 OUT.mp4 --action "..." --film FILM --char NAME/costume
[--first LOCKED_FIRST_FRAME.png]` (MCP `motion_transfer`). It now uses this model by default; `--mode keyframes` is the
old way.
