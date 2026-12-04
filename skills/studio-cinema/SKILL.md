---
name: studio-cinema
description: Direct shots like a cinematographer with the local studio - camera look, lens, focal length, shot size, angle, 35 camera moves, lighting direction and colour, genre, decade, colour grade presets and an emotion wheel, turned into still and LTX prompts; and 3D Angle reshoots (same scene from a new camera position). Use when the user asks for a cinematic shot, a specific camera move or lens look, a different angle of an existing image, a colour grade, or mentions Cinema Studio, Angles, dolly, crane, POV, robot arm, helicopter shot.
---

# Cinema Studio (src/cinema, built 2026-11-16)

Read `docs/CINEMA.md`. You (Claude) are the prompt writer at runtime: get the brief, rewrite it, then render.

## Flow
1. `cinema_options` (MCP) or `src/cinema/catalog.json` for the valid keys.
2. `cinema_brief(scene, action, choices)` -> draft still prompt, draft motion prompt, warnings, grade filter and the
   rewrite rules. Rewrite the drafts in your own words within those rules (60-110 words for motion, present tense,
   what CHANGES, at most two camera moves, no negations).
3. Still: `generate_image` for a brand-new look, or an edit of a master when a character must stay the same (then use
   the consistency layer, not this skill alone).
4. Shot: `generate_video(prompt=<motion prompt>, first_frame_image=<still>, engine="ltx", orientation="landscape")`.
5. Grade: apply the returned ffmpeg filter in the edit, or `/api/cinema/grade` from the web UI.

## Choosing moves
* Safe on LTX: static, dolly in/out, slow zoom, pan, tilt, truck, slider, pedestal, crane, tracking, handheld, POV,
  rack focus, aerial pullback, helicopter.
* Risky (marked in the catalog): arc, orbit, robot arm, bullet time, snorricam, whip pan, dolly zoom. If the user wants
  "the camera goes around her", do a **3D Angle** still first (`reshoot_angle` or `python -m cinema.angles`) and cut
  between the two stills' clips, or animate the new-angle still with a simple move.
* Never more than two moves in one clip. Cuts belong in the edit.

## 3D Angle facts (Mage-Flow Edit Turbo)
* Position changes work: 3/4, profile, high, low, top-down, behind.
* Identity: about 0.59 at 25 degrees, 0.43-0.47 at 45 degrees against the master. Pass `--film/--char` so it is scored.
* A low angle from a frontal medium close-up barely changes the picture; ask for "closer" or "farther" as well.
