# Quality checks: every gate in one place

Every number here was measured on real studio work (M3 Ultra, 96 GB, Oct-Dec 2026). The skills explain how each was found; this page is the checklist. A take, still or file that fails a gate is **rejected, never rescued**: make another take, change the recipe, or flag it for a human. Metrics catch most faults; the last check is always a person looking at the sheet.

## Rules for every job
| Rule | Why |
|---|---|
| One heavy job at a time: `src/tools/heavy_guard.sh && job`, or queue with `heavy_run.sh` | Two at once crashed the Mac. LTX 10 s takes peak at 69-93 GB system memory. |
| Measure memory and time for new settings (`ltx_take.sh` writes `RESULTS.txt`) | Guessed peaks were wrong by 20-30 GB. |
| At least two seeds per shot | Same inputs gave SyncNet 3.9 vs 1.8, and a second spout on one seed only. |
| Never use a failed take, even the "best failed" one | The first film used best-of-failed takes and came out unwatchable. |
| Contact sheet of every take (a frame every 0.5 s) before it is used | Most faults are obvious on a sheet and invisible in metrics. |
| Write a verdict per take (USE / backup / reject + usable window + reason) | Next session must not re-judge the same takes. |
| Write an honest "not perfect" list and a score out of 10 with every delivery | The user decides with the faults in view. |

## Films and series (characters, sets, continuity)
Full detail: `docs/CONSISTENCY.md`, `docs/CONTINUITY.md`, `skills/studio-consistency-qc`.
| Check | Gate |
|---|---|
| Identity vs the character's **master** (not the shot's own still) | 0.55 close-up, 0.50 medium/action (20th percentile), no frame under 0.40, beats every other cast member by 0.15, no drift inside the take. Stills 0.58. |
| Stills | Only as edits of the locked masters and location plates, never fresh text-to-image. |
| Hands | MediaPipe hand check; extra or melting fingers fail. |
| Props, costume, location | Per-scene continuity check; a held prop that changes fails. |
| Cuts | `judge_cuts` before rendering: no jump cut on the same framing, no skipped action, no cut during contact. |
| Scares and action beats | Real motion between a start and an end keyframe; a still with a zoom fails the motion check. |
| Whole scene | Per-scene review sheet looked at and recorded before the edit gate opens. |

## Talking clips (LTX) - `skills/studio-talking-clip`
| Check | Tool | Gate |
|---|---|---|
| First frame | `pick_still.py` + eye | Frontal, lips closed, sharp, **no hands or props in shot**. |
| Audio advance | `sync_scan.py` | Use the shift with SyncNet offset 0 (was +0.04 to +0.08 s on every take; never assume +0.29). |
| Lip-sync | SyncNet (`sync_scan.py`) | >= 6 for i2v + voice conversion, >= 3 for a2v. LatentSync on real footage reaches ~8. |
| Identity | `id_check.py` | Mean >= 0.80 vs the still, p10 >= 0.75; check the min frame by eye. |
| Eyes and mouth | Face crop sheet every ~0.5 s | Reject held-shut or half-closed eyes, big "O" pouts, squints, over-acting. |
| Words | Whisper (`asr_words.py`) | Every script word present and right; LTX drops words, VC blurs onsets. |
| Loudness | ffmpeg ebur128 | -14 LUFS, linear gain + limiter on short clips (no single-pass loudnorm). |

## Lip-sync on real footage (LatentSync) - `skills/studio-face-lipsync-qa`, `lipsync-backends` branch
| Check | Gate |
|---|---|
| Silent-audio control | Run the same settings with silent audio. If the silent clip moves its mouth the same way (corr > ~0.8), the model is copying the source mouth: FAIL. |
| Sync offset | Offset 0 at the chosen shift; a constant 240 ms offset fails. |
| Mouth | No pink pout, no beard smear (mouth-only blend post-pass), no ghosting of a wider source mouth. |
| Identity | Mean >= 0.89 vs the source (it is real footage). |

## Product ads - `skills/studio-product-ad`
| Check | Tool | Gate |
|---|---|---|
| Ground truth | `ref/FEATURES.md` | Every part, count, colour and claim written down before any still. |
| Stills | `contact_grid.py` + eye at 100 % | Product identical to the reference: no extra spout/tap/knob, no missing feature, right shape of every part. |
| Product stability in a take | `product_qa.py` (masked SSIM per region, aligned) | Compare with the same numbers on the approved source; a region that drops well below its baseline has morphed. |
| Key part through the take | `tracked_crop_sheet.py` | Lever, logo, dial unchanged at 2x in every sampled frame. |
| Camera | `lockplate.py` report | Product shots locked to the plate; report the drift removed. |
| Mechanism | Eye | Water and hands do what the product does; if LTX cannot (reverse jets), use Blender or real footage. |
| Presenter | `facecrop.py`, `id_check.py`, SyncNet | One size on screen per line; ArcFace >= 0.84 vs the face master, SyncNet >= 7.5 at offset 0. |
| Final audit | Frames at 4 fps, full size, crops of face, hands, hardware | Every `FEATURES.md` item correct in every shot that shows it; cut shots that are not. |

## Sound (all deliveries)
| Check | Gate |
|---|---|
| Loudness | -14.0 LUFS integrated; true peak below -1.5 dBTP. |
| Clipping | Zero clipped samples in every stem. Write intermediate voices as 32-bit float with headroom (LTX voices peak above full scale). |
| Near-silent shots | Never amplify a shot whose own audio is below -50 dBFS (normalising it made +40 dB of crackle). Fixed gain per shot, capped at +12 dB. |
| Cuts | 40 ms equal-power crossfades; soft limiter on the SFX stem; spectrogram of the SFX stem looked at. |
| Words | Whisper on the final mix reads the whole script in order. |
| Voices | Several takes unified (`voice_unify.py`); say if timbre still differs between lines. |

## Reels and edits
| Check | Gate |
|---|---|
| HyperFrames | `hyperframes check` passes lint, runtime, motion, contrast, craft, audio; read the safe-zone warnings (right-hand button rail). |
| Black frames and holds | None unintended; list the intended holds. |
| Captions | Word-synced, match the Whisper words of the final. |
| Music and SFX | Own generations (ACE-Step) or a library with a known licence and a CREDITS file. No copyrighted audio. |

## Upscale and remakes - `skills/studio-upscale-4k`
| Check | Tool | Gate |
|---|---|---|
| HD first frame | `lockstill.py`, `pastecheck.py` | Layout, colour and product pixels from the source; big-diff pixels a fraction of a percent; no invented LEDs, icons or digits. |
| Detail vs boiling | `sharpness.py` | Sharpness up without a large flicker rise. |
| Product regions | `product_qa.py` | As stable as the source. |
| Digits, labels, LEDs | 100 % crop sheet | Identical to the source; say where small text stays smeared. |
| Size | ffprobe | Exact target size (SeedVR2 can be a few px short; Lanczos to size). |

## Blender - `skills/studio-blender-product`
| Check | Gate |
|---|---|
| Photo vs render | Same camera, side by side; every difference listed. |
| Transparent renders | Alpha really transparent (visibility keyframes can override). |
| Animation | Contact sheet + verdict per file. |

## Delivery - `skills/studio-delivery`
| Check | Gate |
|---|---|
| Privacy | Uploaded private; no sharing changed; no public links. |
| Integrity | After any move or split: byte size and SHA-256 identical (`deliver_rejoin.sh`), ffprobe size and duration right. |
| Formats | Master + ~12 MB share copy, H.264 + AAC 48 kHz, `+faststart`. |
| Upload finished | Drive for desktop no longer pending before the link is sent. |

## Licences (do not guess)
Model licences differ and some are non-commercial or have revenue thresholds (LTX-2.x Community License, Fish Audio S2 research licence). See `docs/LICENSES.md`. When a client asks whether they may use an output commercially and the answer is not certain, say so and point to the licence file and the model owner; do not give a confident yes.
