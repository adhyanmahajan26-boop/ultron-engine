# Presence and sound: faults the identity checks cannot see

The first full cut of Flat 1104 (17 Nov 2026) went out with takes that had passed every check and still showed:
the same woman twice in one corridor, a grey mannequin sitting on a bed, a child large on one frame and tiny half a
second later, a shot whose look changes right after its first frame, dialogue near clipping next to footsteps 50 dB
quieter, and one shot with no sound at all. The checks until then asked "is this face the right person". None asked
"how many people are there", "is this person the size they were a moment ago", "is anything grey left", or "can this
be heard". These do. Each one was tuned on the real faulty footage and fails the take or still BEFORE it can reach a
cut. Thresholds are in `cfg.py`.

## On every take (`shotqc`, results under `presence` and `sound` in the take record)

| check | how | fails when |
|---|---|---|
| too many people | person-shaped areas from a segmentation matte on 11 frames, against the number the shot has (its blocking, else its cast). The room's own stand-out things (an open door) are learnt from the first frame when the start picture is empty | more people than the shot has on 2 or more looks and a fifth of them |
| the same face twice | two faces in one frame that both match one character | on 2 or more looks |
| size at the start | tallest person area on frame 0 against frames 8 and after | outside x0.72 to x1.4 (a head that pops in) |
| size through the shot | with a layout clip: person height against the dummy's at the same frame. Without: change between two looks at most 16 frames apart | outside x0.6 to x1.6 of the layout on a third of the looks; or a x1.6 change that no walk explains |
| look after the first frame | brightness and colour of frame 0 against frames 4 to 8 | brightness step over 14 or colour step over 9 (of 255) |
| the shot's own pictures | start and end picture re-checked for grey left (see below) | any |
| the take's sound | loudness, clipped samples, silence | clipped; or a dialogue shot with no sound (a silent shot without speech is only flagged: the edit fills it) |

Not judged for scare, action and bridge shots: size (they are meant to jump). The matte needs a segmentation network
on the machine (`~/.u2net/birefnet-general-lite.onnx`, isnet or u2net; CPU, about 2.5 s a look, half a minute a take);
without one the people checks are skipped with a flag.

## On every blocking still

`presence.grey_left`: the final picture against the picture its edit was given, inside each dummy's and each moved
door's own mask. Pixels that are still the same grey were never painted. More than 40% of a mannequin or 50% of a
door fails the still ("the grey mannequin was not painted"). `"paste_only": true` on a still with something grey in
it now fails for the same reason; `"allow_grey": true` is the written exception. On the Flat 1104 reshoot this found
5 of 14 such stills: the mannequin on the bed in three, an unpainted grey door in two.

## Before a take is rendered

`presence.anchor_problems`: one person may be pinned by the start picture and ONE more picture. A start, a middle
(`keyframes`) and an end picture of the same person made the model keep a figure from each. The shot is blocked with
that reason; the way between two pictures belongs to the layout clip and the prompt. `"anchors_ok": "why"` overrides.

## In the edit (`assemble`, report in `<work>/sound.json`)

Every clip's sound is levelled before it goes into the mix (`consistency/sound.py`, loudness by EBU R128 through
ffmpeg): dialogue to -18 LUFS, a shot without speech to -31, never pushed above -1.5 dBFS. A take with no sound gets
the room tone of the nearest take that has some (its quietest second, looped with its mirror image so there is no
seam); a very quiet take gets room tone under it, and every other clip gets the same tone far under its own sound
(-52 dB), because a take's sound falls to digital silence between words and after a line, which the audit found as
dead air on the first test. The mix is then brought to -14 LUFS as before. The finished file is
audited: clipped samples, true peak above -1 dBTP, dead air of a second or more (black cards and `"silence_ok":
[[from, to]]` in the edit are exempt), overall loudness outside -17 to -12. A failure refuses `--final` exactly like
a visible join. Any file can be checked on its own: `python -m consistency.sound audit <file>`.

## What these cannot do
- Two people who touch count as one area, so a double standing against the original is only caught by the face test.
- A person seen only from behind twice, touching: not caught.
- The grey check knows only the grey that a blocking still laid on. A mannequin painted into a room plate would not
  be found.
- Size without a layout clip is the tallest area, not a tracked person: two people swapping depth can hide a jump.

## 18 Nov 2026: a face on a prop is not an extra person

A doll, a portrait or a mask in the picture gave "an extra face that is not in the cast" on stills and takes, so
chained stills with the doll never passed. A prop of the bible now counts as having a face when `"has_face": true`
is on it in `bible.json`, when its description names such a thing (doll, puppet, mask, portrait, statue, toy, ...),
or when a face is found in its master picture. For each such prop named in the scene's `"props"` (or the still's or
the shot's own `"props"`), one extra face is allowed. `"has_face": false` switches it off for a prop.
