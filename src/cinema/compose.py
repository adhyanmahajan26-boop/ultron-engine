"""Cinema Studio: turn panel choices (camera, lens, shot size, angle, moves, light, genre, decade, grade, emotion) into
prompts for the still and for LTX. No trained model is involved: the catalog holds tested phrases, this module joins
them by the engine's LTX rules, and `brief()` hands Claude everything it needs to rewrite the draft at runtime.

LTX rules enforced here (docs/PROMPTING.md): the motion prompt says what CHANGES and never re-describes the still; one
paragraph; at most two chained camera moves; nothing that circles the subject without a warning; no negations.

usage: python -m cinema.compose choices.json            -> prints still prompt, motion prompt, warnings, grade filter
choices.json: {"scene": "...", "action": "...", "who": "the young woman", "sound": "...",
               "camera": "film_35mm", "lens": "anamorphic", "focal": "35", "aperture": "f1.4", "shot_size": "medium_close",
               "angle": "low", "moves": ["dolly_in"], "tempo": "calm", "light_direction": "side", "light_color": "moon",
               "genre": "horror", "decade": "1970s", "grade": "horror_night", "emotion": {"name": "fear", "level": 2}}
"""
import json, pathlib, re, sys

CAT = json.loads((pathlib.Path(__file__).with_name("catalog.json")).read_text())
GROUPS = ("camera", "lens", "focal", "aperture", "shot_size", "angle", "light_direction", "light_color", "genre", "decade", "grade", "tempo")
MAX_MOVES = 2
NEGATION = re.compile(r"\b(no|not|without|never|don't|doesn't|isn't)\b", re.I)


def phrase(group, key):
    if not key or key == "auto":
        return ""
    opt = CAT[group].get(str(key))
    if opt is None:
        raise KeyError(f"unknown {group} option '{key}'")
    return opt["phrase"]


def emotion_phrase(e):
    if not e or not e.get("name"):
        return ""
    lv = CAT["emotion"][e["name"]]["levels"]
    return lv[max(1, min(3, int(e.get("level", 2)))) - 1]


def still_prompt(c):
    """Prompt for the first frame (text-to-image for a brand-new look, or the text of an edit of a master)."""
    scene = c.get("scene", "").strip().rstrip(".")
    head = "A cinematic film still" + "".join(" " + p for p in (phrase("genre", c.get("genre")), phrase("decade", c.get("decade"))) if p)
    framing = ", ".join(p for p in (phrase("shot_size", c.get("shot_size")), phrase("angle", c.get("angle"))) if p)
    look = "; ".join(p for p in (phrase("camera", c.get("camera")), phrase("lens", c.get("lens")), phrase("focal", c.get("focal")), phrase("aperture", c.get("aperture"))) if p)
    light = ", ".join(p for p in (phrase("light_direction", c.get("light_direction")), phrase("light_color", c.get("light_color"))) if p)
    emo = emotion_phrase(c.get("emotion"))
    who = c.get("who", "the subject")
    parts = [f"{head}: {scene}." if scene else head + "."]
    if framing: parts.append(framing[0].upper() + framing[1:] + ".")
    if emo: parts.append(f"{who[0].upper() + who[1:]} {emo}.")
    if look: parts.append(f"The look: {look}.")
    if light: parts.append(f"Lighting: {light}.")
    if phrase("grade", c.get("grade")): parts.append(f"Colour: {phrase('grade', c.get('grade'))}.")
    return " ".join(parts)


def motion_prompt(c, max_moves=MAX_MOVES):
    """-> (prompt, warnings). The LTX image-to-video prompt: action, acting, camera, tempo, sound."""
    warnings = []
    action = c.get("action", "").strip()
    if action and action[-1] not in ".!?":
        action += "."
    moves = [m for m in c.get("moves", []) if m and m != "auto"]
    if len(moves) > max_moves:
        warnings.append(f"{len(moves)} camera moves picked; LTX drifts with more than {max_moves} in one clip, so only the first {max_moves} are used")
        moves = moves[:max_moves]
    for m in moves:
        if CAT["moves"][m]["ltx"] == "risky":
            warnings.append(f"'{CAT['moves'][m]['label']}' moves the camera around the subject: LTX often changes the room or the face on these. Safer: generate the still at the new angle first (3D Angle), then use a simple move.")
    cam = ""
    if moves:
        cam = "The camera " + ", then ".join(CAT["moves"][m]["phrase"] for m in moves) + "."
    tempo = phrase("tempo", c.get("tempo"))
    if c.get("tempo") and c["tempo"] != "auto" and CAT["tempo"][c["tempo"]]["ltx"] != "ok":
        warnings.append(f"tempo '{CAT['tempo'][c['tempo']]['label']}' asks for cuts or chaos inside one clip; LTX does this unreliably. Cut in the edit instead.")
    emo = emotion_phrase(c.get("emotion")); who = c.get("who", "the subject")
    acting = ""
    if emo:
        acting = f"{who[0].upper() + who[1:]} {emo}."
        if c["emotion"].get("level", 2) <= 2:
            acting += " Subtle, restrained performance."
    sound = c.get("sound", "").strip()
    if sound and sound[-1] not in ".!?":
        sound += "."
    prompt = " ".join(p for p in (action, acting, cam, tempo, sound) if p)
    if NEGATION.search(action):
        warnings.append("the action text contains a negation ('no', 'not', 'without'...): LTX tends to draw the thing you rule out. Say what is there instead.")
    n = len(prompt.split())
    if n < 25:
        warnings.append(f"motion prompt is only {n} words; LTX follows 60-110 words best. Say what moves, how, and what is heard.")
    if n > 130:
        warnings.append(f"motion prompt is {n} words; over about 110 LTX starts dropping parts.")
    return prompt, warnings


def grade_filter(c):
    """ffmpeg filter for the chosen colour grade (applied in the edit, which is exact, on top of the prompt wording)."""
    g = c.get("grade")
    return CAT["grade"][g]["ffmpeg"] if g and g != "auto" else ""


def brief(c):
    """Everything Claude needs to write the final prompts at runtime, plus the deterministic drafts as a fallback."""
    still = still_prompt(c); motion, warnings = motion_prompt(c)
    return {
        "choices": {g: {"key": c.get(g), "label": CAT[g][str(c[g])]["label"], "phrase": phrase(g, c.get(g))} for g in GROUPS if c.get(g) and c.get(g) != "auto"},
        "moves": [{"key": m, **CAT["moves"][m]} for m in c.get("moves", []) if m and m != "auto"],
        "emotion": {"choice": c.get("emotion"), "phrase": emotion_phrase(c.get("emotion"))},
        "scene": c.get("scene", ""), "action": c.get("action", ""), "sound": c.get("sound", ""),
        "draft_still_prompt": still, "draft_motion_prompt": motion, "warnings": warnings, "grade_filter": grade_filter(c),
        "rules_for_rewrite": [
            "Still prompt: one paragraph; describe the frame; name the look, never the gear (a camera named in the prompt gets drawn into the picture).",
            "Motion prompt: present tense, one flowing paragraph of 60-110 words; say what CHANGES, do not re-describe the still.",
            "One dominant event and at most two chained beats per 4 seconds (as / then / while).",
            "Camera: only the moves listed, in order; add 'the camera stays locked' if none.",
            "No negations about objects or hands. No crowds unless the still has one.",
            "Keep acting restrained unless emotion level is 3; end with what is heard.",
        ],
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    c = json.loads(pathlib.Path(sys.argv[1]).read_text())
    b = brief(c)
    print("STILL :", b["draft_still_prompt"]); print("MOTION:", b["draft_motion_prompt"]); print("GRADE :", b["grade_filter"])
    for w in b["warnings"]:
        print("WARN  :", w)
