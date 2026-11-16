"""Adds the Cinema Studio MCP tools to a studio server.py (idempotent). usage: python cinema_tools_patch.py /path/to/server.py"""
import pathlib, sys

BLOCK = '''
# ── Cinema Studio (prompt composer + 3D Angle; needs the ultron-engine folder) ─────────────────
ENGINE_SRC = Path(os.environ.get("ULTRON_ENGINE_SRC", Path.home() / "Documents/ChatGPT/studio/ultron-engine/src"))


def _cinema():
    if str(ENGINE_SRC) not in sys.path:
        sys.path.insert(0, str(ENGINE_SRC))
    from cinema import angle_prompt, compose
    return compose, angle_prompt


@mcp.tool()
async def cinema_options() -> Any:
    """Cinema Studio: list the film-language choices you can pass to cinema_brief (keys and labels):
    camera look, lens, focal, aperture, shot_size, angle, moves (35 camera moves; ones marked risky tend to
    change the room or the face on LTX), tempo, light_direction, light_color, genre, decade, grade, emotion."""
    compose, _ = _cinema()
    return {g: {k: v["label"] + (" [risky on LTX]" if v.get("ltx") not in (None, "ok") else "")
                for k, v in opts.items() if not k.startswith("_")}
            for g, opts in compose.CAT.items() if isinstance(opts, dict)}


@mcp.tool()
async def cinema_brief(scene: str, action: str = "", choices: dict | None = None,
                       who: str = "the subject", sound: str = "") -> Any:
    """Cinema Studio: turn film choices into prompts for a still and for an LTX shot.

    scene: what the frame shows. action: what happens / what moves. who: e.g. "the old exorcist".
    choices: keys from cinema_options, e.g. {"shot_size": "medium_close", "angle": "low", "moves": ["dolly_in"],
    "lens": "anamorphic", "light_direction": "under", "light_color": "fire", "genre": "horror",
    "decade": "1970s", "grade": "crimson", "emotion": {"name": "fear", "level": 2}}.
    Returns draft_still_prompt, draft_motion_prompt, warnings, grade_filter (ffmpeg) and rules_for_rewrite.
    YOU write the final prompts: rewrite the drafts in your own words inside those rules, then call
    generate_image / edit_image for the still and generate_video(first_frame_image=...) for the shot."""
    compose, _ = _cinema()
    return compose.brief(dict(choices or {}, scene=scene, action=action, who=who, sound=sound))


@mcp.tool()
async def reshoot_angle(image_path: str, yaw: float = 0, pitch: float = 0,
                        distance: Literal["", "closer", "farther"] = "", subject: str = "the person",
                        wait_seconds: float = DEFAULT_WAIT) -> Any:
    """3D Angle: the same scene from another camera position, made as an edit of the still (~15 s).
    yaw: degrees around the subject (negative = to the subject's left; 180 = from behind).
    pitch: degrees above (+) or below (-) eye level; 90 = top-down. Then animate the new still with a simple
    move. Faces hold on small turns and can slip past about 40 degrees: check the result before using it."""
    _, angle_prompt = _cinema()
    p = angle_prompt.prompt(float(yaw), float(pitch), distance or None, subject)
    return await edit_image(prompt=p, image_paths=[image_path], wait_seconds=wait_seconds)

'''

p = pathlib.Path(sys.argv[1]); s = p.read_text()
if "async def cinema_brief" in s:
    print("already patched"); sys.exit(0)
marker = 'if __name__ == "__main__":'
assert marker in s, "server.py layout changed: no __main__ block"
i = s.rindex(marker)
p.write_text(s[:i] + BLOCK.lstrip("\n") + "\n\n" + s[i:])
print("patched", p)
