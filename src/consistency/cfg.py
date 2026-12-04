"""Paths and thresholds for the consistency + QC layer.

Every path can be overridden with an environment variable (ULTRON_AVATAR, ULTRON_LTX, ULTRON_TOOLVENVS,
ULTRON_MLX_API); the defaults are the layout on the machine this was built on.
Thresholds live here in one place so a project can tighten them in its bible.json ("thresholds": {...}).
"""
import os, pathlib

HOME = pathlib.Path.home()
HERE = pathlib.Path(__file__).resolve().parent
ENGINE = HERE.parent.parent


def _p(env, default):
    return pathlib.Path(os.environ.get(env, str(default))).expanduser()


AVATAR = _p("ULTRON_AVATAR", HOME / "jstest/work/local-avatar")
LTX = _p("ULTRON_LTX", HOME / "jstest/work/ltx")
TOOLVENVS = _p("ULTRON_TOOLVENVS", HOME / "jstest/work/tools-venvs")
PY = str(AVATAR / ".venv/bin/python")                      # insightface, cv2, mlx-audio (Whisper)
HAND_PY = str(TOOLVENVS / "handqc/bin/python")             # mediapipe lives in its own small venv
HAND_MODEL = str(TOOLVENVS / "handqc/models/hand_landmarker.task")
INSIGHT_ROOT = str(AVATAR / "latentsync-mlx/checkpoints/auxiliary")
WHISPER = str(AVATAR / "models/whisper-turbo")
LTX_RUNNER = LTX / "ltx-2-mlx-xoc"
LTX_PACK = LTX / "pack"
FACEFIX = _p("ULTRON_FACEFIX", HOME / "jstest/work/facefix/models")     # face swap / check ONNX models (consistency.facefix)
MLX_API = os.environ.get("ULTRON_MLX_API", "http://127.0.0.1:11234")
EDIT_MODEL = "ddalcu/Mage-Flow-Edit-Turbo-MLX-Serve-8bit"
T2I_MODEL = "ddalcu/Qwen-Image-2.1-MLX-Serve-8bit"
GUARD = str(ENGINE / "src/tools/heavy_guard.sh")
FF = "ffmpeg"
W, H, FPS = 1024, 576, 24

# ---- models: short names for what is installed (18 Nov 2026). A film chooses in bible.json "models": {"edit": "mage",
# "t2i": "qwen", "video": "ltx"} (any key may be left out); a shot may choose its own video model with "video_model".
# With nothing chosen every request, command line and take name is what it was before this table existed. Krea is only
# under t2i: whether it takes reference pictures on /v1/images/edits is unknown until a real run says so (docs/MODELS.md).
MODELS = {
    "edit": {"mage": EDIT_MODEL},
    "t2i": {"qwen": T2I_MODEL, "krea": "ddalcu/Krea-2-Turbo-MLX-Serve-mixed-4-8"},
    "video": {"ltx": str(LTX_RUNNER), "h3": "ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit"},      # ltx = the ltx-2-mlx command line (takes.render); h3 lives in mlx-serve
}
DEFAULT_MODELS = {"edit": "mage", "t2i": "qwen", "video": "ltx"}


def model_name(kind, name=None):
    """A short model name checked against the table (None = the default for that kind). -> name; ValueError lists the known ones."""
    if kind not in MODELS:
        raise ValueError(f"unknown model kind '{kind}': known kinds are {', '.join(MODELS)}")
    name = name or DEFAULT_MODELS[kind]
    if name not in MODELS[kind]:
        raise ValueError(f"unknown {kind} model '{name}': known {kind} models are {', '.join(MODELS[kind])}")
    return name


def model_id(kind, name=None):
    """The model server's id (or, for ltx, the runner folder) for a short name. -> str"""
    return MODELS[kind][model_name(kind, name)]


def film_models(chosen=None):
    """A film's "models" block (bible.json) with every kind filled in. -> {"edit": name, "t2i": name, "video": name}"""
    chosen = chosen or {}
    if not isinstance(chosen, dict):
        raise ValueError(f'"models" must be an object like {{"edit": "mage", "t2i": "qwen", "video": "ltx"}}, not {chosen!r}')
    bad = [k for k in chosen if k not in MODELS]
    if bad:
        raise ValueError(f"unknown model kind(s) {bad} in \"models\": known kinds are {', '.join(MODELS)}")
    return {k: model_name(k, chosen.get(k)) for k in MODELS}

# ---- thresholds (ArcFace cosine against the character's MASTER gallery, never against the shot's own still)
T = {
    "id_close": 0.55,        # face wider than close_px: the take must hold this (20th percentile over the clip)
    "id_medium": 0.50,       # face between small_px and close_px
    "id_action": 0.50,       # action beats (a gasp, a flinch): expression and motion cost a few points even when it is clearly them
    "id_floor": 0.40,        # no sampled frame may fall below this (catches a face that morphs for a few frames)
    "id_margin": 0.15,       # the expected character must beat every other cast member by this much
    "blur_keep": 0.40,       # identity is not measured on frames whose face is motion-blurred below this share of the take's median sharpness
    "id_drift": 0.14,        # max allowed fall of identity between the first and last third of a clip
    "close_px": 110,         # face width (px at 1024 wide) that counts as a close-up
    "small_px": 48,          # below this a face is ignored
    "id_px": 90,             # below this width ArcFace is not trustworthy (a correct wide shot read 0.2): identity goes to the visual review
    "yaw_max": 0.38,         # a face turned further than this (nose offset / eye distance) is not measured: profiles score low for anyone
    "still_id": 0.58,        # a scene still must match the master at least this well before any video is made
    "still_candidates": 6,   # edits tried per still before it is flagged
    "takes": 6,              # video takes per shot before the shot is flagged for a human (was 2-3)
    "words": 0.80,           # Whisper character-overlap for spoken lines
    "tail_db": -32.0,        # last 0.12 s must be quieter than this (last word not cut off)
    "spike": 6.0,            # frame-difference spike factor that counts as a glitch
    "hands_per_person": 2,   # more visible hands than 2 per visible person = extra limb
    "hand_conf": 0.55,       # mean hand-landmark confidence below this = malformed hand suspect
    "hand_flicker": 0.45,    # share of sampled frames in which a hand that should be visible is lost
    "finger_ratio": (0.45, 2.3),  # plausible finger-length ratios relative to the middle finger / palm
    "costume_dist": 0.38,    # max colour-signature distance between a character's torso and the costume master
    "location_dist": 0.42,   # max background-signature distance between a still and its location master
    "scene_jump": 0.55,      # max background-signature distance between the first and last frame of a take
    "motion_min": 3.0,       # scare / action beats: mean frame difference must exceed this (no still flashes)
    "motion_peak": 6.0,      # ...and the peak must reach this. Measured: calm shots mean ~1.0 / peak 1.5-3, a clean lunge mean 4.1 / peak 7.5
    "arrival": 9.0,          # bridge shots: max difference between the take's last frame and the still it must end on
    "lunge_growth": 1.3,     # scare with an end frame: the face must end at least this much larger than it started
    # chained joins: B's first frames against A's last frames (ratios; 1.0 = identical), and the finished-file join check
    "handoff_sharp": (0.84, 1.18), "handoff_luma": (0.85, 1.18), "handoff_chroma": 1.5,      # brightness: sanity only, the edit levels it
    "scale_pair_m": 0.15, "scale_pair_flag_m": 0.09, "scale_ratio": (0.78, 1.28), "scale_pos": 0.08, "scale_room_m": 0.20, "scale_room_flag_m": 0.12,
    "body_size": (0.8, 1.2), "body_far": (0.68, 1.45), "body_pair": (0.8, 1.25),      # a figure against the layout's dummy; two figures against each other
    "start_pop_L": 14.0, "start_pop_C": 9.0, "pop_size": (0.72, 1.4), "size_jump": 1.6, "layout_size": (0.6, 1.6), "twin_sim": 0.34,      # presence: look and size right after the first frame, size from frame to frame, the same face twice      # proportions: people against each other and against the scaled layout
    "finish_id_drop": 0.05, "drift_pos": 0.02, "drift_size": (0.95, 1.05), "drift_face": (0.95, 1.05), "drift_face_note": 0.025, "drift_frame": (0.985, 1.015), "drift_frame_shift": 0.012, "lights_min_px": 20, "lights_dimmed": 0.5, "lights_dimmed_note": 0.2, "drift_luma": (0.88, 1.14), "drift_shape": 0.035, "drift_mouth": 0.5, "drift_lost": 0.1,      # finished clip against its own take
    "layout_match": 0.35, "layout_match_flag": 0.55,      # a take with a layout clip must follow its movement
    "join_ratio": 2.0, "join_sharp": 0.08, "join_luma": 0.03, "join_chroma": 0.8, "join_sound_db": 6.0,
}
