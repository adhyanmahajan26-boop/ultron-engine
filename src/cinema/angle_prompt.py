"""Wording for a 3D Angle reshoot (pure text, no imports, so the web UI can use it without the vision stack)."""


def position_phrase(yaw=0, pitch=0, distance=None):
    """yaw: degrees the camera moves around the subject (negative = to the subject's left). pitch: degrees above (+)
    or below (-) eye level, 90 = top-down. distance: None | 'closer' | 'farther'."""
    y = ((yaw + 180) % 360) - 180; a = abs(y); side = "left" if y < 0 else "right"
    if a < 12: yp = "the camera stays in front of the subject"
    elif a < 65: yp = f"the camera has moved about {int(round(a / 5) * 5)} degrees around to the subject's {side}, a three-quarter view"
    elif a < 125: yp = f"the camera is now side-on, a full profile view from the subject's {side}"
    elif a < 165: yp = f"the camera is now behind the subject's {side} shoulder, looking past them"
    else: yp = "the camera is now directly behind the subject, looking at their back"
    if pitch >= 70: pp = "looking straight down from directly overhead"
    elif pitch >= 15: pp = f"raised above head height and looking down at about {int(round(pitch / 5) * 5)} degrees"
    elif pitch > -15: pp = "at eye level"
    elif pitch > -50: pp = "lowered to waist height and looking up"
    else: pp = "on the floor looking steeply up"
    dp = {"closer": ", much closer to the subject", "farther": ", pulled back so more of the room is visible"}.get(distance, "")
    return f"{yp}, {pp}{dp}"


def prompt(yaw=0, pitch=0, distance=None, subject="the person", extra="", keep=""):
    subject = subject[4:] if subject.lower().startswith("the ") else subject
    return (f"{keep} Keep the exact same scene: the same {subject} with the same face, hair, clothes and props, the same room, the same lighting and time of day. "
            f"Show this same moment from a new camera position: {position_phrase(yaw, pitch, distance)}. "
            f"Everything in the room stays where it is, seen from the new angle. {extra} Photorealistic cinematic film still, natural film grain.").replace("  ", " ").strip()


def face_expected(yaw=0, pitch=0):
    return abs(((yaw + 180) % 360) - 180) < 110 and pitch < 70
