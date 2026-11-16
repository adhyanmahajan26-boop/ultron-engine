"""3D Angle reshoot: get the same scene from another camera position by generating the STILL at the new angle first,
then animating that still with a simple move. Circling moves inside one LTX clip change the room and the face; a new
still does not have to survive a camera move.

usage: python -m cinema.angles still.png out.png --yaw -45 --pitch 20 [--distance closer|farther]
       [--subject "the young woman"] [--film <film folder> --char MEERA]   (identity is checked when a bible is given)
yaw: degrees the camera moves around the subject (negative = to the subject's left / screen right side seen).
pitch: degrees above (+) or below (-) eye level. 90 = top-down.
"""
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consistency import imagegen, faces  # noqa: E402

SIZES = ["1024x576", "1280x720", "1088x608"]


def position_phrase(yaw=0, pitch=0, distance=None):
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
    dp = {"closer": ", much closer to the subject", "farther": ", pulled back so more of the room is visible", None: "", "same": ""}[distance]
    return f"{yp}, {pp}{dp}"


def prompt(yaw=0, pitch=0, distance=None, subject="the person", extra="", keep=""):
    subject = subject[4:] if subject.lower().startswith("the ") else subject
    return (f"{keep} Keep the exact same scene: the same {subject} with the same face, hair, clothes and props, the same room, the same lighting and time of day. "
            f"Show this same moment from a new camera position: {position_phrase(yaw, pitch, distance)}. "
            f"Everything in the room stays where it is, seen from the new angle. {extra} Photorealistic cinematic film still, natural film grain.").replace("  ", " ").strip()


def reshoot(still, out, yaw=0, pitch=0, distance=None, subject="the person", extra="", gallery=None, char=None, need=0.5, tries=3, log=print, keep=""):
    """-> dict(path, prompt, sim). With a gallery + char the best candidate by identity is kept and `ok` says if it passed.
    Back and top-down views cannot show a face; identity is then reported as None and must be judged by eye."""
    still, out = pathlib.Path(still), pathlib.Path(out); pr = prompt(yaw, pitch, distance, subject, extra, keep)
    face_expected = abs(((yaw + 180) % 360) - 180) < 110 and pitch < 70
    best = None
    for n, size in enumerate(SIZES[:tries]):
        cand = out.with_name(f"{out.stem}.cand{n}.png")
        imagegen.edit([still], pr, cand, size=size, log=lambda *_: None)
        sim = None
        if gallery is not None and char and face_expected:
            fs = faces.detect(faces.read(cand)); sim = gallery.sim(fs[0]["emb"], char) if fs else 0.0
        log(f"[angle] cand{n} {size} identity {sim if sim is None else round(sim, 3)}")
        if best is None or (sim or 0) > (best[0] or 0):
            if best: best[1].unlink(missing_ok=True)
            best = (sim, cand)
        else:
            cand.unlink(missing_ok=True)
        if sim is None or sim >= need + 0.08:
            break
    best[1].replace(out)
    return {"path": str(out), "prompt": pr, "identity": None if best[0] is None else round(best[0], 3), "ok": best[0] is None or best[0] >= need,
            "note": "" if face_expected else "no face is visible from this position; check by eye"}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    def opt(name, default=None, cast=str):
        return cast(a[a.index(name) + 1]) if name in a else default
    gallery = None; keep = ""
    if opt("--film"):
        from consistency.bible import Bible
        b = Bible(opt("--film")); gallery = b.gallery()
        if opt("--char"):
            keep = b.chars[opt("--char")]["keep"]      # the character's locked identity sentence from the bible
    r = reshoot(a[0], a[1], opt("--yaw", 0, float), opt("--pitch", 0, float), opt("--distance"), opt("--subject", "the person"), gallery=gallery, char=opt("--char"), keep=keep)
    print(r)
