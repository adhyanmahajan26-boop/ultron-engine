"""faceapp.py - one shared InsightFace (buffalo_l) loader for the QA tools in this folder.
Models are looked up under $ULTRON_INSIGHTFACE_ROOT (the folder that holds models/buffalo_l), default ~/.insightface.
CPU only on purpose: it runs beside a GPU job without touching unified memory much."""
import os

_APP = None


def face_app(det_size=640):
    global _APP
    if _APP is None:
        from insightface.app import FaceAnalysis
        root = os.path.expanduser(os.environ.get("ULTRON_INSIGHTFACE_ROOT", "~/.insightface"))
        _APP = FaceAnalysis(name="buffalo_l", root=root,
                            allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68", "recognition"],
                            providers=["CPUExecutionProvider"])
        _APP.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return _APP


def biggest_face(img):
    fs = face_app().get(img)
    return max(fs, key=lambda f: f.bbox[2] - f.bbox[0]) if fs else None
