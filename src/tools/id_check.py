"""id_check.py STILL.png CLIP.mp4 [REFERENCE.mp4|REF_DIR] -> ArcFace identity of a generated clip.
vs_still: every 5th frame against the first-frame still. vs_reference (optional): mean over frames of real footage
(or every image in a folder) - the fairer test, because the still itself is one frame.
Measured bands (M3 Ultra runs, Nov 2026): LTX i2v/a2v from a real still 0.82-0.86 mean vs the still; LatentSync on real
footage 0.89-0.94; a take whose mean is < 0.75 or whose p10 is < 0.70 nearly always looks like someone else."""
import sys, os, json, glob, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from faceapp import biggest_face

def emb(img):
    s = img if img.shape[1] <= 1100 else cv2.resize(img, (960, int(960 * img.shape[0] / img.shape[1])))
    f = biggest_face(s); return None if f is None else f.normed_embedding
def frames(path, step):
    c = cv2.VideoCapture(path); k = 0
    while True:
        ok, f = c.read()
        if not ok: return
        if k % step == 0: yield f
        k += 1
still = emb(cv2.imread(sys.argv[1]))
if still is None: raise SystemExit("no face in the still")
base = []
if len(sys.argv) > 3:
    ref = sys.argv[3]
    imgs = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(ref, '*')))] if os.path.isdir(ref) else list(frames(ref, 10))
    base = [e for e in (emb(i) for i in imgs if i is not None) if e is not None]
vs_s, vs_b, miss = [], [], 0
for f in frames(sys.argv[2], 5):
    e = emb(f)
    if e is None: miss += 1; continue
    vs_s.append(float(e @ still))
    if base: vs_b.append(float(np.mean([e @ b for b in base])))
r = lambda a: {'mean': round(float(np.mean(a)), 3), 'p10': round(float(np.percentile(a, 10)), 3), 'min': round(float(np.min(a)), 3)} if a else None
print(json.dumps({'vs_still': r(vs_s), 'vs_reference': r(vs_b), 'frames': len(vs_s), 'no_face_frames': miss}))
