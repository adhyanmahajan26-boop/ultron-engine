"""sharpness.py VIDEO x0,y0,x1,y1 [--frames 0,24,48] [--size 1088x1920]
Detail metrics for an upscale or restore A/B (all clips scaled to --size first, so numbers compare):
  sharp   = mean Laplacian variance inside the box on the listed frames (higher = more fine detail)
  flicker = mean frame-to-frame change of the high-frequency layer inside the box (higher = boiling texture;
            a camera move of big shapes does not count). An upscale that raises sharp but also raises flicker a lot
            is inventing detail per frame: reject it.
Importable: lapvar(img, box), frames(path, idx, size), flicker(path, box, size)."""
import sys, cv2, numpy as np

def _fit(f, size):
    return f if (f.shape[1], f.shape[0]) == size else cv2.resize(f, size, interpolation=cv2.INTER_LANCZOS4)
def lapvar(img, box):
    x0, y0, x1, y1 = box; g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())
def frames(path, idx, size=(1088, 1920)):
    c = cv2.VideoCapture(path); k = 0; want = set(idx); got = {}
    while len(got) < len(want):
        ok, f = c.read()
        if not ok: break
        if k in want: got[k] = _fit(f, size)
        k += 1
    return [got[i] for i in idx if i in got]
def flicker(path, box, size=(1088, 1920)):
    c = cv2.VideoCapture(path); prev = None; d = []; x0, y0, x1, y1 = box
    while True:
        ok, f = c.read()
        if not ok: break
        g = cv2.cvtColor(_fit(f, size)[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        hf = g - cv2.GaussianBlur(g, (0, 0), 3)
        if prev is not None: d.append(float(np.abs(hf - prev).mean()))
        prev = hf
    return float(np.mean(d)) if d else 0.0
if __name__ == '__main__':
    a = sys.argv; box = [int(v) for v in a[2].split(',')]
    idx = [int(v) for v in (a[a.index('--frames') + 1] if '--frames' in a else '0,24,48').split(',')]
    size = tuple(int(v) for v in (a[a.index('--size') + 1] if '--size' in a else '1088x1920').split('x'))
    fr = frames(a[1], idx, size)
    print({'video': a[1], 'sharp': round(float(np.mean([lapvar(f, box) for f in fr])), 1), 'flicker': round(flicker(a[1], box, size), 3)})
