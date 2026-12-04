"""eqmatch.py SRC.(mp4|wav) REF.wav OUT.wav -> SRC with a smoothed long-term-spectrum match to REF (±5 dB, 1/3-oct smoothing), mono 48 kHz,
written as 32-bit float so loud LTX voices (peaks above full scale) never clip; apply headroom at the mix.
No pitch or timing change (pure linear-phase-ish STFT gain)."""
import sys, subprocess, numpy as np
from scipy.signal import stft, istft
def load(p):
    return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vn', '-ac', '1', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).astype(np.float64)
src, ref = load(sys.argv[1]), load(sys.argv[2]); N = 2048
def ltas(x):
    f, t, Z = stft(x, 48000, nperseg=N); P = np.abs(Z) ** 2; e = P.sum(0); keep = e > np.percentile(e, 40)
    return f, P[:, keep].mean(1) + 1e-12
f, Ps = ltas(src); _, Pr = ltas(ref)
g = 10 * np.log10(Pr / Ps)
# 1/3-octave smoothing in log-frequency
gs = np.zeros_like(g)
for i, fi in enumerate(f):
    lo, hi = fi / 2 ** (1 / 6), fi * 2 ** (1 / 6); m = (f >= lo) & (f <= hi)
    gs[i] = g[m].mean() if m.any() else g[i]
gs -= np.average(gs[(f > 300) & (f < 3000)])       # keep overall level, loudness is matched later
gs = np.clip(gs, -5, 5); gs[f < 80] = np.minimum(gs[f < 80], 0); gs[f > 14000] = 0
_, _, Z = stft(src, 48000, nperseg=N); Z *= (10 ** (gs / 20))[:, None]
_, y = istft(Z, 48000, nperseg=N); y = y[:len(src)].astype(np.float32)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', '48000', '-ac', '1', '-i', '-', '-c:a', 'pcm_f32le', sys.argv[3]], input=y.tobytes(), check=True)
print(sys.argv[1].split('/')[-1], 'max boost %.1f dB, max cut %.1f dB' % (gs.max(), gs.min()))
