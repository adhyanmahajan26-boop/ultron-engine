"""voice_unify.py OUTDIR REF_TAKE TAKE [TAKE...]   (takes: .mp4 or .wav)
Make several LTX speech takes sound like one speaker: extract each voice (mono 48 kHz), shift each to the common median
pitch (pyin f0, asetrate+atempo so timing is unchanged), then EQ-match each to the reference take (eqmatch.py).
Writes OUTDIR/<name>.wav (raw), <name>_p.wav (pitch-unified), <name>_pe.wav (final). Prints f0 and semitone shifts.
Afterwards: Whisper every _pe.wav and check the words (asr_words.py), and render the mix in 32-bit float with headroom
(LTX AAC voices peak above full scale; a 16-bit write clipped 2,345 samples on one ad)."""
import sys, os, json, subprocess, numpy as np, librosa
out, ref, takes = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
allt = list(dict.fromkeys([ref] + takes)); name = lambda p: os.path.splitext(os.path.basename(p))[0]
def sh(c): subprocess.run(c, check=True, capture_output=True)
med = {}
for t in allt:
    raw = f'{out}/{name(t)}.wav'; sh(['ffmpeg', '-y', '-v', 'error', '-i', t, '-vn', '-ac', '1', '-ar', '48000', '-c:a', 'pcm_f32le', raw])
    y, sr = librosa.load(raw, sr=16000)
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=420, sr=sr, frame_length=1024, hop_length=160)
    med[t] = float(np.nanmedian(f0[v]))
target = float(np.median(list(med.values()))); rep = {}
for t in allt:
    r = target / med[t]
    sh(['ffmpeg', '-y', '-v', 'error', '-i', f'{out}/{name(t)}.wav', '-af', f'asetrate={48000 * r:.1f},aresample=48000,atempo={1 / r:.5f}',
        '-ar', '48000', '-c:a', 'pcm_f32le', f'{out}/{name(t)}_p.wav'])
    rep[name(t)] = {'f0': round(med[t], 1), 'semitones': round(12 * np.log2(r), 2)}
for t in allt:
    sh([sys.executable, f'{here}/eqmatch.py', f'{out}/{name(t)}_p.wav', f'{out}/{name(ref)}_p.wav', f'{out}/{name(t)}_pe.wav'])
print(json.dumps({'target_f0': round(target, 1), 'takes': rep}, indent=1))
