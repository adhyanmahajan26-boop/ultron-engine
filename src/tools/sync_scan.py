"""sync_scan.py CLIP.mp4 VOICE.wav OUTDIR [--shifts 0,0.04,0.08,0.16,0.29] [--fps 25]
Find the audio advance that puts a generated talking clip in sync, instead of assuming one.
For each shift it muxes CLIP's picture with VOICE advanced by that many seconds (negative = delayed) into a 25 fps copy and
scores it with SyncNet (LatentSync's eval, via lipsync.qa.syncnet_conf from the lipsync-backends work).
Pick the shift whose SyncNet offset is 0 (ties: higher confidence), then mux the final at 24 fps with that shift.

Measured (C0656, Nov 2026): LTX i2v and a2v both land at offset 0 with +0.08 s; the old "+0.29 s" rule was 5-6 frames late.
The mouth-vs-loudness lag metric overstates the lead because LTX opens the mouth on breaths before words.
Needs: ffmpeg; $ULTRON_LATENTSYNC_DIR (LatentSync checkout with checkpoints) and the lipsync package on PYTHONPATH
($ULTRON_ENGINE_SRC, default: this repo's src). Without them it still writes the shifted copies and says so."""
import sys, os, json, subprocess, argparse

ap = argparse.ArgumentParser(); ap.add_argument('clip'); ap.add_argument('voice'); ap.add_argument('outdir')
ap.add_argument('--shifts', default='0,0.04,0.08,0.16,0.29'); ap.add_argument('--fps', type=int, default=25)
A = ap.parse_args(); os.makedirs(A.outdir, exist_ok=True)
dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', A.clip],
                           capture_output=True, text=True).stdout.strip())

def mux(shift, out, fps):
    af = f"atrim=start={shift},asetpts=PTS-STARTPTS,apad" if shift >= 0 else f"adelay={int(round(-shift * 1000))},apad"
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', A.clip, '-i', A.voice, '-map', '0:v', '-map', '1:a',
                    '-filter:v', f'fps={fps}', '-c:v', 'libx264', '-crf', '14', '-preset', 'slow', '-pix_fmt', 'yuv420p',
                    '-af', af, '-t', str(dur), '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-movflags', '+faststart', out], check=True)

score = None
src = os.environ.get('ULTRON_ENGINE_SRC', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ls = os.environ.get('ULTRON_LATENTSYNC_DIR')
if ls:
    sys.path.insert(0, os.path.abspath(src))
    try:
        from lipsync import qa
        def score(p):
            cwd = os.getcwd(); os.chdir(ls)
            try: return qa.syncnet_conf(os.path.abspath(p))
            finally: os.chdir(cwd)
    except ImportError:
        score = None
rows = []
for s in [float(x) for x in A.shifts.split(',')]:
    out = os.path.join(A.outdir, f'scan_{s:+.2f}.mp4'); mux(s, out, A.fps)
    r = score(out) if score else None
    rows.append({'shift_s': s, 'file': out, 'syncnet': r}); print(json.dumps(rows[-1]))
if not score:
    print("SyncNet not available (set ULTRON_LATENTSYNC_DIR and put the lipsync package on ULTRON_ENGINE_SRC). "
          "Shifted copies are written; judge them by eye, and fall back to +0.08 s for LTX.")
json.dump(rows, open(os.path.join(A.outdir, 'sync_scan.json'), 'w'), indent=1)
