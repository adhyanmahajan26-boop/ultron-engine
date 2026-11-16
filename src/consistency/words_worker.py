"""Whisper transcript of clips (runs in the avatar venv). usage: words_worker.py LANG clip [clip ...] -> JSON {clip: text}"""
import sys, json, os
from mlx_audio.stt.utils import load
m = load(os.environ["ULTRON_WHISPER"])
out = {}
for p in sys.argv[2:]:
    r = m.generate(p, language=sys.argv[1], word_timestamps=False)
    out[p] = (getattr(r, "text", "") or "").strip()
print("JSON:" + json.dumps(out, ensure_ascii=False))
