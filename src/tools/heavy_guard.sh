#!/bin/zsh
# usage: heavy_guard.sh [max_used_gb=55] [max_studio_gb=10]
#   -> exit 0 only if NO other heavy job is running and memory is safe. Run before every heavy job:  tools/heavy_guard.sh && <job>
# Heavy = LTX (generate / a2v / ic-lora), image models (mflux), LatentSync, SeedVR2, Blender renders, ComfyUI, HyperFrames render, local LLMs.
# Ollama.app is always running on the studio Mac: only a LOADED Ollama model counts (ollama ps), not the app.
# The studio MCP server may keep up to max_studio_gb resident (an idle ACE-Step holds about 6.6 GB).
max=${1:-55}; max_studio=${2:-10}
PAT="mflux-generate|ltx-2-mlx (generate|a2v|ic-lora)|scripts/lipsync.py|scripts/inference.py|lipsync/official_runner.py|lipsync/avatar_shim.py|hyperframes render|mlx_lm|llama-server|llama-cli|Blender -b|blender -b|render_mac\.py|render_frames\.py|render_shots\.py|bpy_render|inference_cli\.py|ComfyUI/main\.py"
OLLAMA=$(command -v ollama || echo /Applications/Ollama.app/Contents/Resources/ollama)
if [ -x "$OLLAMA" ]; then
  ol=$("$OLLAMA" ps 2>/dev/null | tail -n +2)
  if [ -n "$ol" ]; then echo "GUARD: Ollama has a model loaded -> NOT starting:"; echo "$ol"; exit 1; fi
fi
busy=$(pgrep -fl "$PAT" | grep -v pgrep | grep -v "$$" | cut -c1-80)
if [ -n "$busy" ]; then echo "GUARD: another heavy job is running -> NOT starting:"; echo "$busy"; exit 1; fi
loaded=$(curl -s -m 3 http://127.0.0.1:11234/v1/models 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin)['data'];print(int(sum(m.get('bytes_resident',0) for m in d)/1e9))" 2>/dev/null)
if [ -n "$loaded" ] && [ "$loaded" -gt "$max_studio" ]; then echo "GUARD: studio server holds ${loaded} GB of models -> call free_memory first"; exit 1; fi
used=$(vm_stat | awk '/page size/{ps=$8} /Pages active/{a=$3} /Pages wired/{w=$4} /occupied by compressor/{c=$5} END{printf "%d",(a+w+c)*ps/1e9}')
if [ "$used" -gt "$max" ]; then echo "GUARD: memory used ${used} GB > ${max} GB -> NOT starting"; exit 1; fi
echo "GUARD ok: no heavy job running, studio ${loaded:-0} GB, memory used ${used} GB"; exit 0
