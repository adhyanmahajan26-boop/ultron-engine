#!/bin/zsh
# usage: upscale_seedvr2.sh IN.mp4 OUT.mp4 RES MAXRES [BATCH] [extra inference_cli args...]
#   1080 pass:  upscale_seedvr2.sh shot_480p.mp4 shot_1080.mp4 1080 1920 93
#   4K pass:    upscale_seedvr2.sh shot_1080.mp4 shot_4k.mp4   2160 3840 37 --temporal_overlap 4
# SeedVR2 7B "sharp" fp16 on Apple Silicon (PyTorch MPS). Measured on the M3 Ultra: a 3-4 s vertical shot took
# 48-92 min per shot for the 4K pass. Long jobs: run through heavy_run.sh so nothing else starts beside it.
# Env: ULTRON_SEEDVR2 = checkout of the SeedVR2 inference CLI with its .venv and models/SEEDVR2 (default ~/ultron-work/seedvr2).
in=${1:A}; out=${2:A}; res=$3; maxres=$4; shift 4; batch=37
[ $# -gt 0 ] && { batch=$1; shift; }
SV=${ULTRON_SEEDVR2:-$HOME/ultron-work/seedvr2}
(exec -a 'ltx-2-mlx generate seedvr2-marker' sleep 100000) & mk=$!   # makes the run visible to heavy_guard / heavy_run
cd $SV && PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python inference_cli.py $in --output $out --output_format mp4 --video_backend ffmpeg \
  --model_dir ./models/SEEDVR2 --dit_model seedvr2_ema_7b_sharp_fp16.safetensors --resolution $res --max_resolution $maxres \
  --batch_size $batch --color_correction lab --seed 7 --vae_encode_tiled --vae_decode_tiled "$@"; rc=$?
kill $mk 2>/dev/null; exit $rc
