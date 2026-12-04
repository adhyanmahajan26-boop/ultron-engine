#!/bin/zsh
# usage: heavy_run.sh LOG JOB.sh
# Run one heavy job when heavy_guard passes, taking turns fairly with other sessions on the same Mac:
#  - if this queue ran a job in the last 10 min, first give another waiting session a chance (watch 20 s for it to start),
#  - start the job, and if another heavy job started in the same 4 s, kill ours, log a collision and retry 15 s later.
# Exit code = the job's. A job that is not caught by the guard's pattern (e.g. a SeedVR2 run) can make itself visible by
# starting a marker process:  (exec -a 'ltx-2-mlx generate seedvr2-marker' sleep 100000) & mk=$!  ...  kill $mk
log=$1; job=$2; HERE=${0:A:h}; STATE=${ULTRON_QUEUE_STATE:-$HOME/.ultron/last_heavy_end}
mkdir -p ${STATE:h}
PAT="mflux-generate|ltx-2-mlx (generate|a2v|ic-lora)|scripts/lipsync.py|scripts/inference.py|lipsync/official_runner.py|lipsync/avatar_shim.py|hyperframes render|mlx_lm|llama-server|llama-cli"
busy(){ pgrep -fl "$PAT" | grep -v pgrep | grep -q .; }
last=$(cat $STATE 2>/dev/null || echo 0)
if [ $(( $(date +%s) - last )) -lt 600 ]; then
  seen=0; for i in {1..40}; do busy && { seen=1; break; }; sleep 0.5; done
  [ $seen = 1 ] && while busy; do sleep 0.5; done
fi
while true; do
  while busy; do sleep 0.3; done
  zsh $HERE/heavy_guard.sh 55 >/dev/null || { sleep 2; continue; }
  zsh $job > $log 2>&1 &
  me=$!; sleep 4
  mine=$(pgrep -P $me; echo $me)
  others=$(pgrep -fl "$PAT" | grep -v pgrep | cut -d" " -f1 | grep -v -x -F "$(echo $mine)")
  if [ -n "$others" ]; then pkill -P $me; kill $me 2>/dev/null; wait $me 2>/dev/null; echo "$(date +%T) collision, yielded" >> ${log}.collide; sleep 15; continue; fi
  wait $me; rc=$?; date +%s > $STATE; exit $rc
done
