#!/bin/zsh
# usage: ltx_take.sh OUT_DIR NAME PROMPT_FILE STILL.png SEED W H FRAMES [extra ltx-2-mlx args...]
#   -> OUT_DIR/NAME.mp4, NAME.log, NAME.mem.tsv and one line in OUT_DIR/RESULTS.txt:
#      NAME rc=0 wall=590s sys_peak_used=72.5GB swap_peak=13.5GB proc_peak_footprint=51.5GB
# Waits for heavy_guard, samples memory every second, times the run. MODE defaults to --distilled.
# FRAMES must be 8k+1 (97 = 4 s, 121 = 5 s, 241 = 10 s at 24 fps). Do not pass --gemma.
# Env: ULTRON_LTX (folder holding ltx-2-mlx-xoc/ and pack/), LTX2_VAE_DECODE_BUDGET_GB (default 0.5: lower decode peak).
out_dir=${1:A}; name=$2; pf=${3:A}; still=${4:A}; seed=$5; W=$6; H=$7; F=$8; shift 8
HERE=${0:A:h}; LTX=${ULTRON_LTX:-@LTX@}   # @LTX@ is filled in by `ultron.py setup` when tools are rendered to runtime/tools
mkdir -p $out_dir; out=$out_dir/$name.mp4; log=$out_dir/$name.log; mem=$out_dir/$name.mem.tsv
until zsh $HERE/heavy_guard.sh 55 >> $log 2>&1; do sleep 20; done
python3 $HERE/memsample.py $mem & sp=$!
export LTX2_VAE_DECODE_BUDGET_GB=${LTX2_VAE_DECODE_BUDGET_GB:-0.5}
cd $LTX/ltx-2-mlx-xoc
t0=$(date +%s)
/usr/bin/time -l .venv/bin/ltx-2-mlx generate ${=MODE:---distilled} --model $LTX/pack \
  --prompt "$(cat $pf)" --image $still --height $H --width $W --frames $F --frame-rate 24 \
  --seed $seed "$@" -o $out >> $log 2>&1
rc=$?; kill $sp
peak=$(awk -F'\t' 'BEGIN{m=0}{if($2>m)m=$2}END{print m}' $mem); sw=$(awk -F'\t' 'BEGIN{m=0}{if($3>m)m=$3}END{print m}' $mem)
fp=$(grep "peak memory footprint" $log | awk '{printf "%.1f", $1/1e9}')
echo "$name rc=$rc wall=$(( $(date +%s)-t0 ))s sys_peak_used=${peak}GB swap_peak=${sw}GB proc_peak_footprint=${fp}GB" | tee -a $log $out_dir/RESULTS.txt
