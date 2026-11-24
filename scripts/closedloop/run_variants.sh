#!/usr/bin/env bash
# Closed-loop runs of car variants at one level (2026-11-23, S4), one at a time:
#   scripts/closedloop/run_variants.sh <results dir> <overlay root> <level> "<reps>" name|CAR|CMAP|SIM_ARGS ...
# e.g. o3_steer|o3|car|--steer-actuator fitted     o3_nomap|o3|none|
# Each run: <results>/runs/<level>_<name>_r<k>/ (run_hall_stack.sh output). Waits for >= 6 GB free GPU memory first.
set -uo pipefail
R=${1:?results dir}; OV=${2:?overlay root}; LV=${3:?level}; REPS=${4:?reps}; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
declare -A DUR=([slow]=120 [fast]=70 [very_fast]=70)
mkdir -p "$R/runs" "$R/logs"
for k in $REPS; do for spec in "$@"; do
  IFS='|' read -r name car cmap simargs <<< "$spec"
  out=$R/runs/${LV}_${name}_r$k
  [ -f "$out/sim_summary.json" ] && { echo "[variants] skip $out (done)"; continue; }
  rm -rf "$out"
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6144 ] && break
    echo "[variants] $(date +%T) GPU free ${free} MiB < 6 GB, waiting"; sleep 30
  done
  echo "[variants] $(date +%T) start $out car=$car cmap=$cmap sim_args=[$simargs] (GPU free ${free} MiB, load $(cut -d' ' -f1-3 /proc/loadavg))"
  OVERLAY=$OV/$LV START=5.60,4.07,-1.88 CAR=$car CMAP=$cmap SEED=$k SIM_ARGS="$simargs" \
    /usr/bin/time -v -o "$R/logs/${LV}_${name}_r$k.time" "$HERE/run_hall_stack.sh" "$out" "${DUR[$LV]}"
  grep -h '"rtf"' "$out/sim_summary.json" | head -1
done; done
echo "[variants] $(date +%T) all done"
