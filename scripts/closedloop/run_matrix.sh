#!/usr/bin/env bash
# All closed-loop runs of 2026-11-23-closedloop, one at a time: repeats x levels x cars.
#   scripts/closedloop/run_matrix.sh <results dir> [repeats] [levels] [cars]
# Each run: <results>/runs/<level>_<car>_r<k>/ (run_hall_stack.sh output). Waits for >= 6 GB free GPU memory first.
set -uo pipefail
R=${1:?results dir}
REPS=${2:-"1 2 3"}
LEVELS=${3:-"slow fast very_fast"}
CARS=${4:-"o3 physx"}
HERE=$(cd "$(dirname "$0")" && pwd)
declare -A DUR=([slow]=120 [fast]=70 [very_fast]=70)
for k in $REPS; do for lv in $LEVELS; do for car in $CARS; do
  out=$R/runs/${lv}_${car}_r$k
  [ -f "$out/sim_summary.json" ] && { echo "[matrix] skip $out (done)"; continue; }
  rm -rf "$out"
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge 6144 ] && break
    echo "[matrix] $(date +%T) GPU free ${free} MiB < 6 GB, waiting"; sleep 30
  done
  echo "[matrix] $(date +%T) start $out (GPU free ${free} MiB, load $(cut -d' ' -f1-3 /proc/loadavg))"
  OVERLAY=$R/overlay/$lv START=5.60,4.07,-1.88 CAR=$car SEED=$k \
    /usr/bin/time -v -o "$R/logs/${lv}_${car}_r$k.time" "$HERE/run_hall_stack.sh" "$out" "${DUR[$lv]}"
  grep -h '"rtf"' "$out/sim_summary.json" | head -1
done; done; done
echo "[matrix] $(date +%T) all done"
