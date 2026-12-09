#!/usr/bin/env bash
# Bit-identity traces of the simulator for a tire-default change (2026-11-24, asym-track stream):
#   SIM=<sim checkout> scripts/asym/bitid_o3.sh <out_dir>
# Three 10 s ros2_sim runs on hall_oval_v1 with the built-in follower at 2 m/s, sensors imu only, seed 1, sim time:
#   none     : --dynamics physx --suspension real (no tire_model)          -> must not change
#   F        : + --o3 F (diff=offset given explicitly)                        -> must not change
#   pacejka  : + --tire-model pacejka (defaults)                              -> changes with the tire defaults
set -euo pipefail
OUT=$(realpath -m "${1:?out}"); mkdir -p "$OUT"
SIM=${SIM:?SIM checkout}
PY=${PY:-$(command -v python)}
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$SIM${PYTHONPATH:+:$PYTHONPATH}" UR_ISAAC_ASSETS=${UR_ISAAC_ASSETS:-${RACING_SIM_ASSETS:?UR_ISAAC_ASSETS (sim asset folder)}}
export RACING_SIM_ASSETS=$UR_ISAAC_ASSETS     # the name before UR-Isaac 0.2, for older sim checkouts
for v in none F pacejka; do
  case $v in none) X=();; F) X=(--o3 F);; pacejka) X=(--tire-model pacejka);; esac
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 "$PY" -B "$SIM/scripts/ros2_sim.py" --track hall_oval_v1 \
     --sensors imu --dynamics physx --suspension real "${X[@]}" --seed 1 --seconds 10 --autodrive 2 --time sim --domain 93 \
     --trace "$OUT/trace_$v.csv" --summary "$OUT/summary_$v.json" > "$OUT/log_$v.txt" 2>&1 || echo "[bitid] $v failed"
  echo "$v $(sha256sum "$OUT/trace_$v.csv" | cut -c1-16) $(wc -l < "$OUT/trace_$v.csv") lines"
done
