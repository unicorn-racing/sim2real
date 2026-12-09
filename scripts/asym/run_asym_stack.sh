#!/usr/bin/env bash
# The whole racestack pipeline on hall_asym_v1 through the sim CLI (ur-isaac stack all = mapping, map clean-up, raceline,
# overlay, race 1), then more races on the same overlay (ur-isaac stack race). Real time: racestack ignores use_sim_time.
# Same order as the 2026-11-24 asym-track runs; here also with a chosen slam_node build (SLAM_BUILD) and IMU mapping (MAP_IMU).
#
#   SIM=<sim checkout> RACESTACK=<racestack checkout> PY=<Isaac env python> UR_ISAAC_ASSETS=<sim-assets> \
#     scripts/asym/run_asym_stack.sh <out_dir>
#
# Environment: SLAM_BUILD, MAP_IMU, LOCALIZE_ON (passed to sim's scripts/fullstack/*), RACES (extra race seeds, default "2 3"),
#   SKIP_ALL=1 (only the extra races), RACE_S (default 130), MAXLOAD (wait until the 1-min load is below it, default 8),
#   SENSORS (default scan,imu: racestack does not subscribe to the Mid-360, and it costs real time), TRACK, MAP, DOMAIN.
# Writes <out_dir>/run_all.out with load and GPU memory at every step.
set -u
R=$(realpath -m "${1:?out dir}"); mkdir -p "$R"
SIM=${SIM:?SIM checkout}
export PYTHONPATH=$SIM${PYTHONPATH:+:$PYTHONPATH} OMNI_KIT_ACCEPT_EULA=YES UR_ISAAC_ASSETS=${UR_ISAAC_ASSETS:-${RACING_SIM_ASSETS:?sim-assets folder (UR_ISAAC_ASSETS)}}
export RACING_SIM_ASSETS=$UR_ISAAC_ASSETS     # the name before UR-Isaac 0.2, for older sim checkouts
export RACESTACK=${RACESTACK:?racestack checkout} PY=${PY:?Isaac env python}
export PATH=$(dirname "$PY"):$PATH
export TRACK=${TRACK:-hall_asym_v1} MAP=${MAP:-hall_asym_slam} DOMAIN=${DOMAIN:-61} SENSORS=${SENSORS:-scan,imu}
export SLAM_BUILD=${SLAM_BUILD:-} MAP_IMU=${MAP_IMU:-0} LOCALIZE_ON=${LOCALIZE_ON:-pbstream}
cd "$SIM"
wait_load() { for _ in $(seq 1 180); do l=$(cut -d" " -f1 /proc/loadavg); [ "${l%.*}" -lt "${MAXLOAD:-8}" ] && return 0; sleep 10; done; }
log() { echo "[$(date +%T)] $* | load $(cut -d' ' -f1-3 /proc/loadavg) | gpu free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)" | tee -a "$R/run_all.out"; }
log "start SLAM_BUILD=${SLAM_BUILD:-racestack} MAP_IMU=$MAP_IMU LOCALIZE_ON=$LOCALIZE_ON SENSORS=$SENSORS TRACK=$TRACK"
if [ "${SKIP_ALL:-0}" != 1 ]; then
  wait_load; log "stack all"
  "$PY" -m ur_isaac.cli stack all "$R/run" "${RACE_S:-130}" > "$R/run_stack_all.log" 2>&1; log "stack all exit $?"
fi
M=/overlay/share/stack_master/maps/$MAP
if [ -f "$R/run/overlay/share/stack_master/maps/$MAP/$MAP.pbstream" ] && [ "$LOCALIZE_ON" != raw ]; then SM=$M/$MAP.pbstream; else SM=$M/${MAP}_raw.yaml; fi
for k in ${RACES:-2 3}; do
  wait_load; log "race $k (map $(basename "$SM"))"
  SEED=$k OVERLAY=$R/run/overlay SLAM_MAP=$SM "$PY" -m ur_isaac.cli stack race "$R/run/d_race$k" "${RACE_S:-130}" \
     > "$R/run_race$k.log" 2>&1; log "race $k exit $?"
done
log done
