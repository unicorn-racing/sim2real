#!/usr/bin/env bash
# The Rust racing stack (unicorn-rs, Docker) driving the Isaac car in the 11-11 hall with the car's 11-11 setup.
#
#   OVERLAY=<prefix from make_stack_overlay.py> START=x,y,yaw scripts/closedloop/run_hall_stack.sh <out_dir> [seconds]
#
# Environment:
#   OVERLAY   ament prefix with share/stack_master (map kd_1111_v1, the car's controller and state machine values)
#   START     start pose of base_link in the floor frame F (= the stack's map frame to < 1 cm)
#   CAR       o3 (tire_model pacejka, SRC_dw) | physx (PhysX friction, SRC_dw)        (default o3)
#   SENSORS   sensors the simulator publishes                                         (default scan,mid360,imu: the 11-11 car had no camera)
#   SEED      simulator seed                                                         (default 0)
#   CMAP      --command-map of ros2_sim.py: car (default) | none (the Ackermann command is the wheel target)
#   SIM_ARGS  extra arguments for scripts/ros2_sim.py
#   LAUNCH_ARGS extra arguments for race_sim.launch.xml
#   DOMAIN    ROS_DOMAIN_ID (default 93)    PY  python of the Isaac env    PROJECT  checkout holding unicorn-rs
# The simulator writes trace.csv (20 Hz), sim_summary.json, sim.log; the stack scenario.json, launch.log.
set -euo pipefail
OUT=${1:?out dir}
DUR=${2:-60}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PROJECT=${PROJECT:-$HOME/unicorn_rust_project}
PY=${PY:-$HOME/miniforge3/envs/racing-sim/bin/python}   # the env of sim/install.sh
DOMAIN=${DOMAIN:-93}
SENSORS=${SENSORS:-scan,mid360,imu}
CAR=${CAR:-o3}
CMAP=${CMAP:-car}
CMAP_ARGS="--command-map car"; [ "$CMAP" = none ] && CMAP_ARGS=""
SEED=${SEED:-0}
: "${OVERLAY:?OVERLAY not set}" "${START:?START not set}"
MAPYAML=$OVERLAY/share/stack_master/maps/kd_1111_v1/kd_1111_v1.yaml
mkdir -p "$OUT"
NAME=rsim-closedloop-$$
case "$CAR" in
  o3) CAR_ARGS="--tire-model pacejka --tire normal --tire-options substeps=1" ;;
  physx) CAR_ARGS="" ;;
  *) echo "CAR must be o3 or physx"; exit 2 ;;
esac

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  [ -n "${SIM_PID:-}" ] && kill "$SIM_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/scripts/ros2_sim.py" \
  --world hall_v1_flat --map "$MAPYAML" --start "$START" \
  --scan-topic /scan_raw --initialpose-topic /sim/initialpose \
  --sensors "$SENSORS" --dynamics physx --suspension real $CAR_ARGS \
  --scan-like-real v3 --imu-noise cv7 $CMAP_ARGS --imu-frame car \
  --domain "$DOMAIN" --seed "$SEED" --seconds "$((DUR + 40))" \
  --trace "$OUT/trace.csv" --summary "$OUT/sim_summary.json" ${SIM_ARGS:-} > "$OUT/sim.log" 2>&1 &
SIM_PID=$!
echo "[run] simulator pid $SIM_PID (log: $OUT/sim.log)"
for _ in $(seq 1 300); do
  grep -q "\[ros2_sim\] ready" "$OUT/sim.log" 2>/dev/null && break
  kill -0 "$SIM_PID" 2>/dev/null || { echo "[run] simulator exited early"; tail -20 "$OUT/sim.log"; exit 1; }
  sleep 1
done
grep "\[ros2_sim\] ready" "$OUT/sim.log" >/dev/null || { echo "[run] simulator did not become ready"; exit 1; }

docker run --rm --name "$NAME" --init --network host --ipc host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID="$DOMAIN" -e ROS_LOG_DIR=/tmp/roslog \
  -v "$PROJECT:/work:ro" -v "$OVERLAY:/overlay:ro" -v "$OUT:/out" -w /work/unicorn-rs unicorn-rust:jazzy bash -c '
    source /opt/ros/jazzy/setup.bash; source ros/.msgs/install/setup.bash
    export AMENT_PREFIX_PATH=/overlay:/work/unicorn-rs/ros/.install:$AMENT_PREFIX_PATH
    exec python3 ros/run_scenario.py --duration '"$DUR"' --out /out/scenario.json --log /out/launch.log \
      --map kd_1111_v1 --args map:=kd_1111_v1 sim_backend:=isaac mux:=simple_mux_node '"${LAUNCH_ARGS:-}"'' \
  > "$OUT/scenario.log" 2>&1 || true

kill "$SIM_PID" 2>/dev/null || true
wait "$SIM_PID" 2>/dev/null || true
SIM_PID=
grep "\[ros2_sim\] t=\|\[ros2_sim\] done" "$OUT/sim.log" | tail -4
echo "[run] results in $OUT"
