"""Build an ament overlay prefix that gives the Rust stack (unicorn-rs) the 2026-11-11 setup without changing the stack.

    ~/miniforge3/envs/rsim/bin/python -I scripts/closedloop/make_stack_overlay.py OUT_PREFIX --level slow|fast|very_fast \
        --real-json <results>/real/<run>.json

OUT_PREFIX/share/stack_master is a copy of unicorn-rs/ros/.install/share/stack_master (config, launch, scripts; maps only
the one below) plus the ament marker, so `find-pkg-share stack_master` and every node's AMENT_PREFIX_PATH lookup find it
first when OUT_PREFIX is put in front of AMENT_PREFIX_PATH. Changes against the stack's own share:

* maps/kd_1111_v1/: the car's map of 2026-11-11 (the virtual track: driven path +- 1 m, Learning_based_io/track/kd_1111_v1),
  its global_waypoints.json (converted to the ROS 2 message JSON: stamps {sec, nanosec}, no header seq, the ROS 2 Marker fields) with the raceline speeds (iqp and shortest path) multiplied by the run's speed scaling
  (min(sector scaling, global_limit), as the car's vel_scaler: 0.4 / 1.0 / 1.3), and speed_scaling.yaml with every
  scaling 1.0 (the Rust sector_tuner multiplies its own copy again every tick unless fix_sector_compounding is on; with
  1.0 that is harmless), ot_sectors.yaml with the car's sector bounds. ROS 2 parameter-file layout.
* config/controller.yaml: the car's /dyn_controller values for every parameter the Rust L1 controller has, and
  wheelbase 0.333 (the car's /vesc/wheelbase; the Rust default is 0.321).
* config/state_machine_params.yaml: the car's /dyn_statemachine values that exist in the Rust state machine
  (force_GBTRACK true, ftg_speed_mps 0.5, ftg_timer_sec 0.7, ...).
Everything that was changed is listed in OUT_PREFIX/overlay.json.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

SRC = Path(os.path.expanduser("~/unicorn_rust_project/unicorn-rs/ros/.install/share/stack_master"))
TRACK = Path(os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1"))
MAP = "kd_1111_v1"


def ros2_json(x):
    """ROS 1 message JSON -> ROS 2: stamps/durations {secs, nsecs} -> {sec, nanosec}, header seq dropped."""
    if isinstance(x, list):
        return [ros2_json(v) for v in x]
    if isinstance(x, dict):
        if set(x) == {"secs", "nsecs"}:
            return {"sec": x["secs"], "nanosec": x["nsecs"]}
        out = {k: ros2_json(v) for k, v in x.items() if k != "seq"}
        if {"ns", "id", "type", "action"} <= set(out):       # visualization_msgs/Marker: the ROS 2 fields it lacks
            for k, v in MARKER_ROS2_DEFAULTS.items():
                out.setdefault(k, json.loads(json.dumps(v)))
        return out
    return x


MARKER_ROS2_DEFAULTS = {
    "frame_locked": False, "points": [], "colors": [], "texture_resource": "",
    "texture": {"header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""}, "format": "", "data": []},
    "uv_coordinates": [], "text": "", "mesh_resource": "", "mesh_file": {"filename": "", "data": []},
    "mesh_use_embedded_materials": False,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--real-json", required=True, help="extract_real_runs.py json of a run of this level (its parameters)")
    a = ap.parse_args()
    meta = json.load(open(a.real_json))
    P = meta["params"]
    out = Path(a.out)
    share = out / "share" / "stack_master"
    if share.exists():
        shutil.rmtree(share)
    share.mkdir(parents=True)
    for name in ("config", "launch", "scripts"):
        shutil.copytree(SRC / name, share / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("package.xml", "CMakeLists.txt"):
        shutil.copy2(SRC / name, share / name)
    marker = out / "share" / "ament_index" / "resource_index" / "packages"
    marker.mkdir(parents=True, exist_ok=True)
    (marker / "stack_master").write_text("")
    changes = {}

    # --- map folder
    md = share / "maps" / MAP
    md.mkdir(parents=True)
    shutil.copy2(TRACK / f"{MAP}.png", md / f"{MAP}.png")
    shutil.copy2(TRACK / f"{MAP}.yaml", md / f"{MAP}.yaml")
    sp = P["speed"]
    n_sec = sum(1 for k in sp if k.startswith("Sector"))
    scal = [min(max(sp[f"Sector{i}"], 0.0), sp["global_limit"]) for i in range(n_sec)]
    if len(set(scal)) != 1:
        raise SystemExit(f"sector scalings differ ({scal}); this builder only bakes a uniform scaling")
    k = scal[0]
    wp = json.load(open(TRACK / "global_waypoints.json"))
    for key in ("global_traj_wpnts_iqp", "global_traj_wpnts_sp"):
        for w in wp[key]["wpnts"]:
            w["vx_mps"] = w["vx_mps"] * k
    wp = ros2_json(wp)
    json.dump(wp, open(md / "global_waypoints.json", "w"))
    changes["waypoint_speed_scale"] = k
    sec_src = yaml.safe_load(open(TRACK / "speed_scaling.yaml"))
    sec = {"save_params": False, "global_limit": 1.0, "n_sectors": sec_src["n_sectors"]}
    for i in range(sec_src["n_sectors"]):
        s = dict(sec_src[f"Sector{i}"])
        s["scaling"] = 1.0
        sec[f"Sector{i}"] = s
    yaml.safe_dump({"speed_sector_tuner": {"ros__parameters": sec}}, open(md / "speed_scaling.yaml", "w"), sort_keys=False)
    ot = yaml.safe_load(open(TRACK / "ot_sectors.yaml"))
    yaml.safe_dump({"ot_sector_tuner": {"ros__parameters": {"save_params": False, **ot}}}, open(md / "ot_sectors.yaml", "w"),
                   sort_keys=False)

    # --- controller
    cy = yaml.safe_load(open(SRC / "config" / "controller.yaml"))
    cp = cy["controller_manager"]["ros__parameters"]
    ctrl = {}
    for name, val in P["ctrl"].items():
        if name in cp and name != "save_params" and cp[name] != val:
            ctrl[name] = [cp[name], val]
            cp[name] = val
    ctrl["wheelbase"] = [None, 0.333]
    cp["wheelbase"] = 0.333
    yaml.safe_dump(cy, open(share / "config" / "controller.yaml", "w"), sort_keys=False)
    changes["controller"] = ctrl
    changes["controller_car_only"] = {n: v for n, v in P["ctrl"].items() if n not in cp}

    # --- state machine
    sy = yaml.safe_load(open(SRC / "config" / "state_machine_params.yaml"))
    smp = sy["state_machine"]["ros__parameters"]
    sm = {}
    for name, val in P["sm"].items():
        if name in smp and name != "save_params" and smp[name] != val:
            sm[name] = [smp[name], val]
            smp[name] = val
    yaml.safe_dump(sy, open(share / "config" / "state_machine_params.yaml", "w"), sort_keys=False)
    changes["state_machine"] = sm
    changes["state_machine_car_only"] = {n: v for n, v in P["sm"].items() if n not in smp}
    changes["source_run"] = meta["run"]
    json.dump(changes, open(out / "overlay.json", "w"), indent=1)
    print(json.dumps(changes, indent=1))


if __name__ == "__main__":
    main()
