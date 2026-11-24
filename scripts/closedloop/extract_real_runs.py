"""Read the 2026-11-11 stack-driven runs (ROS1 bags, read only) into small npz + json for the closed-loop comparison.

    ~/miniforge3/envs/rsim/bin/python -I scripts/closedloop/extract_real_runs.py OUTDIR RUN [RUN ...]

Per run: /car_state/odom (what the stack drove on: GLIM /glim_ros/base_odom flattened to 2D by the car's odom_flatten_2d),
the stack command (/vesc/high_level/ackermann_cmd_mux/input/nav_1) and the mux output, /lap_data, /l1_distance,
/state_machine, the first /global_waypoints_scaled, and the dynamic-reconfigure values of the controller, the speed
sectors and the state machine. The bags are opened read only.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

ROOT = Path(os.path.expanduser("~/Dataset/Learning_based_io"))
TOPICS = {
    "/car_state/odom": "odom", "/vesc/high_level/ackermann_cmd_mux/input/nav_1": "nav",
    "/vesc/low_level/ackermann_cmd_mux/output": "mux", "/lap_data": "lap", "/l1_distance": "l1",
    "/state_machine": "state", "/global_waypoints_scaled": "gw", "/dyn_controller/parameter_updates": "p_ctrl",
    "/dyn_sector_speed/parameter_updates": "p_speed", "/dyn_statemachine/parameter_updates": "p_sm",
    "/vesc/commands/servo/position": "servo", "/vesc/commands/motor/speed": "erpm",
}


def yaw_of(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def extract(run: str, out: Path) -> dict:
    ts = get_typestore(Stores.ROS1_NOETIC)
    bag = ROOT / run.rsplit("_", 1)[0] / f"{run}.bag"
    rows = {k: [] for k in ("odom", "nav", "mux", "lap", "l1", "servo", "erpm")}
    states: dict = {}
    params: dict = {}
    gw = None
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic in TOPICS]
        for c in conns:
            ts.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        for c, t, raw in r.messages(connections=conns):
            k = TOPICS[c.topic]
            m = ts.deserialize_ros1(raw, c.msgtype)
            tb = t * 1e-9
            if k == "odom":
                h = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                p, tw = m.pose.pose, m.twist.twist
                rows["odom"].append([h, p.position.x, p.position.y, yaw_of(p.orientation), tw.linear.x, tw.linear.y,
                                     tw.angular.z])
            elif k in ("nav", "mux"):
                rows[k].append([tb, m.drive.speed, m.drive.steering_angle])
            elif k == "lap":
                rows["lap"].append([tb, m.lap_count, m.lap_time, m.average_lateral_error_to_global_waypoints,
                                    m.max_lateral_error_to_global_waypoints])
            elif k == "l1":
                rows["l1"].append([tb, float(getattr(m, "data", np.nan))])
            elif k in ("servo", "erpm"):
                rows[k].append([tb, float(m.data)])
            elif k == "state":
                states[m.data] = states.get(m.data, 0) + 1
            elif k == "gw" and gw is None:
                gw = np.array([[w.s_m, w.x_m, w.y_m, w.psi_rad, w.kappa_radpm, w.vx_mps, w.d_left, w.d_right]
                               for w in m.wpnts])
            elif k.startswith("p_"):
                params[k[2:]] = {**{x.name: x.value for x in m.doubles}, **{x.name: x.value for x in m.ints},
                                 **{x.name: x.value for x in m.bools}}
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}
    arr["gw"] = gw
    np.savez_compressed(out / f"{run}.npz", **arr)
    meta = {"run": run, "bag": str(bag), "n": {k: len(v) for k, v in rows.items()}, "states": states, "params": params,
            "columns": {"odom": "t_header,x,y,yaw,vx,vy,wz", "nav/mux": "t_bag,speed,steer", "lap": "t_bag,count,time,avg_lat,max_lat",
                        "gw": "s,x,y,psi,kappa,vx,d_left,d_right", "servo/erpm": "t_bag,value"}}
    json.dump(meta, open(out / f"{run}.json", "w"), indent=1)
    return meta


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for run in sys.argv[2:]:
        m = extract(run, out)
        print(run, m["n"], m["states"])
