"""Drive a RacingSim car on flat ground and report whether it behaves as a car: mass as authored, rest pose, suspension at
rest, straight-line speed, low-speed yaw rate against the kinematic v tan(delta) / L, and body roll / pitch per m/s^2.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=<sim> python scripts/car/check_car.py --chassis carbon --out <dir> [--device cpu]

Phases (each from rest at the origin): settle (2 s, no command), straight (2 m/s, 4 s), turns (1.0 / 2.0 / 3.0 m/s at a
steering command of 0.15 rad, 6 s each; the last 2 s averaged), braking (3 m/s -> 0). Writes <dir>/check.json and a trace
(t, x, y, yaw, vx, vy, wz, roll, pitch, z, sliders) per phase in check.npz. Flat ground with RacingSim's ground friction.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--chassis", default="carbon"); ap.add_argument("--out", required=True)
ap.add_argument("--suspension", default="real")
add_launcher_args(ap)
args = ap.parse_args()
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"


def main():
    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg, _torch

    os.makedirs(args.out, exist_ok=True)
    cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", sensors=(), chassis=args.chassis, suspension=args.suspension), sim)
        sim.reset()
        rs.start()
        car = rs.car
        names = list(rs.robot.joint_names)
        sus = [names.index(n) for n in getattr(car, "SUSPENSION_JOINTS", ()) if n in names]
        out = {"chassis": args.chassis, "joints": names, "bodies": list(rs.robot.body_names)}
        try:
            m = rs.robot.root_view.get_masses()
            m = (m.torch if hasattr(m, "torch") else torch.as_tensor(m)).reshape(-1).cpu().numpy()
            out["body_masses_kg"] = dict(zip(rs.robot.body_names, [round(float(v), 4) for v in m]))
            out["total_mass_kg"] = round(float(m.sum()), 4)
        except Exception as e:   # noqa: BLE001
            out["mass_error"] = repr(e)

        def state():
            p = _torch(rs.robot.data.root_link_pos_w)[0].cpu().numpy()
            qx, qy, qz, qw = (float(v) for v in _torch(rs.robot.data.root_link_quat_w)[0])
            roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            v = _torch(rs.robot.data.root_link_lin_vel_b)[0].cpu().numpy()
            w = _torch(rs.robot.data.root_link_ang_vel_b)[0].cpu().numpy()
            jp = _torch(rs.robot.data.joint_pos)[0].cpu().numpy()
            return [rs.time, float(p[0]), float(p[1]), yaw, float(v[0]), float(v[1]), float(w[2]), roll, pitch, float(p[2])] + \
                [float(jp[i]) for i in sus]

        traces = {}

        def run(name, speed, steer, seconds):
            rs.reset((0.0, 0.0, 0.0))
            rs.set_command(0.0, 0.0)
            for _ in range(int(1.0 / rs.dt)):
                rs.step()
            rs.set_command(speed, steer)
            rows = []
            for k in range(int(seconds / rs.dt)):
                rs.step()
                if k % 4 == 0:
                    rows.append(state())
            traces[name] = np.array(rows)
            return traces[name]

        tr = run("settle", 0.0, 0.0, 2.0)
        last = tr[-40:]
        out["settle"] = {"base_z_m": round(float(last[:, 9].mean()), 5), "roll_deg": round(math.degrees(last[:, 7].mean()), 3),
                         "pitch_deg": round(math.degrees(last[:, 8].mean()), 3),
                         "sliders_mm": [round(1000 * float(last[:, 10 + i].mean()), 2) for i in range(len(sus))],
                         "z_drift_mm_last_s": round(1000 * float(np.ptp(tr[-50:, 9])), 3)}
        tr = run("straight", 2.0, 0.0, 4.0)
        acc = np.gradient(tr[:, 4], tr[:, 0])
        sel = (tr[:, 0] - tr[0, 0] > 0.1) & (tr[:, 4] < 1.6)
        out["straight"] = {"vx_end": round(float(tr[-20:, 4].mean()), 3), "vy_end": round(float(tr[-20:, 5].mean()), 4),
                           "steady_accel": round(float(acc[sel].mean()), 2) if sel.any() else None,
                           "steady_squat_pitch_deg": round(math.degrees(float(tr[sel, 8].mean())), 3) if sel.any() else None,
                           "heading_drift_deg": round(math.degrees(float(tr[-1, 3] - tr[0, 3])), 3),
                           "peak_accel": round(float(acc.max()), 2),
                           "pitch_at_peak_accel_deg": round(math.degrees(float(tr[int(acc.argmax()), 8])), 3)}
        out["turns"] = []
        for v in (1.0, 2.0, 3.0):
            tr = run(f"turn_{v:g}", v, 0.15, 6.0)
            s = tr[tr[:, 0] > tr[-1, 0] - 2.0]
            vx, wz, roll = float(s[:, 4].mean()), float(s[:, 6].mean()), float(s[:, 7].mean())
            ay = vx * wz
            out["turns"].append({"cmd_speed": v, "vx": round(vx, 3), "yaw_rate": round(wz, 4),
                                 "kinematic_yaw_rate": round(vx * math.tan(0.15) / car.WHEELBASE, 4),
                                 "lateral_accel": round(ay, 3), "roll_deg": round(math.degrees(roll), 3),
                                 "roll_per_ms2_deg": round(math.degrees(roll) / ay, 4) if abs(ay) > 0.05 else None,
                                 "vy": round(float(s[:, 5].mean()), 4)})
        tr = run("brake", 3.0, 0.0, 3.0)
        rs.set_command(0.0, 0.0)
        rows = []
        for k in range(int(2.0 / rs.dt)):
            rs.step()
            if k % 4 == 0:
                rows.append(state())
        b = np.array(rows); acc = np.gradient(b[:, 4], b[:, 0])
        sel = (b[:, 0] - b[0, 0] > 0.1) & (b[:, 4] > 0.3)            # steady part of the stop (after the step, still moving)
        dec, pit = float(-acc[sel].mean()), math.degrees(float(b[sel, 8].mean()))
        out["brake"] = {"v_start": round(float(tr[-1, 4]), 3), "peak_decel": round(float(-acc.min()), 2),
                        "steady_decel": round(dec, 2), "steady_pitch_deg": round(pit, 3),
                        "pitch_per_ms2_deg": round(pit / dec, 4)}
        traces["brake_stop"] = b
        json.dump(out, open(os.path.join(args.out, "check.json"), "w"), indent=1)
        np.savez(os.path.join(args.out, "check.npz"), **traces)
        print(json.dumps({k: v for k, v in out.items() if k not in ("joints",)}, indent=1), flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
