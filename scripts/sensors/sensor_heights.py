#!/usr/bin/env python3
"""Sensor heights above the floor from the GLIM IMU poses (plan section 6, step C4). ESTIMATES.

For every run (``damaged`` excluded) and every 10 Hz GT pose (GLIM pose of the CV7 IMU in the map):

* IMU height = height of the pose above the local floor of the prior map (global plane from
  ``floor_plane.py`` plus the local mode within 1 m, ``common.LocalFloor``);
* IMU attitude against the local floor in the car frame (x = driving direction);
* Hokuyo laser, Mid-360 origin and base_link (rear-axle centre) heights through the static chain
  ``T_base_imu = T_base_lidar * T_lidar_imu`` (config_sensors.json) and ``base_link -> laser``
  (static_transforms.launch.xml / ``/tf_static``);

summarised at rest (speed < 0.03 m/s) and at cruise (speed > 2 m/s, |a_x| < 1, |a_y| < 1.5 m/s^2,
|yaw rate| < 0.5 rad/s).

Output: ``heights_per_run.csv``, ``heights_summary.json``, ``heights.png``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (P_BASE_LASER, SIM, T_IMU_BASE, T_IMU_LIDAR, LocalFloor, attitude_in,  # noqa: E402
                    car_axes_from_imu, gt_kinematics, load_floor, load_gt, runs_list)
from floor_plane import load_pcd  # noqa: E402


def yaw_offset(g: np.ndarray, kin: dict, n: np.ndarray) -> float:
    """Median angle [rad] from the vehicle x axis (-IMU x) to the velocity, on straight forward driving."""
    R = Rot.from_quat(g[:, 4:8]).as_matrix()
    m = (kin["vx"] > 1.5) & (np.abs(kin["yaw_rate"]) < 0.15) & (np.abs(kin["ay"]) < 1.0)
    if m.sum() < 10:
        return 0.0
    ang = []
    for i in np.where(m)[0]:
        xv = -R[i][:, 0]; xv -= (xv @ n) * n
        v = kin["v_map"][i] - (kin["v_map"][i] @ n) * n
        ang.append(np.arctan2(np.cross(xv, v) @ n, xv @ v))
    return float(np.median(ang))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--floor", required=True, help="floor_plane.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fl = load_floor(args.floor)
    n, d = fl["n"], fl["d"]
    LF = LocalFloor(load_pcd(), n, d, radius=args.radius)
    p_laser_imu = (T_IMU_BASE @ np.r_[P_BASE_LASER, 1.0])[:3]
    p_lidar_imu = T_IMU_LIDAR[:3, 3]
    p_base_imu = T_IMU_BASE[:3, 3]
    rows, per_pose = [], []
    for seq, run in runs_list():
        g = load_gt(seq, run)
        kin = gt_kinematics(g)
        psi = yaw_offset(g, kin, n)
        R = Rot.from_quat(g[:, 4:8]).as_matrix()
        p = g[:, 1:4]
        H = np.full((len(g), 7), np.nan)   # imu, laser, lidar, base, roll, pitch, local offset
        for i in range(len(g)):
            off, nl, cnt = LF.query(p[i, :2])
            if not np.isfinite(off):
                continue
            hgt = lambda q: float(q @ n + d - off)  # noqa: E731
            H[i, 0] = hgt(p[i])
            H[i, 1] = hgt(R[i] @ p_laser_imu + p[i])
            H[i, 2] = hgt(R[i] @ p_lidar_imu + p[i])
            H[i, 3] = hgt(R[i] @ p_base_imu + p[i])
            C = car_axes_from_imu(R[i], nl, psi)
            Rveh = R[i] @ Rot.from_euler("z", np.pi).as_matrix()   # vehicle axes = IMU turned 180 deg
            roll, pitch, _ = attitude_in(C, Rveh)
            H[i, 4], H[i, 5], H[i, 6] = roll, pitch, off
        rest = kin["speed"] < 0.03
        cruise = (kin["speed"] > 2.0) & (np.abs(kin["ax"]) < 1.0) & (np.abs(kin["ay"]) < 1.5) & \
                 (np.abs(kin["yaw_rate"]) < 0.5)
        for name, m in (("rest", rest), ("cruise", cruise)):
            m = m & np.isfinite(H[:, 0])
            row = {"run": run, "seq": seq, "state": name, "n": int(m.sum()), "yaw_off_deg": np.degrees(psi)}
            if m.sum():
                for j, k in enumerate(("imu", "laser", "mid360", "base_link", "imu_roll_deg", "imu_pitch_deg",
                                       "local_floor_offset")):
                    row[k] = float(np.median(H[m, j]))
                row["imu_p10"], row["imu_p90"] = np.percentile(H[m, 0], [10, 90]).tolist()
            rows.append(row)
        per_pose.append({"run": run, "t": g[:, 0], "H": H, "speed": kin["speed"], "rest": rest, "cruise": cruise})
        print(run, [(r["state"], r["n"], round(r.get("imu", np.nan), 4), round(r.get("laser", np.nan), 4))
                    for r in rows[-2:]], flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "heights_per_run.csv"), index=False, float_format="%.5f")
    summ = {"chain": {"p_laser_in_imu": p_laser_imu.tolist(), "p_mid360_in_imu": p_lidar_imu.tolist(),
                      "p_base_link_in_imu": p_base_imu.tolist(),
                      "note": "IMU frame: x backward, z up. Chain T_base_imu = T_base_lidar(config, no rotation) "
                              "* T_lidar_imu(config, LI-Init); laser from base_link -> laser (0.27, 0, 0.127)."},
            "floor": {"n": n.tolist(), "d": d, "local_radius_m": args.radius}, "sim": SIM}
    for state in ("rest", "cruise"):
        s = df[(df.state == state) & (df.n > 0)]
        summ[state] = {"runs": int(len(s))}
        for k in ("imu", "laser", "mid360", "base_link", "imu_roll_deg", "imu_pitch_deg", "local_floor_offset"):
            v = s[k].to_numpy()
            summ[state][k] = {"median": float(np.median(v)), "mean": float(np.mean(v)), "std_runs": float(np.std(v)),
                              "min": float(np.min(v)), "max": float(np.max(v))}
    with open(os.path.join(args.out, "heights_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "heights_per_pose.npz"),
                        **{f"{x['run']}__{k}": x[k] for x in per_pose for k in ("t", "H", "speed", "rest", "cruise")},
                        cols=np.array(["imu", "laser", "mid360", "base_link", "imu_roll_deg", "imu_pitch_deg",
                                       "local_floor_offset"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for j, (k, lab) in enumerate((("imu", "CV7 IMU"), ("laser", "Hokuyo (TF chain)"), ("mid360", "Mid-360 (TF chain)"))):
        for state, col in (("rest", "C0"), ("cruise", "C3")):
            s = df[(df.state == state) & (df.n > 0)]
            ax[j].plot(np.arange(len(s)), s[k] * 100, "o", color=col, ms=4, label=state)
        ax[j].set_title(lab); ax[j].set_ylabel("height above local floor [cm]"); ax[j].set_xlabel("run index")
        if k == "laser":
            ax[j].axhline(16.2, color="k", ls="--", lw=1, label="sim physx cruise 16.2")
            ax[j].axhspan(16, 21, color="0.85", zorder=0, label="record range 16-21")
            ax[j].axhline(19, color="g", ls=":", lw=1, label="11-14 floor-return fit 19")
        ax[j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "heights.png"), dpi=110)
    print(json.dumps({k: summ[k] for k in ("rest", "cruise")}, indent=1))


if __name__ == "__main__":
    main()
