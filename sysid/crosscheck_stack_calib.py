"""Cross-check of the command conversion with code that is not ours.

Runs the racing stack's own VESC gain identification
(unicorn-racing-stack/race_utils/odom_calib/odom_calib/calibrate.py, with its Savitzky-Golay ground-truth
differentiation in gt.py) on the grip runs of each tire set. Nothing from sysid/ is used: only the stack's
regression code and the npz arrays of the dataset conversion. What it shares with sysid/ is the data
(the same converted runs and the same GLIM ground truth).

The stack tool expects a rosbag2 with cartographer poses; the dataset is ROS 1 bags with GLIM poses, so the
arrays are handed to the tool's functions directly. Two things are adapted to the tool's conventions:
the ground-truth frame faces backwards on this car (heading = frame yaw + 180 deg), and the measured ERPM
is negative when driving forward.

    python -B sysid/crosscheck_stack_calib.py [out.json]      # -B: do not write .pyc files into the stack
    STACK_ODOM_CALIB=<.../race_utils/odom_calib> RAW=<.../raw> override the two input folders

Steering is a kinematic fit in the tool (no tire slip), so only slow runs give its steering gain; on fast
grippy laps it reads 0.94-1.02 servo per rad instead of 0.66-0.70. The servo value at zero steering is
anchored by the straights and is stable across speeds.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

STACK_TOOL = os.environ.get("STACK_ODOM_CALIB", os.path.expanduser("~/unicorn_rust_project/unicorn-racing-stack/race_utils/odom_calib"))
RAW = os.environ.get("RAW", os.path.expanduser("~/imu_odometry/data/real/1111/raw"))
sys.path.insert(0, STACK_TOOL)
from odom_calib import calibrate as C          # noqa: E402
from odom_calib import gt as G                  # noqa: E402

CAR = dict(speed_gain=3447.54, servo_gain=0.5153, servo_offset=0.41, wheelbase=0.33)
RUNS = {      # grip runs only: the tool's steering fit is kinematic (no tire slip)
    "taped": ["slow_1", "slow_2"],
    "normal": ["slow_normal_1", "slow_normal_2", "fast_normal_1", "fast_normal_2"],
    "slick": ["slow_slick_1", "slow_slick_2", "fast_slick_1", "fast_slick_2"],
}


def yaw_of(q):
    x, y, z, w = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load(run, gt_key):
    d = np.load(f"{RAW}/{run}.npz", allow_pickle=False)
    t0 = d["core_th"][0]
    g = d[gt_key]
    tg = d[gt_key + "_th"] - t0
    yaw = np.unwrap(yaw_of(g[:, 3:7]))
    # Which way does the pose frame face? Compare the direction of travel with the frame's x axis.
    vx, vy = np.gradient(g[:, 0], tg), np.gradient(g[:, 1], tg)
    along = vx * np.cos(yaw) + vy * np.sin(yaw)
    moving = np.hypot(vx, vy) > 1.0
    faces_back = np.median(along[moving]) < 0
    if faces_back:
        yaw = yaw + np.pi                       # vehicle heading = frame x axis turned by 180 deg
    pose = SimpleNamespace(t=tg, x=g[:, 0], y=g[:, 1], yaw=(yaw + np.pi) % (2 * np.pi) - np.pi)
    gtm = G.compute_gt_motion(pose)             # the stack's Savitzky-Golay differentiation
    erpm = d["core"][:, 0]
    tc = d["core_th"] - t0
    # sign of the measured ERPM: forward must be positive for the vesc_to_odom model
    v_at = np.interp(tc, gtm.t, gtm.v_body)
    m = np.abs(v_at) > 1.0
    erpm_sign = np.sign(np.median(erpm[m] * np.sign(v_at[m])))
    data = SimpleNamespace(
        core=SimpleNamespace(t=tc, erpm=erpm * erpm_sign),
        servo=SimpleNamespace(t=d["servo_tb"] - t0, servo=d["servo"][:, 0]),
        ack=[],
    )
    return data, gtm, dict(faces_back=bool(faces_back), erpm_sign=float(erpm_sign))


def one(run, gt_key):
    data, gtm, info = load(run, gt_key)
    sp = C.calibrate_speed(data, gtm, v_min=0.3, old_gain=CAR["speed_gain"])
    st = C.calibrate_steering(data, gtm, wheelbase=CAR["wheelbase"], v_min=0.6,
                              old_gain=CAR["servo_gain"], old_offset=CAR["servo_offset"])
    zero_cmd_deg = float(np.degrees((CAR["servo_offset"] - st.offset) / st.gain))
    return dict(run=run, gt=gt_key, **info,
                speed_gain=float(sp.gain), speed_gain_dist=float(sp.gain_dist), speed_gain_ratio=float(sp.gain_ratio),
                speed_r2=float(sp.r2), speed_n=int(sp.n), speed_rms_car=float(sp.rms_old), speed_rms_fit=float(sp.rms_new),
                servo_gain=float(st.gain), servo_offset=float(st.offset), steer_method=st.method, steer_lag=float(st.lag_s),
                steer_corr=float(st.corr), steer_n=int(st.n), steer_rms_car_deg=float(st.rms_old), steer_rms_fit_deg=float(st.rms_new),
                max_steer_deg=float(st.max_steer_deg), angle_at_zero_cmd_deg=zero_cmd_deg,
                response_ratio=float(CAR["servo_gain"] / st.gain))


def main():
    rows = []
    for gt_key in ("gtimu", "gt"):
        print(f"\n=== ground truth series: {gt_key}")
        print(f"{'tire':7s} {'run':15s} {'ERPM/(m/s)':>10s} {'dist':>7s} {'ratio':>7s} {'r2':>6s} | {'servo/rad':>9s} {'offset':>7s} {'lag':>6s} {'corr':>5s} "
              f"{'rms car':>7s} {'rms fit':>7s} {'angle@0cmd':>10s} {'resp':>5s}")
        for tire, runs in RUNS.items():
            for run in runs:
                r = one(run, gt_key); r["tire"] = tire; rows.append(r)
                print(f"{tire:7s} {run:15s} {r['speed_gain']:10.1f} {r['speed_gain_dist']:7.1f} {r['speed_gain_ratio']:7.1f} {r['speed_r2']:6.3f} | "
                      f"{r['servo_gain']:9.4f} {r['servo_offset']:7.4f} {r['steer_lag']:6.2f} {r['steer_corr']:5.2f} "
                      f"{r['steer_rms_car_deg']:7.2f} {r['steer_rms_fit_deg']:7.2f} {r['angle_at_zero_cmd_deg']:10.2f} {r['response_ratio']:5.2f}")
        print("--- median per tire")
        for tire in RUNS:
            sel = [r for r in rows if r["tire"] == tire and r["gt"] == gt_key]
            med = lambda k: float(np.median([r[k] for r in sel]))
            print(f"{tire:7s} n_runs={len(sel)}  ERPM/(m/s)={med('speed_gain'):7.1f}  servo/rad={med('servo_gain'):.4f} (rad/servo {1/med('servo_gain'):.3f})  "
                  f"offset={med('servo_offset'):.4f}  angle at zero command={med('angle_at_zero_cmd_deg'):.2f} deg  response={med('response_ratio'):.3f}")
    print("\nframe:", {k: rows[0][k] for k in ("faces_back", "erpm_sign")})
    if len(sys.argv) > 1:
        json.dump(rows, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
