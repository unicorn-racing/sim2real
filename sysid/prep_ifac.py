"""sysid/prep.py on the 2026-08-07 runs (raw npz of sysid/convert_ifac.py) -> the same prep format as sysid/out/prep.

    ~/miniforge3/envs/rsim/bin/python -B sysid/prep_ifac.py RAW_DIR OUT_DIR [--lag-ms L] [--k-erpm K] [run ...]

Nothing of prep.py changes; only its module constants are pointed at this day:
* RAW = RAW_DIR (the converted bags).
* LAG_GT_MS: the day's GLIM-header-vs-gyro lag (default: prep.py's 11-11 value; pass the measured one).
* K_ERPM: ERPM per m/s used only for `v_wheel` in the npz (the harness uses vehicle_params / the session file).
* `meta.cond` is "ifac0807" (the harness takes the tire-set key from the session file, not from the run name).
GT = /glim_ros/odom_corrected (child frame `imu`, 10 Hz), the same topic and frame as 2026-11-11. The `<run>_gt.tum` files of
the dataset are that pose times calibration_data.yaml's T_imu_base (base_link), checked to 1e-7 m.
The vehicle frame stays "IMU frame rotated 180 deg about z": calibration_data.yaml's T_base_imu is Rz(180 deg) up to 1.6 deg.
The IMU lever arm of this day is NOT applied here (the prep format is always the IMU point); it goes into the session file.
Runs whose IMU header grid has gaps (fastmotion_3_brokenmap: 241 gaps up to 0.59 s) are refused unless --allow-gaps; such a
run keeps the irregular grid and may only be used for calibration (sysid's windows assume one sample = 5 ms).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("out"); ap.add_argument("runs", nargs="*")
    ap.add_argument("--lag-ms", type=float, default=P.LAG_GT_MS); ap.add_argument("--k-erpm", type=float, default=P.K_ERPM)
    ap.add_argument("--allow-gaps", action="store_true", help="keep an irregular IMU grid (calibration-only runs; never score such a run)")
    a = ap.parse_intermixed_args()
    P.RAW = a.raw; P.LAG_GT_MS = a.lag_ms; P.K_ERPM = a.k_erpm
    P.cond_of = lambda run: "ifac0807"
    os.makedirs(a.out, exist_ok=True)
    runs = a.runs or sorted(f[:-4] for f in os.listdir(a.raw) if f.endswith(".npz"))
    log = {}
    for run in runs:
        z = np.load(os.path.join(a.raw, run + ".npz"))
        d = np.diff(z["ms_th"])
        gaps = int((d > 0.0075).sum())
        if gaps and not a.allow_gaps:
            raise SystemExit(f"{run}: {gaps} gaps in the IMU header grid; resample first (not needed for the runs used so far)")
        o = P.prep(run)
        m = json.loads(str(o["meta"])); m.update(source=os.path.join(a.raw, run + ".npz"), lag_gt_ms=a.lag_ms, session="ifac_0807", imu_gaps=gaps)
        o["meta"] = json.dumps(m)
        np.savez_compressed(os.path.join(a.out, run + ".npz"), **o)
        vi = np.stack([np.interp(o["gt_t"], o["t"], o["vx_i"]), np.interp(o["gt_t"], o["t"], o["vy_i"])], 1)
        dfd = vi - o["gt_vfd"]
        log[run] = dict(n=len(o["t"]), dur_s=float(o["t"][-1]), gyro_bias_mrad_s=m["gyro_bias"] * 1e3, yaw_resid_deg=m["yaw_resid_std_deg"],
                        innov_mm=m["innov_rms_m"] * 1e3, nis=m["nis"], kf_minus_fd_mean=dfd.mean(0).round(4).tolist(), kf_minus_fd_std=dfd.std(0).round(4).tolist())
        print(run, log[run], flush=True)
    with open(os.path.join(a.out, "prep_log.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
