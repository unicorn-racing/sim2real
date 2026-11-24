"""Data preparation: raw real-car runs -> per-run arrays on one 200 Hz clock.

    ~/miniforge3/envs/imuchal/bin/python sysid/prep.py            # all 40 runs -> sysid/out/prep/<run>.npz
    ~/miniforge3/envs/imuchal/bin/python sysid/prep.py fast_1 ... # some runs

Input (read only): ~/imu_odometry/data/real/1111/raw/<run>.npz (see learn/real_convert.py of that project).

Conventions of the output
-------------------------
* Clock: MicroStrain header stamps (clean 5 ms grid), `t` starts at 0, `t_abs` is the ROS time.
* Vehicle frame: x forward, y left, z up = MicroStrain frame rotated 180 deg about z (its x axis points to the rear).
* All velocities are the velocity OF THE IMU POINT expressed in the vehicle frame (`vx_i`, `vy_i`). The model must add
  the lever arm itself (v_imu = v_cg + r x (x_i, y_i)). Nothing here assumes where the IMU sits.
* `r` = gyro z minus the per-run bias (the bias comes from the fit of the gyro-integrated yaw to the GLIM yaw).
* Velocity = RTS (Kalman) smoother in the map frame: 10 Hz GLIM positions as measurements, 200 Hz accelerometer
  (rotated with the GLIM attitude, yaw refined with the gyro) as the input, with a body-frame and a map-frame
  acceleration bias as random walks. `vx_fd`, `vy_fd` = plain central difference of the 10 Hz positions, kept for comparison.
* `v_wheel` = -ERPM / K_ERPM (ERPM is negative when driving forward). `cmd_erpm` is positive forward.
  `erpm` is sign-flipped (positive forward). `cur` is the motor current as FORWARD torque current (the VESC value is
  directional, i.e. positive = motoring in either direction; it is multiplied by the sign of the rotation here).
* Commands (`cmd_erpm`, `servo`) are zero-order-held from their bag receive time (they carry no header).
  `cmd_age` = time since the last command message; the command stream has gaps and starts after / stops before the bag.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

RAW = os.path.expanduser("~/imu_odometry/data/real/1111/raw")
CHECK = os.path.expanduser("~/imu_odometry/data/real/1111/check.json")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "prep")
DT = 0.005
G = 9.80665
K_ERPM = 3196.0            # ERPM per (m/s), measured on no-slip runs by the dataset owner; re-checked in explore/actuators
SPEED_TO_ERPM_GAIN = 3447.54  # what the stack THINKS (vesc.yaml); cmd_erpm = 3447.54 * commanded speed
SERVO_GAIN, SERVO_OFFSET = 0.5153, 0.41   # vesc.yaml: servo = gain * steering_angle + offset
FLIP = np.array([-1.0, -1.0, 1.0])
LAG_GT_MS = -1.3632872914324425   # median GT-vs-gyro lag of the dataset check (header stamps); applied like real_build.py

# Kalman smoother tuning (see README: validated against central differences and GLIM's own twist)
SIG_P = 0.003      # m, GLIM position noise per fix (innovations are 2-4 mm)
SIG_A = 2.0        # m/s^2 per 200 Hz sample (vibration + attitude error; white approximation)
SIG_BB = 0.5       # m/s^2/sqrt(s) random walk of the body-frame acceleration bias (tilt, roll/pitch error)
SIG_BW = 0.02      # m/s^2/sqrt(s) random walk of the map-frame bias (map not gravity aligned)


def cond_of(run):
    if "_normal" in run:
        return "normal"
    if "_slick" in run:
        return "slick"
    return "unsuffixed"


def zoh(t, tc, x, before=None):
    """Zero-order hold of x(tc) on t. Returns values and the age of the held sample (inf before the first).
    `before`: value used before the first message (default: the first value)."""
    i = np.searchsorted(tc, t, side="right") - 1
    ok = i >= 0
    v = np.where(ok, x[np.clip(i, 0, len(x) - 1)], x[0] if before is None else before)
    age = np.where(ok, t - tc[np.clip(i, 0, len(tc) - 1)], np.inf)
    return v, age


def lowpass(x, fc, fs=1.0 / DT, order=2):
    b, a = butter(order, fc / (0.5 * fs))
    return filtfilt(b, a, x, axis=0)


def rts_velocity(t, a_map, yaw, tg, pg, sig_p=SIG_P, sig_a=SIG_A, sig_bb=SIG_BB, sig_bw=SIG_BW):
    """RTS smoother. State [p(2), v(2), bb(2) body-frame bias, bw(2) map-frame bias].
    a_map: (N,2) measured horizontal acceleration in the map frame (attitude applied, gravity removed).
    Returns smoothed p, v, bb, bw and the velocity std."""
    n = len(t)
    nx = 8
    x = np.zeros(nx)
    v0 = (pg[1] - pg[0]) / (tg[1] - tg[0])                # some bags start with the car already moving
    x[:2] = pg[0] + v0 * (t[0] - tg[0]); x[2:4] = v0
    P = np.diag([0.05**2] * 2 + [1.0**2] * 2 + [0.5**2] * 2 + [0.5**2] * 2)
    xs_f = np.zeros((n, nx)); Ps_f = np.zeros((n, nx, nx)); xs_p = np.zeros((n, nx)); Ps_p = np.zeros((n, nx, nx))
    Fs = np.zeros((n, nx, nx))
    # measurement bookkeeping: each GT fix goes to the grid step just before it, with the fractional time in H
    kg = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, n - 1)
    meas = {}
    for j, k in enumerate(kg):
        meas.setdefault(int(k), []).append(j)
    R = np.eye(2) * sig_p**2
    c, s = np.cos(yaw), np.sin(yaw)
    I8 = np.eye(nx)
    innov = []
    for k in range(n):
        if k > 0:
            dt = t[k] - t[k - 1]
            F = np.eye(nx)
            F[0, 2] = F[1, 3] = dt
            Rb = np.array([[c[k - 1], -s[k - 1]], [s[k - 1], c[k - 1]]])
            F[2:4, 4:6] = -Rb * dt; F[2:4, 6:8] = -np.eye(2) * dt
            F[0:2, 4:6] = -Rb * 0.5 * dt * dt; F[0:2, 6:8] = -np.eye(2) * 0.5 * dt * dt
            u = a_map[k - 1]
            x = F @ x
            x[0:2] += 0.5 * dt * dt * u; x[2:4] += dt * u
            Q = np.zeros((nx, nx))
            qa = sig_a**2
            Q[0, 0] = Q[1, 1] = qa * dt**4 / 4; Q[2, 2] = Q[3, 3] = qa * dt**2
            Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = qa * dt**3 / 2
            Q[4, 4] = Q[5, 5] = sig_bb**2 * dt; Q[6, 6] = Q[7, 7] = sig_bw**2 * dt
            P = F @ P @ F.T + Q
            Fs[k] = F
        xs_p[k] = x; Ps_p[k] = P
        if k in meas:
            for j in meas[k]:
                d = tg[j] - t[k]
                H = np.zeros((2, nx)); H[0, 0] = H[1, 1] = 1.0; H[0, 2] = H[1, 3] = d
                y = pg[j] - H @ x
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)
                x = x + K @ y
                P = (I8 - K @ H) @ P @ (I8 - K @ H).T + K @ R @ K.T
                innov.append(np.r_[y, np.diag(S)])
        xs_f[k] = x; Ps_f[k] = P
    xs = xs_f.copy(); Ps = Ps_f.copy()
    for k in range(n - 2, -1, -1):
        C = Ps_f[k] @ Fs[k + 1].T @ np.linalg.inv(Ps_p[k + 1])
        xs[k] = xs_f[k] + C @ (xs[k + 1] - xs_p[k + 1])
        Ps[k] = Ps_f[k] + C @ (Ps[k + 1] - Ps_p[k + 1]) @ C.T
    return xs, np.sqrt(np.stack([Ps[:, 2, 2], Ps[:, 3, 3]], 1)), np.asarray(innov)


def prep(run, kf=None):
    z = np.load(os.path.join(RAW, run + ".npz"))
    t_abs = z["ms_th"]; keep = np.r_[True, np.diff(t_abs) > 1e-4]; t_abs = t_abs[keep]; ms = z["ms"][keep]
    tg = z["gt_th"] - LAG_GT_MS * 1e-3; kg = np.r_[True, np.diff(tg) > 1e-4]; tg = tg[kg]; Gm = z["gt"][kg]
    in_gt = (t_abs >= tg[0]) & (t_abs <= tg[-1]); t_abs, ms = t_abs[in_gt], ms[in_gt]
    t0 = t_abs[0]; t = t_abs - t0; tg = tg - t0
    acc = ms[:, :3] * FLIP; gyro = ms[:, 3:6] * FLIP                       # vehicle frame
    Rv = Rotation.from_quat(Gm[:, 3:7]) * Rotation.from_euler("z", np.pi)   # vehicle frame in map, 10 Hz
    yaw_g = np.unwrap(Rv.as_euler("zyx")[:, 0])
    # --- yaw at 200 Hz: gyro integral + slow correction towards the GLIM yaw (also gives the gyro bias)
    psi_i = np.concatenate([[0.0], np.cumsum(0.5 * (gyro[1:, 2] + gyro[:-1, 2]) * np.diff(t))])
    e = yaw_g - np.interp(tg, t, psi_i)
    A = np.stack([np.ones_like(tg), tg], 1); co = np.linalg.lstsq(A, e, rcond=None)[0]   # offset + bias*t
    gyro_bias = -co[1]
    e_res = e - A @ co
    # residual (GLIM yaw noise + bias wander): smooth over ~1 s and add back
    w = 11; ker = np.ones(w) / w; e_s = np.convolve(np.pad(e_res, w // 2, mode="edge"), ker, mode="valid")
    yaw = psi_i + co[0] + co[1] * t + np.interp(t, tg, e_s)
    yaw_fit_resid = e_res - e_s
    r = gyro[:, 2] - gyro_bias
    # --- attitude at 200 Hz: slerp of GLIM, yaw replaced by the fused yaw
    Rs = Slerp(tg, Rv)(np.clip(t, tg[0], tg[-1]))
    yaw_s = Rs.as_euler("zyx")[:, 0]
    dz = np.zeros((len(t), 3)); dz[:, 2] = yaw - yaw_s
    Rf = Rotation.from_rotvec(dz) * Rs
    a_map = Rf.apply(acc); a_map[:, 2] -= G
    rp = Rf.as_euler("zyx")[:, 1:]                                           # pitch, roll of the vehicle frame in the map
    # --- velocity smoother
    xs, v_std, innov = rts_velocity(t, a_map[:, :2], yaw, tg, Gm[:, :2], **(kf or {}))
    c, s = np.cos(yaw), np.sin(yaw)
    vx_i = c * xs[:, 2] + s * xs[:, 3]; vy_i = -s * xs[:, 2] + c * xs[:, 3]
    # central difference of the 10 Hz positions (reference estimate)
    vw = np.gradient(Gm[:, :2], tg, axis=0); cg, sg = np.cos(yaw_g), np.sin(yaw_g)
    vfd = np.stack([cg * vw[:, 0] + sg * vw[:, 1], -sg * vw[:, 0] + cg * vw[:, 1]], 1)
    # GLIM's own velocity state (map frame) for comparison
    vtw = np.stack([cg * Gm[:, 7] + sg * Gm[:, 8], -sg * Gm[:, 7] + cg * Gm[:, 8]], 1)
    # --- drivetrain
    core_t = z["core_th"] - t0; core = z["core"]
    erpm = -np.interp(t, core_t, core[:, 0])
    # VESC reports the motor current "directional": positive = motoring in the direction of rotation, negative = braking
    # (checked on the reverse-driving segments). Forward-torque current = current * sign(rotation).
    sgn = np.where(np.abs(core[:, 0]) > 100.0, np.sign(-core[:, 0]), np.where(np.abs(core[:, 1]) > 0.003, np.sign(core[:, 1]), 1.0))
    cur = np.interp(t, core_t, core[:, 2] * sgn); duty = np.interp(t, core_t, core[:, 1]); i_in = np.interp(t, core_t, core[:, 3])
    v_in = np.interp(t, core_t, core[:, 4])
    # In several runs the command stream starts seconds after the bag (car at rest, VESC idle): no command = 0 ERPM.
    cmd_erpm, age_e = zoh(t, z["cmd_erpm_tb"] - t0, z["cmd_erpm"][:, 0], before=0.0)
    servo, age_s = zoh(t, z["servo_tb"] - t0, z["servo"][:, 0])
    out = dict(
        t=t, t_abs=t_abs, yaw=yaw, r=r, r_lp=lowpass(r, 10.0), gyro=gyro.astype(np.float32), acc=acc.astype(np.float32),
        pos=xs[:, :2], vx_i=vx_i, vy_i=vy_i, v_std=v_std.astype(np.float32), bias_b=xs[:, 4:6].astype(np.float32),
        bias_w=xs[:, 6:8].astype(np.float32), pitch_roll=rp.astype(np.float32),
        gt_t=tg, gt_xy=Gm[:, :2], gt_z=Gm[:, 2], gt_yaw=yaw_g, gt_vfd=vfd, gt_vtw=vtw,
        erpm=erpm, v_wheel=erpm / K_ERPM, cur=cur, duty=duty, i_in=i_in, v_in=v_in,
        cmd_erpm=cmd_erpm, servo=servo, cmd_age=np.maximum(age_e, age_s).astype(np.float32),
        core_t=core_t, core=core, cmd_t=z["cmd_erpm_tb"] - t0, cmd_raw=z["cmd_erpm"][:, 0],
        servo_t=z["servo_tb"] - t0, servo_raw=z["servo"][:, 0],
        meta=json.dumps(dict(run=run, cond=cond_of(run), gyro_bias=float(gyro_bias), dt=DT, k_erpm=K_ERPM,
                             yaw_resid_std_deg=float(np.degrees(yaw_fit_resid.std())),
                             innov_rms_m=float(np.sqrt(np.mean(innov[:, :2] ** 2))),
                             nis=float(np.mean(innov[:, :2] ** 2 / innov[:, 2:])))),
    )
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(RAW, "*.npz")))
    for run in runs:
        o = prep(run)
        np.savez_compressed(os.path.join(OUT, run + ".npz"), **o)
        m = json.loads(o["meta"])
        vi = np.stack([np.interp(o["gt_t"], o["t"], o["vx_i"]), np.interp(o["gt_t"], o["t"], o["vy_i"])], 1)
        d_fd = vi - o["gt_vfd"]; d_tw = vi - o["gt_vtw"]
        print(f"{run:20s} n={len(o['t']):6d} gyro_bias={m['gyro_bias']*1e3:+.2f} mrad/s yaw_res={m['yaw_resid_std_deg']:.3f} deg "
              f"innov={m['innov_rms_m']*1e3:.1f} mm NIS={m['nis']:.2f} v_std={np.median(o['v_std']):.3f} | KF-FD mean {d_fd.mean(0).round(3)} std {d_fd.std(0).round(3)} "
              f"| KF-twist mean {d_tw.mean(0).round(3)} std {d_tw.std(0).round(3)}", flush=True)


if __name__ == "__main__":
    main()
