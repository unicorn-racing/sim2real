#!/usr/bin/env python3
"""Mid-360 mounting (pitch, roll, height) on the real car from the 11-11 runs (plan section 6, C5). ESTIMATES.

Uses the full-point frames written by ``extract_bags.py`` (every 5th frame, 2 Hz) and three
independent routes per frame:

(a) **GLIM + extrinsic**: lidar pose = GLIM IMU pose * ``T_imu_lidar`` (config_sensors.json, LI-Init),
    compared with the local floor of the prior map (``common.LocalFloor``);
(b) **ICP**: the frame's points (deskewed with the GT poses interpolated at each point's emission
    time) are put in the map with (a) and aligned to ``kd_1111_v1.pcd`` with point-to-plane ICP
    (open3d, coarse-to-fine); the corrected lidar pose is compared with the same local floor. At
    rest all rest frames of a run are stacked into one cloud;
(c) **direct floor fit**: RANSAC plane through the points below the sensor in the lidar frame
    (no map, no GLIM). Gives the floor normal and the sensor height in the sensor's own frame.

Pitch and roll are those of the livox_frame axes in the car frame (z = floor normal, x = driving
direction measured from the GT velocity on straight driving), ROS ZYX convention: **positive pitch =
x axis tilted down (nose down)**. For (c) they are about the lidar's own x/y axes (its yaw against the
driving direction is about 2-3 deg, which mixes pitch and roll by < 0.1 deg).

States: rest (GT speed < 0.03 m/s), cruise (speed > 2 m/s, |a_x| < 1, |a_y| < 1.5 m/s^2,
|yaw rate| < 0.5 rad/s), other.

Output: ``mount_frames.csv`` (one row per frame and route), ``mount_per_run.csv``,
``mount_summary.json``, ``mount.png``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (P_BASE_LASER, T_BASE_LIDAR, T_IMU_LIDAR, T_LIDAR_IMU, LocalFloor,  # noqa: E402
                    attitude_in, car_axes_from_imu, gt_kinematics, inv, load_floor, load_gt, runs_list)
from floor_plane import load_pcd  # noqa: E402

_G: dict = {}


def _init(floor_path: str) -> None:
    import open3d as o3d
    fl = load_floor(floor_path)
    X = load_pcd()
    _G["n"], _G["d"] = fl["n"], fl["d"]
    _G["LF"] = LocalFloor(X, fl["n"], fl["d"])
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))
    _G["map"] = pc


def ransac_floor(P: np.ndarray, rng: np.random.Generator, iters: int = 300, tol: float = 0.02,
                 max_tilt_deg: float = 35.0) -> tuple[np.ndarray, float, int, float] | None:
    """Plane n.p + d = 0 (n up in the lidar frame, d > 0 = height of the origin) through the points
    below the sensor; returns (n, h, inliers, rms) or None."""
    if len(P) < 200:
        return None
    best = None
    cmax = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        nn = np.cross(s[1] - s[0], s[2] - s[0])
        L = np.linalg.norm(nn)
        if L < 1e-9:
            continue
        nn /= L
        if nn[2] < 0:
            nn = -nn
        if nn[2] < cmax:
            continue
        dd = -nn @ s[0]
        cnt = int(np.sum(np.abs(P @ nn + dd) < tol))
        if best is None or cnt > best[2]:
            best = (nn, dd, cnt)
    if best is None:
        return None
    nn, dd, _ = best
    for _ in range(3):
        m = np.abs(P @ nn + dd) < tol
        Q = P[m]
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        nn = vt[2] if vt[2][2] > 0 else -vt[2]
        dd = -nn @ c
    m = np.abs(P @ nn + dd) < tol
    return nn, float(dd), int(m.sum()), float(np.sqrt(np.mean((P[m] @ nn + dd) ** 2)))


def icp(src_map: np.ndarray, voxel: float = 0.1) -> tuple[np.ndarray, float, float]:
    """Point-to-plane ICP of map-frame points to the prior map; returns (T_corr, fitness, rmse)."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_map)).voxel_down_sample(voxel)
    T = np.eye(4)
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    for dist, it in ((0.5, 30), (0.25, 30), (0.12, 50)):
        r = o3d.pipelines.registration.registration_icp(
            pc, _G["map"], dist, T, est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
        T = r.transformation
    return T, float(r.fitness), float(r.inlier_rmse)


def process_run(args_tuple) -> list[dict]:
    seq, run, extract_dir, max_icp_cruise, seed = args_tuple
    rng = np.random.default_rng(seed)
    n, d, LF = _G["n"], _G["d"], _G["LF"]
    D = np.load(os.path.join(extract_dir, "runs", f"{run}.npz"))
    fidx = D["sub_frame_idx"]; nn_ = D["sub_n"]; xyz_all = D["sub_xyz"]; th_all = D["mid_t_header"]
    offs = np.r_[0, np.cumsum(nn_)]
    g = load_gt(seq, run)
    kin = gt_kinematics(g)
    # yaw offset of the vehicle axis (-IMU x) against the driving direction
    Rg = Rot.from_quat(g[:, 4:8])
    Rm = Rg.as_matrix()
    m = (kin["vx"] > 1.5) & (np.abs(kin["yaw_rate"]) < 0.15) & (np.abs(kin["ay"]) < 1.0)
    angs = []
    for i in np.where(m)[0]:
        xv = -Rm[i][:, 0]; xv = xv - (xv @ n) * n
        v = kin["v_map"][i] - (kin["v_map"][i] @ n) * n
        angs.append(np.arctan2(np.cross(xv, v) @ n, xv @ v))
    psi = float(np.median(angs)) if len(angs) >= 10 else 0.0
    slerp = Slerp(g[:, 0], Rg)

    def pose_at(t):
        t = np.clip(t, g[0, 0], g[-1, 0])
        R = slerp(t)
        p = np.stack([np.interp(t, g[:, 0], g[:, k]) for k in (1, 2, 3)], axis=-1)
        return R, p

    def state_at(t):
        i = int(np.clip(np.searchsorted(kin["t"], t), 1, len(kin["t"]) - 1))
        i = i if abs(kin["t"][i] - t) < abs(kin["t"][i - 1] - t) else i - 1
        sp, ax, ay, r = kin["speed"][i], kin["ax"][i], kin["ay"][i], kin["yaw_rate"][i]
        if sp < 0.03:
            return "rest", sp
        if sp > 2.0 and abs(ax) < 1.0 and abs(ay) < 1.5 and abs(r) < 0.5:
            return "cruise", sp
        return "other", sp

    rows = []
    rest_stack = []
    n_icp_cruise = 0
    in_gt = (th_all[fidx] > g[0, 0]) & (th_all[fidx] + 0.1 < g[-1, 0])
    cruise_frames = [k for k in range(len(fidx)) if in_gt[k] and state_at(th_all[fidx[k]] + 0.05)[0] == "cruise"]
    icp_cruise = set(rng.choice(cruise_frames, min(max_icp_cruise, len(cruise_frames)), replace=False).tolist()) \
        if cruise_frames else set()
    p_base_l = inv(T_BASE_LIDAR)[:3, :3] @ np.zeros(3) + inv(T_BASE_LIDAR)[:3, 3]   # base origin in lidar
    p_laser_l = (inv(T_BASE_LIDAR) @ np.r_[P_BASE_LASER, 1.0])[:3]
    p_imu_l = T_LIDAR_IMU[:3, 3]
    for k in range(len(fidx)):
        if not in_gt[k]:
            continue
        P = xyz_all[offs[k]:offs[k + 1]].astype(np.float64)
        N = len(P)
        valid = np.any(P != 0, axis=1)
        th = th_all[fidx[k]]
        st, sp = state_at(th + 0.05)
        base = {"run": run, "seq": seq, "frame": int(fidx[k]), "t": th, "state": st, "speed": sp}
        # (c) direct floor fit in the lidar frame
        Pv = P[valid]
        rr = np.linalg.norm(Pv, axis=1)
        cand = Pv[(rr > 1.0) & (rr < 8.0) & (Pv[:, 2] < -0.1)]
        fit = ransac_floor(cand, rng)
        if fit is not None:
            nl, hl, cnt, rms = fit
            pitch = -np.degrees(np.arcsin(nl[0]))
            roll = np.degrees(np.arcsin(nl[1] / np.cos(np.arcsin(nl[0]))))
            rows.append({**base, "route": "c_direct", "pitch_deg": pitch, "roll_deg": roll, "h_lidar": hl,
                         "h_imu": hl + nl @ p_imu_l, "h_laser": hl + nl @ p_laser_l, "h_base": hl + nl @ p_base_l,
                         "n_inl": cnt, "rms": rms})
        # (a) GLIM + extrinsic; per-point emission time = header + 0.1 s * i / N (message order)
        tp = th + 0.1 * np.arange(N)[valid] / N
        Ri, pi = pose_at(tp)
        Tl = T_IMU_LIDAR
        Pl = Ri.apply(Pv @ Tl[:3, :3].T + Tl[:3, 3]) + pi       # deskewed map points
        Rc, pc = pose_at(th + 0.05)
        Rml = Rc.as_matrix() @ Tl[:3, :3]
        pml = Rc.apply(Tl[:3, 3]) + pc
        off, nloc, _ = LF.query(pml[:2])
        if not np.isfinite(off):
            continue
        C = car_axes_from_imu(Rc.as_matrix(), nloc, psi)

        def emit(route, Rml_, pml_, extra):
            roll, pitch, yaw = attitude_in(C, Rml_)
            h = float(pml_ @ n + d - off)
            hq = lambda q: float((Rml_ @ q + pml_) @ n + d - off)  # noqa: E731
            rows.append({**base, "route": route, "pitch_deg": pitch, "roll_deg": roll, "yaw_deg": yaw,
                         "h_lidar": h, "h_imu": hq(p_imu_l), "h_laser": hq(p_laser_l), "h_base": hq(p_base_l),
                         **extra})

        emit("a_glim", Rml, pml, {})
        # (b) ICP
        if st == "rest":
            rest_stack.append((Pl, Rml, pml, base, C, off))
        elif k in icp_cruise:
            T, fit_, rmse = icp(Pl)
            n_icp_cruise += 1
            emit("b_icp", T[:3, :3] @ Rml, T[:3, :3] @ pml + T[:3, 3],
                 {"icp_fitness": fit_, "icp_rmse": rmse, "icp_rot_deg": float(np.degrees(
                     np.linalg.norm(Rot.from_matrix(T[:3, :3]).as_rotvec()))), "icp_trans_m": float(
                     np.linalg.norm(T[:3, 3]))})
    # rest: stack consecutive rest frames (same place) into one cloud per rest segment
    if rest_stack:
        segs, cur = [], [rest_stack[0]]
        for a in rest_stack[1:]:
            if np.linalg.norm(a[2] - cur[-1][2]) < 0.05 and a[3]["t"] - cur[-1][3]["t"] < 1.0:
                cur.append(a)
            else:
                segs.append(cur); cur = [a]
        segs.append(cur)
        for sgm in segs:
            if len(sgm) < 2:
                continue
            Pl = np.concatenate([a[0] for a in sgm])
            T, fit_, rmse = icp(Pl)
            Rml, pml, base, C, off = sgm[len(sgm) // 2][1:]
            roll, pitch, yaw = attitude_in(C, T[:3, :3] @ Rml)
            pm = T[:3, :3] @ pml + T[:3, 3]
            Rn = T[:3, :3] @ Rml
            hq = lambda q: float((Rn @ q + pm) @ n + d - off)  # noqa: E731
            rows.append({**base, "route": "b_icp", "n_frames": len(sgm), "pitch_deg": pitch, "roll_deg": roll,
                         "yaw_deg": yaw, "h_lidar": hq(np.zeros(3)), "h_imu": hq(p_imu_l),
                         "h_laser": hq(p_laser_l), "h_base": hq(p_base_l), "icp_fitness": fit_, "icp_rmse": rmse,
                         "icp_rot_deg": float(np.degrees(np.linalg.norm(Rot.from_matrix(T[:3, :3]).as_rotvec()))),
                         "icp_trans_m": float(np.linalg.norm(T[:3, 3])),
                         "icp_dz_m": float(T[:3, 3] @ n)})
    for r_ in rows:
        r_["yaw_off_deg"] = np.degrees(psi)
    print(f"{run}: {len(rows)} rows, icp cruise {n_icp_cruise}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", required=True, help="extract_bags.py output folder")
    ap.add_argument("--floor", required=True, help="floor_plane.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--icp-cruise", type=int, default=20, help="ICP on at most this many cruise frames per run")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [r for r in runs_list() if not args.runs or r[1] in args.runs]
    rows = []
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.floor,)) as ex:
        for rr in ex.map(process_run, [(s, r, args.extract, args.icp_cruise, i) for i, (s, r) in enumerate(runs)]):
            rows += rr
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "mount_frames.csv"), index=False, float_format="%.5f")
    keys = ["pitch_deg", "roll_deg", "h_lidar", "h_imu", "h_laser", "h_base"]
    per = df[df.state.isin(["rest", "cruise"])].groupby(["route", "state", "run"])[keys].median().reset_index()
    cnt = df[df.state.isin(["rest", "cruise"])].groupby(["route", "state", "run"]).size().rename("n").reset_index()
    per = per.merge(cnt, on=["route", "state", "run"])
    per.to_csv(os.path.join(args.out, "mount_per_run.csv"), index=False, float_format="%.5f")
    summ = {"convention": "pitch > 0 = livox_frame x axis tilted down (nose down) relative to the floor; "
                          "roll ROS ZYX; heights above the floor [m]",
            "calibration_T_imu_lidar_rpy_deg": Rot.from_matrix(T_IMU_LIDAR[:3, :3]).as_euler("xyz", degrees=True).tolist()}
    for (route, state), s in per.groupby(["route", "state"]):
        e = {"runs": int(len(s)), "frames": int(s.n.sum())}
        for k in keys:
            v = s[k].to_numpy()
            e[k] = {"median_of_runs": float(np.median(v)), "std_runs": float(np.std(v)),
                    "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
        summ[f"{route}/{state}"] = e
    if "icp_rot_deg" in df:
        b = df[df.route == "b_icp"]
        summ["icp"] = {"rot_deg_p50_p90": np.percentile(b.icp_rot_deg, [50, 90]).tolist(),
                       "trans_m_p50_p90": np.percentile(b.icp_trans_m, [50, 90]).tolist(),
                       "fitness_p50": float(b.icp_fitness.median()), "rmse_p50": float(b.icp_rmse.median())}
    with open(os.path.join(args.out, "mount_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    routes = [("a_glim", "C0", "GLIM + LI-Init extrinsic"), ("b_icp", "C3", "ICP to pcd"),
              ("c_direct", "C2", "direct floor fit (lidar frame)")]
    for j, (k, lab) in enumerate((("pitch_deg", "Mid-360 pitch vs floor [deg] (+ = nose down)"),
                                  ("roll_deg", "Mid-360 roll vs floor [deg]"), ("h_lidar", "Mid-360 height [m]"))):
        for i, (route, col, rl) in enumerate(routes):
            for state, mk in (("rest", "o"), ("cruise", "^")):
                s = per[(per.route == route) & (per.state == state)]
                ax[j].plot(np.full(len(s), i + (0.15 if state == "cruise" else -0.15)), s[k], mk, color=col,
                           alpha=0.6, ms=4, label=f"{rl}, {state}" if j == 0 else None)
        ax[j].set_xticks(range(3)); ax[j].set_xticklabels(["(a) GLIM", "(b) ICP", "(c) direct"])
        ax[j].set_title(lab, fontsize=10)
    ax[0].axhline(0, color="k", lw=0.8); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "mount.png"), dpi=110)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
