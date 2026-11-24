"""Shared pieces for ``scripts/sensors``: runs, GT poses, extrinsics, local floor of the 11-11 map."""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

DATA = os.path.expanduser("~/Dataset/Learning_based_io")

# config/config_sensors.json of 2026-11-11 (TUM order x y z qx qy qz qw)
# "T_lidar_imu" transforms points in the imu frame into the lidar frame: p_lidar = T_lidar_imu * p_imu.
# It is the LI-Init refinement (calibration/lidar_imu_li_init_result.txt) inverted; GLIM used it and
# publishes it on /tf as imu -> livox_frame (same numbers).
T_LIDAR_IMU_TUM = [-0.046331, -0.040569, -0.128717, 0.004461, 0.009278, -0.999896, 0.010135]
# "T_base_lidar" (p_base = T_base_lidar * p_lidar): MID-360 0.30 m ahead of and 0.225 m above
# base_link (measured 2026-08-06), no rotation (pitch not measured).
T_BASE_LIDAR_TUM = [0.3, 0.0, 0.225, 0.0, 0.0, 0.0, 1.0]
# static_transforms.launch.xml: base_link -> laser (Hokuyo)
P_BASE_LASER = np.array([0.270, 0.0, 0.127])
# base_link -> vesc_imu
P_BASE_VESC_IMU = np.array([0.10, 0.0, 0.127])
# sim mounts (UNICORN_5.py, ROS base frame = rear-axle centre)
SIM = {"laser": (0.270, 0.0, 0.127), "livox": (0.300, 0.0, 0.225), "imu": (0.100, 0.0, 0.127),
       "livox_pitch_deg": 0.0, "laser_height_cruise_physx": 0.162, "laser_height_rest_physx": 0.1625,
       "laser_height_single_track": 0.1795, "wheel_radius": 0.0525}


def tum_to_T(v) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(v[3:7]).as_matrix()
    T[:3, 3] = v[:3]
    return T


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


T_LIDAR_IMU = tum_to_T(T_LIDAR_IMU_TUM)
T_IMU_LIDAR = inv(T_LIDAR_IMU)
T_BASE_LIDAR = tum_to_T(T_BASE_LIDAR_TUM)
T_BASE_IMU = T_BASE_LIDAR @ T_LIDAR_IMU
T_IMU_BASE = inv(T_BASE_IMU)


def runs_list(include_damaged: bool = False) -> list[tuple[str, str]]:
    out = []
    for seq in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, seq)
        if not os.path.isdir(d) or seq in ("calibration", "config", "track"):
            continue
        if seq == "damaged" and not include_damaged:
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".bag"):
                out.append((seq, f[:-4]))
    return out


def load_gt(seq: str, run: str) -> np.ndarray:
    """``<run>_gt.tum``: t x y z qx qy qz qw, GLIM pose of the CV7 IMU in the map frame, 10 Hz (header time)."""
    return np.loadtxt(os.path.join(DATA, seq, f"{run}_gt.tum"))


def gt_kinematics(g: np.ndarray) -> dict:
    """Speed, longitudinal / lateral acceleration and yaw rate from the 10 Hz GT (vehicle x = -IMU x)."""
    from scipy.signal import savgol_filter
    t = g[:, 0]
    p = g[:, 1:4]
    R = Rot.from_quat(g[:, 4:8])
    dt = np.median(np.diff(t))
    w = 7 if len(t) >= 7 else (len(t) // 2) * 2 - 1
    v = savgol_filter(p, w, 2, deriv=1, delta=dt, axis=0)
    a = savgol_filter(p, w, 2, deriv=2, delta=dt, axis=0)
    vb = R.inv().apply(v)
    ab = R.inv().apply(a)
    # vehicle frame = IMU frame rotated 180 deg about z
    vx, vy = -vb[:, 0], -vb[:, 1]
    ax, ay = -ab[:, 0], -ab[:, 1]
    yaw = np.unwrap(R.as_euler("ZYX")[:, 0])
    r = np.gradient(yaw, t)
    return {"t": t, "speed": np.linalg.norm(v[:, :2], axis=1), "vx": vx, "vy": vy, "ax": ax, "ay": ay,
            "yaw_rate": r, "v_map": v}


def load_floor(path: str) -> dict:
    with open(path) as f:
        J = json.load(f)
    return {"n": np.array(J["n"]), "d": float(J["d"])}


class LocalFloor:
    """Local floor around a map position: the global plane plus the mode of the map points' height
    within ``radius`` (horizontal) and +-``band`` of the plane, and a trimmed local plane normal."""

    def __init__(self, X: np.ndarray, n: np.ndarray, d: float, band: float = 0.12, radius: float = 1.0,
                 trim: float = 0.02):
        self.n, self.d, self.radius, self.trim = n, d, radius, trim
        res = X @ n + d
        m = np.abs(res) < band
        self.P = X[m]
        self.r = res[m]
        self.tree = cKDTree(self.P[:, :2])
        self.edges = np.arange(-band, band + 1e-9, 0.005)
        self.ker = np.exp(-0.5 * (np.arange(-6, 7) * 0.005 / 0.01) ** 2)
        self.cache: dict = {}

    def query(self, xy: np.ndarray, grid: float = 0.25) -> tuple[float, np.ndarray, int]:
        """(offset of the local floor above the global plane [m], local unit normal, n points)."""
        key = (int(np.floor(xy[0] / grid)), int(np.floor(xy[1] / grid)))
        if key in self.cache:
            return self.cache[key]
        c = (np.array(key) + 0.5) * grid
        idx = self.tree.query_ball_point(c, self.radius)
        if len(idx) < 50:
            out = (np.nan, self.n.copy(), len(idx))
        else:
            rr = self.r[idx]
            h, _ = np.histogram(rr, bins=self.edges)
            hs = np.convolve(h, self.ker, mode="same")
            k = np.argmax(hs)
            mode = 0.5 * (self.edges[k] + self.edges[k + 1])
            sel = np.abs(rr - mode) < self.trim
            P = self.P[idx][sel]
            off = float(np.median(rr[sel]))
            if len(P) >= 30:
                cc = P.mean(0)
                _, _, vt = np.linalg.svd(P - cc, full_matrices=False)
                nl = vt[2] if vt[2] @ self.n > 0 else -vt[2]
                # local offset at the query point: height of the local plane at c above the global plane
                cz = cc[2] - (nl[0] * (c[0] - cc[0]) + nl[1] * (c[1] - cc[1])) / nl[2]
                off = float(np.array([c[0], c[1], cz]) @ self.n + self.d)
            else:
                nl = self.n.copy()
            out = (off, nl, int(sel.sum()))
        self.cache[key] = out
        return out


def car_axes_from_imu(R_map_imu: np.ndarray, n_floor: np.ndarray, yaw_off_rad: float = 0.0) -> np.ndarray:
    """Car frame in the map (columns x, y, z): z = floor normal, x = the vehicle x (= -IMU x, turned by
    ``yaw_off_rad`` about the normal) projected onto the floor."""
    xv = -R_map_imu[:, 0]
    if yaw_off_rad:
        xv = Rot.from_rotvec(n_floor * yaw_off_rad).apply(xv)
    x = xv - (xv @ n_floor) * n_floor
    x /= np.linalg.norm(x)
    y = np.cross(n_floor, x)
    return np.stack([x, y, n_floor], axis=1)


def attitude_in(R_ref: np.ndarray, R_obj: np.ndarray) -> tuple[float, float, float]:
    """(roll, pitch, yaw) [deg] of ``R_obj`` in the frame ``R_ref`` (both map-from-frame), ROS ZYX
    convention: positive pitch = x axis tilted down (nose down)."""
    Rr = R_ref.T @ R_obj
    yaw, pitch, roll = Rot.from_matrix(Rr).as_euler("ZYX", degrees=True)
    return roll, pitch, yaw
