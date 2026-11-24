"""Simulated 2D lidar against the real car's Hokuyo, at the same poses in the same room.

Real data: the Learning_based_io runs of 2026-11-11 (``~/imu_odometry/data/real/1111/raw``), with
the GLIM ground truth (GT, pose of the MicroStrain IMU in the GLIM map frame) and the 2D map of the
room built from the real scans (``unicorn-rs/data/maps/kd_1111_v1_real``). Frames and timing follow
that map's README (values read from its ``numbers.json``):

    T_map_V(t)  = T_map_imu(t) * Rz(pi)                vehicle frame V: x forward, origin at the IMU
    T_V_laser   = (dx, dy, dz) = (4.62, 4.58, 9.1) cm, yaw -1.936 deg
    beam i of a scan stamped t_h was measured at t_h - 28.18 ms + i * 17.36 us
    2D positions are corrected by the run's GT offset against the map (rigid_offset_per_run.to_map)

Stages (``--stage``; the ones marked Isaac start the simulator, the others are numpy only):

``digest`` (Isaac)
    Scans of the default simulator at fixed poses on a map, hashed. Run before and after a change to
    check that the defaults still give the same scans. Uses only options that existed before the
    lidar options were added.
``tilt``
    Scan plane tilt from the floor returns of slow runs. A beam at bearing b that reaches a flat
    floor from height h has ``1/r = (sin(pitch) cos(b) - cos(pitch) sin(roll) sin(b)) / h``; that
    plane is fitted to the floor returns of every scan (robustly, inliers within 6 % in range),
    giving the scan plane's pitch and roll relative to the floor ahead of the car. Subtracting the
    GT attitude of V relative to the floor plane gives them relative to V.
``poses``
    Scans picked evenly from a few runs. For each scan, the laser pose of every group of
    ``--beams-per-group`` beams at that group's own time (deskew), in 2D (map frame, GT offset
    removed), plus the GT attitude of V relative to the floor.
``render`` (Isaac)
    The simulator on the real map (``spawn_map_track``, walls 1.5 m, flat ground) renders a scan at
    each of those laser poses, once per lidar configuration (``--variant`` and the lidar options).
    Every group of beams is cast from its own car, placed so that its laser sits at the real laser
    pose of that group. ``--lidar-ground plane`` gives the floor hits of the 2026-11-14 renders (the
    float32 ground plane, ``RacingSimCfg.lidar_ground``); it matters only where rays reach the floor
    (``--tilt-deg``, ``--body-attitude``).
``compare``
    Beam-by-beam comparison of real and simulated scans: range residuals, floor hits, beams without
    return, range noise on flat walls, range limits. Writes ``numbers.json`` and figures.

    python scripts/compare_scan_real.py --stage digest --map <map.yaml> --out digest.json
    python scripts/compare_scan_real.py --stage tilt --work W --out R
    python scripts/compare_scan_real.py --stage poses --work W
    python scripts/compare_scan_real.py --stage render --work W --variant notilt
    python scripts/compare_scan_real.py --stage render --work W --variant tilt --tilt-deg 3.1,-0.5 --from-laser
    python scripts/compare_scan_real.py --stage compare --work W --out R --variants notilt,tilt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

ISAAC_STAGES = ("digest", "render")


def _early_stage() -> str:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--stage", default="")
    return p.parse_known_args()[0].stage


STAGE = _early_stage()
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stage", required=True, choices=["digest", "tilt", "poses", "render", "compare"])
parser.add_argument("--map", default="", help="digest: map_server yaml")
parser.add_argument("--out", default="", help="digest: json to write; tilt / compare: results folder")
parser.add_argument("--work", default="", help="folder for the intermediate files (poses, rendered scans)")
parser.add_argument("--scan-noise", type=float, default=0.0, help="digest: RacingSimCfg.scan_noise_std [m]")
parser.add_argument("--poses", type=int, default=8, help="digest: number of poses along the raceline")
parser.add_argument("--save-npz", default="", help="digest: also save ranges, hits and sensor poses here")
g = parser.add_argument_group("real data")
g.add_argument("--runs", default="", help="tilt / poses: comma list of runs (defaults: the six slow runs / "
                                          "slow_2,fast_normal_2,very_fast_normal_2,spin_normal_1)")
g.add_argument("--laser-height", type=float, default=0.19,
               help="tilt: laser height above the floor [m] used to turn the floor profile into angles")
g.add_argument("--per-run", type=int, default=300, help="poses: scans per run")
g.add_argument("--beams-per-group", type=int, default=16, help="poses: beams that share one laser pose")
g = parser.add_argument_group("render: lidar configuration of the variant")
g.add_argument("--variant", default="", help="render: name of the variant (output file name); compare: not used")
g.add_argument("--like-real", nargs="?", const="v2", default=None, choices=["v1", "v2"],
               help="render: racing_sim.REAL_HOKUYO (the lidar options below are ignored); v2 (the default without a value, "
                    "since 2026-11-16) = REAL_HOKUYO_V2, v1 = REAL_HOKUYO_V1 (the 2026-11-14 renders)")
g.add_argument("--tilt-deg", default="0,0", help="RacingSimCfg.scan_tilt_deg: pitch,roll [deg]")
g.add_argument("--from-laser", action="store_true", help="RacingSimCfg.scan_from_laser")
g.add_argument("--noise", type=float, default=0.01, help="RacingSimCfg.scan_noise_std [m] (ros2_sim.py default 0.01)")
g.add_argument("--dropout", type=float, default=0.0, help="RacingSimCfg.scan_dropout")
g.add_argument("--floor-tilt-deg", default="0,0", help="RacingSimCfg.scan_floor_tilt_deg: pitch,roll [deg] (0,0 = off)")
g.add_argument("--floor", default="", help="RacingSimCfg floor model: prob,near,far,lost (empty = the defaults)")
g.add_argument("--max-range", type=float, default=0.0, help="RacingSimCfg.scan_max_range [m] (0 = the default 20 m)")
g.add_argument("--body-attitude", action="store_true",
               help="render: tilt each car's body by the GT roll and pitch of V relative to the floor")
g.add_argument("--laser-z", type=float, default=0.0,
               help="render: laser height above the ground [m]; 0 = the car level on its wheels (0.1795 m)")
g.add_argument("--wall-height", type=float, default=1.5)
g.add_argument("--lidar-ground", default="tiles", choices=["tiles", "plane"],
               help="render: RacingSimCfg.lidar_ground (plane = the float32 ground plane of the 2026-11-14 renders)")
g.add_argument("--batch-scans", type=int, default=4, help="render: real scans per batch (cars = groups x this)")
g.add_argument("--variants", default="notilt,tilt", help="compare: variants to compare, in order")
g.add_argument("--labels", default="", help="compare: Korean labels of the variants, comma separated")
if STAGE in ISAAC_STAGES:
    from isaaclab.app import add_launcher_args, launch_simulation

    add_launcher_args(parser)
args = parser.parse_args()
if STAGE in ISAAC_STAGES and not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"

import numpy as np  # noqa: E402

import s2r_paths  # noqa: E402  (repo root is on sys.path above)

RAW_DIR = os.path.expanduser("~/imu_odometry/data/real/1111/raw")
MAP_YAML = os.path.expanduser("~/unicorn_rust_project/unicorn-rs/data/maps/kd_1111_v1_real/kd_1111_v1_real.yaml")
MAP_NUMBERS = s2r_paths.loc_results("2026-11-14-real-room-map", "numbers.json")   # $SIM2REAL_LOC_RESULTS
NO_RETURN = 60.0          # the driver writes 65.533 m (65.5625 in the float16 npz) for a beam without return
SLOW_RUNS = ["slow_1", "slow_2", "slow_normal_1", "slow_normal_2", "slow_slick_1", "slow_slick_2"]
COMPARE_RUNS = ["slow_2", "fast_normal_2", "very_fast_normal_2", "spin_normal_1"]
FLOOR_MIN_DIST = 0.25     # a return this far [m] from every occupied map cell, in a free cell, is a floor candidate


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ============================================================================================== real data
def load_calib() -> dict:
    """Laser extrinsic and time offset, GT offsets per run and the floor plane, from the map's numbers.json."""
    with open(MAP_NUMBERS) as f:
        d = json.load(f)
    j = d["extrinsic"]["joint_slow"]
    fp = d["pcd_check"]["frame_check"]["pcd_floor_plane"]
    return {
        "dx": j["dx_m"], "dy": j["dy_m"], "dz": d["extrinsic"]["dz_m"], "dyaw": math.radians(j["dyaw_deg"]),
        "tau": j["tau_ms"] * 1e-3, "floor_dzdx": fp["dzdx"], "floor_dzdy": fp["dzdy"],
        "offsets": {n: v["to_map"] for n, v in d["rigid_offset_per_run"].items()},
    }


def _rodrigues(rv: np.ndarray) -> np.ndarray:
    """Rotation matrices from rotation vectors (..., 3)."""
    th = np.linalg.norm(rv, axis=-1)[..., None, None]
    k = rv / np.maximum(th[..., 0], 1e-12)
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def floor_rotation(calib: dict):
    """Rotation F <- map that turns the floor plane of the GLIM map frame level (the frame is tilted 1.6 deg)."""
    from scipy.spatial.transform import Rotation

    n = np.array([-calib["floor_dzdx"], -calib["floor_dzdy"], 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross(n, [0.0, 0.0, 1.0])
    s = np.linalg.norm(ax)
    return Rotation.from_rotvec(ax / s * math.atan2(s, n[2]))


class RoomMap:
    """The real room's occupancy grid: state per cell and the distance to the nearest occupied cell."""

    def __init__(self, yaml_path: str = MAP_YAML):
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree

        from unicorn_sim.worlds.map_track import load_map

        m = load_map(yaml_path)
        assert m.origin[2] == 0.0
        self.map = m
        self.res = m.resolution
        self.ox, self.oy = m.origin[0], m.origin[1]
        self.state = m.occupancy_grid_data().reshape(m.height, m.width)      # row 0 at the bottom
        occ = self.state == 100
        self.edt = distance_transform_edt(~occ) * self.res
        ys, xs = np.nonzero(occ)
        self.occ_xy = np.c_[self.ox + (xs + 0.5) * self.res, self.oy + (ys + 0.5) * self.res]
        self.tree = cKDTree(self.occ_xy)

    def lookup(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance of the cell centre to the nearest occupied cell [m], cell state); outside: (inf, -1)."""
        ix = np.floor((x - self.ox) / self.res).astype(np.int64)
        iy = np.floor((y - self.oy) / self.res).astype(np.int64)
        h, w = self.state.shape
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        d = np.full(x.shape, np.inf)
        st = np.full(x.shape, -1, dtype=np.int64)
        d[ok] = self.edt[iy[ok], ix[ok]]
        st[ok] = self.state[iy[ok], ix[ok]]
        return d, st

    def nearest(self, xy: np.ndarray) -> np.ndarray:
        """Distance to the nearest occupied cell centre [m]."""
        return self.tree.query(xy, k=1, workers=4)[0]


class RealRun:
    """One converted run: GT splines, scans, laser poses per beam (deskew), map-corrected 2D points."""

    def __init__(self, name: str, calib: dict):
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation, RotationSpline

        d = np.load(os.path.join(RAW_DIR, f"{name}.npz"))
        self.name = name
        gt, t = d["gt"], d["gt_th"]
        t, iu = np.unique(t, return_index=True)
        gt = gt[iu]
        self.t_gt = t
        self.pspl = CubicSpline(t, gt[:, :3], axis=0)
        self.rspl = RotationSpline(t, Rotation.from_quat(gt[:, 3:7]))
        amin, amax, ainc, rmin, rmax, tinc, tscan = (float(v) for v in d["scan_meta"])
        self.amin, self.ainc, self.tinc = amin, ainc, tinc
        self.t_scan = d["scan_th"].astype(np.float64)
        self.ranges = d["scan"].astype(np.float32)
        self.nbeam = self.ranges.shape[1]
        self.angles = amin + np.arange(self.nbeam) * ainc
        self.span = (self.nbeam - 1) * tinc
        self.tau = calib["tau"]
        self.t_VL = np.array([calib["dx"], calib["dy"], calib["dz"]])
        self.R_VL = Rotation.from_euler("z", calib["dyaw"])
        self.R_zpi = Rotation.from_euler("z", math.pi)
        self.R_FM = floor_rotation(calib)
        o = calib["offsets"][name]
        self.off_t = np.array([o["tx_m"], o["ty_m"]])
        self.off_yaw = math.radians(o["yaw_deg"])
        self.off_c = np.zeros(2)          # set by set_offset_centre()

    # ---- poses
    def valid_scans(self, margin: float = 0.06) -> np.ndarray:
        t0 = self.t_scan + self.tau
        return np.flatnonzero((t0 > self.t_gt[0] + margin) & (t0 + self.span < self.t_gt[-1] - margin))

    def pose_V(self, t):
        return self.pspl(t), self.rspl(t) * self.R_zpi

    def laser_pose(self, t):
        """Laser origin (n, 3) and rotation in the GLIM map frame, laser parallel to V except for its yaw."""
        p, R = self.pose_V(t)
        return p + R.apply(self.t_VL), R * self.R_VL

    def attitude_V_floor(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Pitch (nose down +) and roll (left side up +) of V relative to the floor plane [rad]."""
        _, R = self.pose_V(t)
        eul = (self.R_FM * R).as_euler("ZYX")
        return eul[:, 1], eul[:, 2]

    def speed_yawrate(self, t) -> tuple[np.ndarray, np.ndarray]:
        v = self.pspl(t, 1)
        w = self.rspl(t, 1)
        return np.hypot(v[:, 0], v[:, 1]), w[:, 2]

    # ---- 2D correction onto the map
    def correct_xy(self, xy: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.off_yaw), math.sin(self.off_yaw)
        q = xy - self.off_c
        return np.stack([c * q[..., 0] - s * q[..., 1], s * q[..., 0] + c * q[..., 1]], axis=-1) + self.off_c + self.off_t

    def set_offset_centre(self, rmap: RoomMap, step: int = 40) -> None:
        """The GT offsets were fitted as a rotation about the centroid of the run's wall points; estimate
        that centroid the same way (points near map walls, outside the floor band)."""
        idx = self.valid_scans()[::step]
        pts = []
        for P, _, th, r in self.points(idx):
            near = rmap.nearest(P[:, :2]) < 0.15
            band = (np.degrees(th) >= -45) & (np.degrees(th) <= 90) & (r < 5.0)
            pts.append(P[near & ~band, :2])
        self.off_c = np.concatenate(pts).mean(axis=0)

    # ---- points
    def beam_frames(self, scan_idx: np.ndarray, beams: np.ndarray):
        """Laser origin (S, B, 3) and rotation matrices (S, B, 3, 3) of each beam at its own time."""
        t0 = self.t_scan[scan_idx] + self.tau
        p0, R0 = self.laser_pose(t0)
        p1, R1 = self.laser_pose(t0 + self.span)
        rv = (R0.inv() * R1).as_rotvec()
        a = (beams * self.tinc / self.span)[None, :, None]
        P = p0[:, None, :] + a * (p1 - p0)[:, None, :]
        M = np.einsum("sij,sbjk->sbik", R0.as_matrix(), _rodrigues(a * rv[:, None, :]))
        return P, M

    def points(self, scan_idx: np.ndarray, chunk: int = 200, rmax: float = NO_RETURN, with_beam: bool = False):
        """Yield (points (n, 3) map frame with corrected xy, scan index, bearing, range[, beam index]) of
        the returns below rmax."""
        beams = np.arange(self.nbeam)
        for s in range(0, len(scan_idx), chunk):
            idx = scan_idx[s:s + chunk]
            rr = self.ranges[idx]
            hit = (rr < rmax) & (rr > 0.0)
            P, M = self.beam_frames(idx, beams)
            js, ib = np.nonzero(hit)
            r = rr[js, ib].astype(np.float64)
            th = self.angles[ib]
            q = np.stack([r * np.cos(th), r * np.sin(th), np.zeros_like(r)], axis=-1)
            pts = P[js, ib] + np.einsum("nij,nj->ni", M[js, ib], q)
            pts[:, :2] = self.correct_xy(pts[:, :2])
            if with_beam:
                yield pts, idx[js], th, r, ib
            else:
                yield pts, idx[js], th, r


# ============================================================================================== tilt
def fit_floor_plane(th: np.ndarray, r: np.ndarray, iters: int = 6, gate: float = 0.06):
    """Robust fit of ``1/r = A cos(th) + B sin(th)``; returns (A, B, inlier mask) or None."""
    X = np.c_[np.cos(th), np.sin(th)]
    y = 1.0 / r
    w = np.ones(len(th), bool)
    coef = None
    for _ in range(iters):
        if w.sum() < 30:
            return None
        coef, *_ = np.linalg.lstsq(X[w], y[w], rcond=None)
        pred = X @ coef
        rel = np.abs(1.0 / np.maximum(pred, 1e-3) - r) / r
        w = (rel < gate) & (pred > 0)
    if w.sum() < 30:
        return None
    return coef[0], coef[1], w


def plane_angles(A, B, h):
    """Pitch (front down +) and roll (left side up +) [deg] of a plane with floor profile (A, B) at height h."""
    pitch = np.arcsin(np.clip(np.asarray(A) * h, -1, 1))
    roll = np.arcsin(np.clip(-np.asarray(B) * h / np.cos(pitch), -1, 1))
    return np.degrees(pitch), np.degrees(roll)


def tilt_one_run(name: str, calib: dict, rmap: RoomMap, h: float, step: int = 2) -> dict:
    run = RealRun(name, calib)
    run.set_offset_centre(rmap)
    idx = run.valid_scans()[::step]
    rows = []
    hist_th, hist_inv = [], []
    for pts, sc, th, r in run.points(idx, rmax=8.0):
        d, st = rmap.lookup(pts[:, 0], pts[:, 1])
        cand = (d > FLOOR_MIN_DIST) & (st == 0) & (r > 0.3)
        for k in np.unique(sc[cand]):
            m = cand & (sc == k)
            if m.sum() < 40:
                continue
            fit = fit_floor_plane(th[m], r[m])
            if fit is None:
                continue
            A, B, w = fit
            span = math.degrees(np.ptp(th[m][w]))
            if span < 50.0:
                continue
            rows.append([k, A, B, int(w.sum()), span, float(r[m][w].min())])
            hist_th.append(th[m][w])
            hist_inv.append(1.0 / r[m][w])
    rows = np.array(rows)
    k = rows[:, 0].astype(int)
    t_mid = run.t_scan[k] + run.tau + 0.5 * run.span
    pV, rV = run.attitude_V_floor(t_mid)
    v, wz = run.speed_yawrate(t_mid)
    pitch, roll = plane_angles(rows[:, 1], rows[:, 2], h)
    return {
        "name": name, "scans_total": int(len(idx)), "scan": k, "A": rows[:, 1], "B": rows[:, 2],
        "inliers": rows[:, 3], "span_deg": rows[:, 4], "min_range": rows[:, 5],
        "pitch_floor": pitch, "roll_floor": roll, "pitch_V": np.degrees(pV), "roll_V": np.degrees(rV),
        "speed": v, "yawrate": wz, "hist_th": np.concatenate(hist_th), "hist_inv": np.concatenate(hist_inv),
    }


def _q(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))], "mean": float(np.mean(v)),
            "std": float(np.std(v)), "n": int(len(v))}


def _slope(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    return {"slope": float(b), "intercept": float(a), "corr": float(np.corrcoef(x, y)[0, 1])}


def stage_tilt() -> None:
    from concurrent.futures import ProcessPoolExecutor

    runs = [s for s in args.runs.split(",") if s] or SLOW_RUNS
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    calib = load_calib()
    rmap = RoomMap()
    h = args.laser_height
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(6, len(runs))) as ex:
        res = list(ex.map(_tilt_job, [(n, h) for n in runs]))
    print(f"[tilt] {len(runs)} runs in {time.time() - t0:.0f} s", flush=True)
    per_run = {}
    pooled = {k: [] for k in ("pitch_floor", "roll_floor", "pitch_LV", "roll_LV", "pitch_V", "roll_V")}
    for r in res:
        p_lv = r["pitch_floor"] - r["pitch_V"]           # laser relative to V (small angles; yaw between them 1.9 deg)
        r_lv = r["roll_floor"] - r["roll_V"]
        per_run[r["name"]] = {
            "scans_used": int(len(r["scan"])), "scans_total": r["scans_total"],
            "floor_points_per_scan": _q(r["inliers"]), "min_floor_range_m": _q(r["min_range"]),
            "pitch_floor_deg": _q(r["pitch_floor"]), "roll_floor_deg": _q(r["roll_floor"]),
            "pitch_V_floor_deg": _q(r["pitch_V"]), "roll_V_floor_deg": _q(r["roll_V"]),
            "pitch_laser_in_V_deg": _q(p_lv), "roll_laser_in_V_deg": _q(r_lv),
            "regression_pitch_floor_on_V": _slope(r["pitch_V"], r["pitch_floor"]),
            "regression_roll_floor_on_V": _slope(r["roll_V"], r["roll_floor"]),
        }
        for k, v in (("pitch_floor", r["pitch_floor"]), ("roll_floor", r["roll_floor"]), ("pitch_LV", p_lv),
                     ("roll_LV", r_lv), ("pitch_V", r["pitch_V"]), ("roll_V", r["roll_V"])):
            pooled[k].append(v)
        print(f"[tilt] {r['name']:15s} scans {len(r['scan']):5d}/{r['scans_total']:5d}  floor: pitch "
              f"{np.median(r['pitch_floor']):+.2f} roll {np.median(r['roll_floor']):+.2f}  in V: pitch "
              f"{np.median(p_lv):+.2f} roll {np.median(r_lv):+.2f}  V: pitch {np.median(r['pitch_V']):+.2f} "
              f"roll {np.median(r['roll_V']):+.2f}", flush=True)
    meds = {k: np.array([np.median(v) for v in pooled[k]]) for k in pooled}
    allv = {k: np.concatenate(pooled[k]) for k in pooled}
    summary = {
        "laser_height_m": h,
        "model": "per scan: 1/r = A cos(b) + B sin(b) on floor candidates (> 0.25 m from occupied cells, in free "
                 "cells, r < 8 m), robust (inliers within 6 % in range), >= 30 inliers spanning >= 50 deg; "
                 "pitch = asin(A h), roll = -asin(B h / cos(pitch)); pitch > 0 = front of the scan plane down, "
                 "roll > 0 = its left side up. V = IMU frame rotated 180 deg about z. Floor = the pcd floor "
                 "plane of the GLIM map frame (map numbers.json).",
        "runs": runs,
        "floor_relative": {
            "pitch_deg": {"median_of_run_medians": float(np.median(meds["pitch_floor"])),
                          "run_medians": meds["pitch_floor"].tolist(), "sd_of_run_medians": float(np.std(meds["pitch_floor"], ddof=1)),
                          "all_scans": _q(allv["pitch_floor"])},
            "roll_deg": {"median_of_run_medians": float(np.median(meds["roll_floor"])),
                         "run_medians": meds["roll_floor"].tolist(), "sd_of_run_medians": float(np.std(meds["roll_floor"], ddof=1)),
                         "all_scans": _q(allv["roll_floor"])},
        },
        "relative_to_V": {
            "pitch_deg": {"median_of_run_medians": float(np.median(meds["pitch_LV"])),
                          "run_medians": meds["pitch_LV"].tolist(), "sd_of_run_medians": float(np.std(meds["pitch_LV"], ddof=1)),
                          "all_scans": _q(allv["pitch_LV"])},
            "roll_deg": {"median_of_run_medians": float(np.median(meds["roll_LV"])),
                         "run_medians": meds["roll_LV"].tolist(), "sd_of_run_medians": float(np.std(meds["roll_LV"], ddof=1)),
                         "all_scans": _q(allv["roll_LV"])},
        },
        "V_relative_to_floor": {"pitch_deg": _q(allv["pitch_V"]), "roll_deg": _q(allv["roll_V"])},
        "regression_all_scans": {"pitch_floor_on_pitch_V": _slope(allv["pitch_V"], allv["pitch_floor"]),
                                 "roll_floor_on_roll_V": _slope(allv["roll_V"], allv["roll_floor"])},
        "per_run": per_run,
    }
    with open(os.path.join(args.out, "tilt.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(os.path.join(args.work, "tilt_scans.npz"),
                        **{f"{r['name']}__{k}": r[k] for r in res for k in
                           ("pitch_floor", "roll_floor", "pitch_V", "roll_V", "speed", "yawrate", "min_range",
                            "hist_th", "hist_inv", "A", "B")})
    fr, lv = summary["floor_relative"], summary["relative_to_V"]
    print(f"[tilt] floor-relative: pitch {fr['pitch_deg']['median_of_run_medians']:+.2f} (sd of runs "
          f"{fr['pitch_deg']['sd_of_run_medians']:.2f}), roll {fr['roll_deg']['median_of_run_medians']:+.2f} "
          f"(sd {fr['roll_deg']['sd_of_run_medians']:.2f}); in V: pitch {lv['pitch_deg']['median_of_run_medians']:+.2f} "
          f"(sd {lv['pitch_deg']['sd_of_run_medians']:.2f}), roll {lv['roll_deg']['median_of_run_medians']:+.2f} "
          f"(sd {lv['roll_deg']['sd_of_run_medians']:.2f})", flush=True)


def _tilt_job(a):
    name, h = a
    return tilt_one_run(name, load_calib(), RoomMap(), h)


# ============================================================================================== poses
def stage_poses() -> None:
    runs = [s for s in args.runs.split(",") if s] or COMPARE_RUNS
    os.makedirs(args.work, exist_ok=True)
    calib = load_calib()
    rmap = RoomMap()
    bpg = args.beams_per_group
    keep = {k: [] for k in ("run", "scan", "t_mid", "xy", "yaw", "pitch_V", "roll_V", "speed", "yawrate", "real",
                            "real_xy", "real_dmap", "real_state", "real_z")}
    for name in runs:
        run = RealRun(name, calib)
        run.set_offset_centre(rmap)
        valid = run.valid_scans()
        sel = valid[np.unique(np.linspace(0, len(valid) - 1, args.per_run).round().astype(int))]
        G = int(math.ceil(run.nbeam / bpg))
        mid = np.minimum(np.arange(G) * bpg + 0.5 * (bpg - 1), run.nbeam - 1)
        t = run.t_scan[sel][:, None] + run.tau + mid[None, :] * run.tinc            # (S, G) time of each group
        p, R = run.laser_pose(t.ravel())
        M = R.as_matrix()
        xy = run.correct_xy(p[:, :2]).reshape(len(sel), G, 2)
        yaw = (np.arctan2(M[:, 1, 0], M[:, 0, 0]) + run.off_yaw).reshape(len(sel), G)
        pv, rv = run.attitude_V_floor(t.ravel())
        t_mid = run.t_scan[sel] + run.tau + 0.5 * run.span
        v, wz = run.speed_yawrate(t_mid)
        real_xy = np.full((len(sel), run.nbeam, 2), np.nan, np.float32)
        real_z = np.full((len(sel), run.nbeam), np.nan, np.float32)
        pos = {k: j for j, k in enumerate(sel)}
        for pts, sc, th, r, ib in run.points(sel, with_beam=True):
            js = np.array([pos[k] for k in sc])
            real_xy[js, ib] = pts[:, :2]
            real_z[js, ib] = pts[:, 2]
        fin = np.isfinite(real_xy[..., 0])
        dmap = np.full(fin.shape, np.nan, np.float32)
        dmap[fin] = rmap.nearest(real_xy[fin].astype(np.float64))
        st = np.full(fin.shape, -1, np.int8)
        st[fin] = rmap.lookup(real_xy[fin][:, 0].astype(np.float64), real_xy[fin][:, 1].astype(np.float64))[1]
        for k, val in (("run", np.full(len(sel), name)), ("scan", sel), ("t_mid", t_mid), ("xy", xy), ("yaw", yaw),
                       ("pitch_V", pv.reshape(len(sel), G)), ("roll_V", rv.reshape(len(sel), G)), ("speed", v),
                       ("yawrate", wz), ("real", run.ranges[sel]), ("real_xy", real_xy), ("real_dmap", dmap),
                       ("real_state", st), ("real_z", real_z)):
            keep[k].append(val)
        print(f"[poses] {name:20s} {len(sel)} scans, {G} groups of {bpg} beams, speed max {v.max():.1f} m/s, "
              f"|yaw rate| max {np.abs(wz).max():.1f} rad/s, offset centre ({run.off_c[0]:.2f}, {run.off_c[1]:.2f})",
              flush=True)
    out = {k: np.concatenate(v) for k, v in keep.items()}
    out["angles"] = run.angles
    out["beams_per_group"] = np.array(bpg)
    np.savez_compressed(os.path.join(args.work, "poses.npz"), **out)
    print(f"[poses] wrote {os.path.join(args.work, 'poses.npz')}: {len(out['scan'])} scans", flush=True)


# ============================================================================================== render
def stage_render() -> None:
    """Simulated scans at the real laser poses: one car per group of beams, laser at the group's pose."""
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
    from unicorn_sim.vehicles import UNICORN_5 as car

    P = np.load(os.path.join(args.work, "poses.npz"))
    xy, yaw = P["xy"], P["yaw"]
    S, G = yaw.shape
    nb = len(P["angles"])
    bpg = int(P["beams_per_group"])
    group = np.minimum(np.arange(nb) // bpg, G - 1)
    bs = args.batch_scans
    N = G * bs
    tilt = tuple(float(v) for v in args.tilt_deg.split(","))
    if args.like_real:
        from unicorn_sim.sim.racing_sim import scan_options

        # the cars stand level at the render's laser height: the v2 tilt is moved to give the physx car's floor line
        lidar = scan_options(args.like_real, laser_height=args.laser_z or car.WHEEL_RADIUS + car.LASER_MOUNT[2])
    else:
        lidar = dict(scan_noise_std=args.noise, scan_tilt_deg=tilt, scan_from_laser=args.from_laser,
                     scan_max_range=args.max_range, scan_dropout=args.dropout,
                     scan_floor_tilt_deg=tuple(float(v) for v in args.floor_tilt_deg.split(",")), **_floor_model())
    cfg = RacingSimCfg(map_yaml=MAP_YAML, wall_height=args.wall_height, sensors=("scan",), num_envs=N, seed=0,
                       lidar_ground=args.lidar_ground, **lidar)
    laser_usd = np.array([p + o for p, o in zip(car.LASER_MOUNT, car.ROS_BASE_IN_USD_BASE)])
    z_laser = args.laser_z or car.WHEEL_RADIUS + car.LASER_MOUNT[2]   # level on its wheels (single_track pose): 0.1795 m
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    t_start = time.time()
    with launch_simulation(sim_cfg, args):
        from scipy.spatial.transform import Rotation      # scipy before Kit starts crashed Kit once

        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(cfg, sim)
        sim.reset()
        rs.start()
        t_ready = time.time()
        out_scan = np.full((S, nb), np.inf, np.float32)
        out_geo = np.full((S, nb), np.inf, np.float32)
        out_hz = np.full((S, nb), np.nan, np.float32)
        out_oz = np.zeros((S,), np.float32)
        att = np.zeros((S, G, 2))
        if args.body_attitude:
            att = np.stack([P["pitch_V"], P["roll_V"]], axis=-1)
        for b0 in range(0, S, bs):
            ns = min(bs, S - b0)
            eul = np.zeros((N, 3))
            tgt = np.zeros((N, 3))
            eul[: ns * G, 0] = yaw[b0:b0 + ns].ravel()
            eul[: ns * G, 1] = att[b0:b0 + ns, :, 0].ravel()
            eul[: ns * G, 2] = att[b0:b0 + ns, :, 1].ravel()
            tgt[: ns * G, :2] = xy[b0:b0 + ns].reshape(-1, 2)
            tgt[:, 2] = z_laser
            if ns < bs:                                    # spare cars of the last batch: copies of the first
                eul[ns * G:] = eul[0]
                tgt[ns * G:] = tgt[0]
            Rb = Rotation.from_euler("ZYX", eul)
            root = np.zeros((N, 7))
            root[:, :3] = tgt - Rb.apply(laser_usd)
            root[:, 3:] = Rb.as_quat()                     # (x, y, z, w)
            rs.robot.write_root_pose_to_sim_index(root_pose=torch.as_tensor(root, dtype=torch.float32, device=rs.device))
            sim.forward()
            rs.scene.update(rs.dt)
            rng = rs.scan().cpu().numpy()
            d = rs.scene["scan"].data
            hits = np.array((d.ray_hits_w.torch if hasattr(d.ray_hits_w, "torch") else d.ray_hits_w).cpu().numpy(), copy=True)
            org = rs.scan_origin().cpu().numpy()
            geo = np.linalg.norm(hits - org[:, None, :], axis=-1)
            geo = np.where(np.isfinite(geo), geo, np.inf)
            for j in range(ns):
                env = j * G + group
                out_scan[b0 + j] = rng[env, np.arange(nb)]
                out_geo[b0 + j] = geo[env, np.arange(nb)]
                out_hz[b0 + j] = hits[env, np.arange(nb), 2]
                out_oz[b0 + j] = org[j * G, 2]
            if (b0 // bs) % 50 == 0:
                print(f"[render] {args.variant}: {b0 + ns}/{S} scans, {time.time() - t_ready:.0f} s", flush=True)
        conf = {"variant": args.variant, "racing_sim_cfg_lidar": {k: (list(v) if isinstance(v, tuple) else v)
                                                                   for k, v in lidar.items()},
                "body_attitude": args.body_attitude, "wall_height": args.wall_height, "lidar_ground": args.lidar_ground, "cars": N,
                "laser_height_m": float(np.median(out_oz)), "scan_range_limits": list(rs.scan_range_limits()),
                "seconds_setup": t_ready - t_start, "seconds_render": time.time() - t_ready, "device": args.device}
        np.savez_compressed(os.path.join(args.work, f"render_{args.variant}.npz"), scan=out_scan, geo=out_geo,
                            hit_z=out_hz, conf=json.dumps(conf))
        print(f"[render] {args.variant}: done " + json.dumps(conf), flush=True)
        sys.stdout.flush()
        os._exit(0)


def _floor_model() -> dict:
    if not args.floor:
        return {}
    p, near, far, lost = (float(v) for v in args.floor.split(","))
    return {"scan_floor_prob": p, "scan_floor_range": (near, far), "scan_floor_lost": lost}


# ============================================================================================== compare
STATIC_BAG = os.path.expanduser("~/Dataset/Learning_based_io/calibration/static_sensors_only.bag")
WALL_WIN = 11                     # beams per line fit on flat walls
DEFAULT_LABELS = {"notilt": "지금 시뮬레이터 (기울기 없음)", "tilt": "기울기만 넣음", "final": "고친 모델",
                  "tilt_att": "기울기 + 실제 자세", "final_att": "고친 모델 + 실제 자세 (회색 가는 선)",
                  "notilt_geo": "원점만 고침"}
INK, INK2, MUTED, GRIDC, AXISC, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"real": "#0b0b0b", "notilt": "#eb6834", "tilt": "#1baf7a", "final": "#2a78d6"}


def static_noise() -> dict:
    """Temporal range noise of the real Hokuyo from the 40 s static recording (car not moving)."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS1_NOETIC)
    R = []
    with Reader(STATIC_BAG) as r:
        conns = [c for c in r.connections if c.topic == "/scan"]
        for c, _, raw in r.messages(connections=conns):
            R.append(np.asarray(ts.deserialize_ros1(raw, c.msgtype).ranges, np.float64))
    R = np.array(R)
    valid = R < NO_RETURN
    good = valid.mean(axis=0) > 0.99
    Rv = np.where(valid, R, np.nan)
    med = np.nanmedian(Rv, axis=0)
    mad = np.nanmedian(np.abs(Rv - med), axis=0) * 1.4826
    std = np.nanstd(Rv, axis=0)
    by = []
    for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16)]:
        m = good & (med >= lo) & (med < hi)
        if m.sum():
            by.append({"range_m": [lo, hi], "beams": int(m.sum()), "sigma_mad_mm_median": float(np.median(mad[m]) * 1e3),
                       "std_mm_median": float(np.median(std[m]) * 1e3)})
    dev = (Rv - med)[:, good]
    dev = dev[np.isfinite(dev)]
    return {"bag": STATIC_BAG, "scans": int(len(R)), "beams_with_99pct_returns": int(good.sum()),
            "sigma_mad_mm": float(np.median(mad[good]) * 1e3), "std_mm_median_per_beam": float(np.median(std[good]) * 1e3),
            "pooled_abs_dev_p99_mm": float(np.percentile(np.abs(dev), 99) * 1e3), "by_range": by,
            "_per_beam": {"range": med[good], "sigma_mad": mad[good]}}


def _line_fit_res(x: np.ndarray, y: np.ndarray, th: np.ndarray):
    """Range residuals (W, n) about a total-least-squares line through each window's points (W, n),
    and the cosine of the incidence angle of each beam on that line."""
    cx, cy = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    dx, dy = x - cx, y - cy
    sxx, syy, sxy = (dx * dx).sum(1), (dy * dy).sum(1), (dx * dy).sum(1)
    ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)          # direction of the line
    nx, ny = -np.sin(ang)[:, None], np.cos(ang)[:, None]
    perp = dx * nx + dy * ny
    cos_inc = np.abs(np.cos(th) * nx + np.sin(th) * ny)  # beam vs line normal
    return perp / np.maximum(cos_inc, 1e-3), cos_inc


def stage_compare() -> None:
    os.makedirs(args.out, exist_ok=True)
    variants = [v for v in args.variants.split(",") if v]
    labels = dict(DEFAULT_LABELS)
    if args.labels:
        labels.update(dict(zip(variants, args.labels.split(","))))
    P = np.load(os.path.join(args.work, "poses.npz"))
    real = P["real"].astype(np.float64)
    th = P["angles"].astype(np.float64)
    S, nb = real.shape
    G = P["yaw"].shape[1]
    bpg = int(P["beams_per_group"])
    group = np.minimum(np.arange(nb) // bpg, G - 1)
    xb = P["xy"][:, group, 0]
    yb = P["xy"][:, group, 1]
    yawb = P["yaw"][:, group]
    runs = P["run"]
    rmap = RoomMap()
    deg = np.degrees(th)

    def map_info(rng):
        ok = np.isfinite(rng) & (rng < NO_RETURN)
        r = np.where(ok, rng, 0.0)
        x, y = xb + r * np.cos(yawb + th), yb + r * np.sin(yawb + th)
        d = np.full(rng.shape, np.nan)
        st = np.full(rng.shape, -1)
        d[ok] = rmap.nearest(np.c_[x[ok], y[ok]])
        st[ok] = rmap.lookup(x[ok], y[ok])[1]
        return ok, d, st

    series = {"real": {"rng": real, "ok": real < NO_RETURN, "dmap": P["real_dmap"].astype(np.float64),
                       "state": P["real_state"].astype(int)}}
    renders = {}
    for v in variants + ["notilt_geo"]:
        fn = os.path.join(args.work, f"render_{v}.npz")
        if v in renders or not os.path.isfile(fn):
            continue
        R = np.load(fn)
        renders[v] = {"scan": R["scan"].astype(np.float64), "geo": R["geo"].astype(np.float64),
                      "hit_z": R["hit_z"], "conf": json.loads(str(R["conf"]))}
        ok, d, st = map_info(renders[v]["scan"])
        series[v] = {"rng": renders[v]["scan"], "ok": ok, "dmap": d, "state": st}
    extra = [v for v in ("notilt_geo",) if v in series and v not in variants]

    def stats(s, mask=None):
        m = np.ones(real.shape, bool) if mask is None else np.broadcast_to(mask, real.shape)
        ok, d, st, rng = s["ok"] & m, s["dmap"], s["state"], s["rng"]
        n = m.sum()
        off = ok & (d > FLOOR_MIN_DIST)
        floor = off & (st == 0) & (rng < 8.0)
        valid = rng[ok]
        return {"beams": int(n), "no_return_pct": float(100 * (m & ~s["ok"]).sum() / n),
                "off_map_pct": float(100 * off.sum() / n), "floor_like_pct": float(100 * floor.sum() / n),
                "returns_over_20m_pct": float(100 * (ok & (rng > 20)).sum() / n),
                "range_p99_9_m": float(np.percentile(valid, 99.9)) if len(valid) else None,
                "range_max_m": float(valid.max()) if len(valid) else None}

    def residuals(s, mask=None):
        """sim - real on beams where both return a point within 10 cm of an occupied map cell."""
        m = np.ones(real.shape, bool) if mask is None else np.broadcast_to(mask, real.shape)
        both = m & s["ok"] & series["real"]["ok"] & (s["dmap"] <= 0.10) & (series["real"]["dmap"] <= 0.10)
        d = (s["rng"] - real)[both]
        out = {"beams": int(both.sum()), "median_cm": float(np.median(d) * 100),
               "abs_median_cm": float(np.median(np.abs(d)) * 100), "abs_p90_cm": float(np.percentile(np.abs(d), 90) * 100),
               "over_50cm_pct": float(100 * np.mean(np.abs(d) > 0.5))}
        sector = {}
        for name, (lo, hi) in {"front_-15_15": (-15, 15), "left_75_105": (75, 105), "right_-105_-75": (-105, -75),
                               "rear_abs_120_135": (120, 136)}.items():
            mb = (np.abs(deg) >= lo) & (np.abs(deg) < hi) if name.startswith("rear") else (deg >= lo) & (deg < hi)
            dd = (s["rng"] - real)[both & mb[None, :]]
            sector[name] = float(np.median(dd) * 100) if len(dd) else None
        out["median_cm_by_sector"] = sector
        return out

    # ---- wall noise: windows of WALL_WIN beams on walls that are flat in the simulated scene
    geo0 = renders["notilt_geo"]["geo"]
    nw = nb // WALL_WIN
    idx = np.arange(nw * WALL_WIN).reshape(nw, WALL_WIN)
    r_real = real[:, idx]
    g0 = geo0[:, idx]
    thw = np.broadcast_to(th[idx], r_real.shape)
    ok_win = (np.all(r_real < 6.0, axis=2) & np.all(r_real > 0.5, axis=2)
              & np.all(series["real"]["dmap"][:, idx] <= 0.10, axis=2) & np.all(np.isfinite(g0), axis=2)
              & np.all(np.abs(g0 - r_real) < 0.3, axis=2))
    res_g, cos_g = _line_fit_res((g0 * np.cos(thw))[ok_win], (g0 * np.sin(thw))[ok_win], thw[ok_win])
    flat = (np.sqrt((res_g ** 2).mean(axis=1)) < 0.002) & (cos_g.min(axis=1) > 0.5)   # flat face, incidence < 60 deg
    corr = math.sqrt(WALL_WIN / (WALL_WIN - 2))             # a line through W points removes 2 degrees of freedom

    def wall_sigma(rng):
        rr = rng[:, idx][ok_win][flat]
        tt = thw[ok_win][flat]
        good = np.all(np.isfinite(rr), axis=1)
        res, _ = _line_fit_res((rr * np.cos(tt))[good], (rr * np.sin(tt))[good], tt[good])
        res = res.ravel()
        return {"windows": int(good.sum()), "sigma_mad_mm": float(np.median(np.abs(res)) * 1.4826 * corr * 1e3),
                "rms_mm": float(np.sqrt(np.mean(res ** 2)) * corr * 1e3)}

    out = {"variants": {}, "runs": sorted(set(runs.tolist())), "scans": int(S),
           "definitions": {
               "off_map": f"a return more than {FLOOR_MIN_DIST} m from every occupied map cell (2D endpoint, map frame)",
               "floor_like": "off_map, in a free map cell, nearer than 8 m",
               "residual": "sim range - real range of the same beam, where both returns lie within 0.10 m of an "
                           "occupied map cell",
               "wall_noise": f"range residual about a line through {WALL_WIN} consecutive returns (laser frame), on "
                             "windows where the simulated wall is flat (noise-free sim line fit < 2 mm rms), all real "
                             "returns 0.5-6 m and within 0.10 m of map walls, incidence < 60 deg; sigma = 1.4826 * "
                             f"median |res| * sqrt({WALL_WIN}/{WALL_WIN - 2})"}}
    out["real"] = {"all": stats(series["real"]), "wall_noise": wall_sigma(real),
                   "per_run": {n: stats(series["real"], (runs == n)[:, None]) for n in out["runs"]}}
    for v in variants + extra:
        if v not in series:
            continue
        out["variants"][v] = {
            "label": labels.get(v, v), "config": renders[v]["conf"], "all": stats(series[v]),
            "residual": residuals(series[v]), "wall_noise": wall_sigma(renders[v]["scan"]),
            "per_run": {n: {**stats(series[v], (runs == n)[:, None]), "residual": residuals(series[v], (runs == n)[:, None])}
                        for n in out["runs"]},
        }
    try:
        sn = static_noise()
        per_beam = sn.pop("_per_beam")
        out["real_static_noise"] = sn
    except Exception as exc:      # the bag is optional
        per_beam = None
        out["real_static_noise"] = {"error": repr(exc)}
    edges = np.arange(-135, 136, 15)
    prof = {}
    for k in ["real"] + [v for v in variants if v in series]:
        s = series[k]
        offb, nrb = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mb = (deg >= lo) & ((deg < hi) if hi < 135 else (deg <= hi))
            offb.append(float(100 * (s["ok"][:, mb] & (s["dmap"][:, mb] > FLOOR_MIN_DIST)).mean()))
            nrb.append(float(100 * (~s["ok"][:, mb]).mean()))
        prof[k] = {"off_map_pct": offb, "no_return_pct": nrb}
    out["by_bearing_15deg"] = {"edges_deg": edges.tolist(), **prof}
    with open(os.path.join(args.out, "numbers.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    _print_table(out, variants + extra)
    _figures(out, variants, labels, series, P, rmap, per_beam)


def _print_table(out: dict, keys: list[str]) -> None:
    r = out["real"]["all"]
    print(f"{'':12s} {'off-map %':>9s} {'floor %':>8s} {'none %':>7s} {'>20 m %':>8s} {'res med cm':>10s} "
          f"{'|res| p90':>9s} {'wall sig mm':>11s}  residual median by sector [cm]")
    print(f"{'real':12s} {r['off_map_pct']:9.2f} {r['floor_like_pct']:8.2f} {r['no_return_pct']:7.2f} "
          f"{r['returns_over_20m_pct']:8.2f} {'':>10s} {'':>9s} {out['real']['wall_noise']['sigma_mad_mm']:11.1f}")
    for v in keys:
        if v not in out["variants"]:
            continue
        a, rr, wn = out["variants"][v]["all"], out["variants"][v]["residual"], out["variants"][v]["wall_noise"]
        sec = " ".join(f"{k.split('_')[0]} {x:+.1f}" for k, x in rr["median_cm_by_sector"].items() if x is not None)
        print(f"{v:12s} {a['off_map_pct']:9.2f} {a['floor_like_pct']:8.2f} {a['no_return_pct']:7.2f} "
              f"{a['returns_over_20m_pct']:8.2f} {rr['median_cm']:10.2f} {rr['abs_p90_cm']:9.2f} {wn['sigma_mad_mm']:11.1f}  {sec}",
              flush=True)


# ============================================================================================== figures
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        # NanumGothic has no U+2212 (minus); DejaVu Sans supplies the missing glyphs (as sysid/fig_mass_from_current.py)
        "font.family": ["NanumGothic", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "font.size": 11,
        "text.color": INK, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.labelsize": 11, "axes.labelcolor": INK2, "axes.edgecolor": AXISC,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": AXISC, "ytick.color": AXISC, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "legend.fontsize": 10, "figure.facecolor": "white", "savefig.facecolor": "white",
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })
    return plt


def _blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])


def fig_tilt(work: str, out_dir: str, h: float) -> str:
    """Floor returns of the slow runs and the fitted scan plane tilt."""
    from matplotlib.colors import LogNorm

    plt = _style()
    with open(os.path.join(out_dir, "tilt.json")) as f:
        tj = json.load(f)
    Z = np.load(os.path.join(work, "tilt_scans.npz"))
    runs = tj["runs"]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.4), dpi=150, layout="constrained",
                            gridspec_kw=dict(width_ratios=[1.45, 1.2, 1.0]))
    ax = axs[0]
    thh = np.concatenate([Z[f"{n}__hist_th"] for n in runs])
    inv = np.concatenate([Z[f"{n}__hist_inv"] for n in runs])
    hb = ax.hist2d(np.degrees(thh), inv, bins=[np.arange(-75, 106, 1.5), np.arange(0.15, 0.345, 0.0025)],
                   cmap=_blue_cmap(), norm=LogNorm(), rasterized=True)
    p = tj["floor_relative"]["pitch_deg"]["median_of_run_medians"]
    r = tj["floor_relative"]["roll_deg"]["median_of_run_medians"]
    b = np.radians(np.linspace(-75, 105, 400))
    A = np.concatenate([Z[f"{n}__A"] for n in runs])
    B = np.concatenate([Z[f"{n}__B"] for n in runs])
    curves = A[:, None] * np.cos(b)[None, :] + B[:, None] * np.sin(b)[None, :]
    lo, hi = np.percentile(curves, 10, axis=0), np.percentile(curves, 90, axis=0)
    ax.plot(np.degrees(b), lo, color=INK2, lw=1.0)
    ax.plot(np.degrees(b), hi, color=INK2, lw=1.0, label="스캔마다 맞춘 평면의 10-90 % 범위")
    model = (np.sin(np.radians(p)) * np.cos(b) - np.cos(np.radians(p)) * np.sin(np.radians(r)) * np.sin(b)) / h
    ax.plot(np.degrees(b), model, color=INK, lw=2.2, label=f"중앙값 평면: 앞 {p:.2f}°, 왼쪽 {-r:.2f}° 내려감")
    ax.axhline(1 / 3.0, color="#eb6834", lw=1.6, label="1/(3.0 m): 이보다 가까운 바닥 반사는 없다")
    ax.set_xlim(-75, 105)
    ax.set_ylim(0.15, 0.345)
    ax.set_xlabel("방위각 [°] (+ = 왼쪽)")
    ax.set_ylabel("거리의 역수 1/r [1/m]")
    ax.set_title("(a) 바닥 반사점 (스캔마다 평면 맞춤의 인라이어)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=9.5)
    cb = fig.colorbar(hb[3], ax=ax, pad=0.01)
    cb.set_label("칸당 점 수", color=INK2)

    ax = axs[1]
    x = np.arange(len(runs))
    for key, lab, mk, col, dx in [
            ("pitch_floor_deg", "피치, 바닥 기준", "o", "#2a78d6", -0.21), ("roll_floor_deg", "롤, 바닥 기준", "o", "#eb6834", -0.07),
            ("pitch_laser_in_V_deg", "피치, IMU 좌표 V 기준", "s", "#2a78d6", 0.07),
            ("roll_laser_in_V_deg", "롤, IMU 좌표 V 기준", "s", "#eb6834", 0.21)]:
        med = np.array([tj["per_run"][n][key]["median"] for n in runs])
        lo = np.array([tj["per_run"][n][key]["iqr"][0] for n in runs])
        hi = np.array([tj["per_run"][n][key]["iqr"][1] for n in runs])
        ax.errorbar(x + dx, med, yerr=[med - lo, hi - med], fmt=mk, ms=7, color=col,
                    mfc=col if "floor" in key else "white", mew=1.6, elinewidth=1.2, capsize=0, label=lab)
    ax.axhline(0, color=AXISC, lw=0.8)
    ax.set_xticks(x, [n.replace("_", "\n", 1) for n in runs], fontsize=9.5)
    ax.set_ylabel("각도 [°] (피치 + = 앞이 내려감, 롤 + = 왼쪽이 올라감)")
    ax.set_ylim(-2.4, 4.2)
    ax.set_title("(b) 주행별 중앙값, 막대는 사분위 범위")
    ax.legend(loc="lower left", ncol=2, fontsize=9.5)

    ax = axs[2]
    rv = np.concatenate([Z[f"{n}__roll_V"] for n in runs])
    rf = np.concatenate([Z[f"{n}__roll_floor"] for n in runs])
    ax.hexbin(rv, rf, gridsize=40, cmap=_blue_cmap(), bins="log", mincnt=1, linewidths=0, rasterized=True,
              extent=(-1.0, 2.5, -2.5, 1.0))
    sl = tj["regression_all_scans"]["roll_floor_on_roll_V"]
    xx = np.array([-0.8, 2.3])
    ax.plot(xx, sl["intercept"] + sl["slope"] * xx, color=INK, lw=2,
            label=f"직선 맞춤: 기울기 {sl['slope']:.2f}, 상관 {sl['corr']:.2f}")
    ax.set_xlim(-1.0, 2.5)
    ax.set_ylim(-2.5, 1.0)
    ax.set_xlabel("차체(V)의 롤, GT [°]")
    ax.set_ylabel("스캔 평면의 롤, 바닥 반사에서 [°]")
    ax.set_title("(c) 스캔마다: 바닥으로 잰 롤 대 GT 롤")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    fig.suptitle(f"실차 Hokuyo 스캔 평면의 기울기 (느린 주행 6개, 레이저 높이 {h:.2f} m로 환산)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    path = os.path.join(out_dir, "fig_tilt.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _figures(out, variants, labels, series, P, rmap, per_beam) -> None:
    import logging
    import warnings

    class Grab(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO)
            self.msgs = []

        def emit(self, rec):
            self.msgs.append(rec.getMessage())

    grab = Grab()
    logging.getLogger("matplotlib").addHandler(grab)
    paths = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths.append(fig_tilt(args.work, args.out, args.laser_height))
        paths.append(_fig_bearing(out, variants, labels))
        paths.append(_fig_residuals(labels, series, P))
        paths.append(_fig_examples(labels, series, P, rmap))
        paths.append(_fig_noise(out, labels, per_beam))
    msgs = [str(w.message) for w in caught] + grab.msgs
    bad = [m for m in msgs if any(s in m.lower() for s in ("glyph", "dummy", "not found"))]
    for p in paths:
        print("[compare] wrote", p)
    print("[compare] font problems:", bad if bad else "none", flush=True)


def _fig_bearing(out, variants, labels) -> str:
    plt = _style()
    prof = out["by_bearing_15deg"]
    e = np.array(prof["edges_deg"])
    c = 0.5 * (e[:-1] + e[1:])
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), dpi=150, layout="constrained")
    for ax, key, title in [(axs[0], "off_map_pct", "(a) 지도 벽에서 25 cm 넘게 떨어진 점 (대부분 바닥 반사)"),
                           (axs[1], "no_return_pct", "(b) 반사 없음")]:
        for k in ["real"] + [v for v in ("notilt", "tilt", "final", "final_att") if v in prof]:
            thin = k == "final_att"
            ax.plot(c, prof[k][key], color=SERIES.get(k, MUTED), lw=1.2 if thin else (2.6 if k == "real" else 2.0),
                    marker=None if thin else "o", ms=4.5, mec="white", mew=1.2,
                    label="실차" if k == "real" else labels.get(k, k), zorder=5 if k == "real" else 3)
        ax.set_xlabel("방위각 [°] (+ = 왼쪽, 0 = 정면)")
        ax.set_ylabel("빔 비율 [%]")
        ax.set_xticks(np.arange(-135, 136, 45))
        ax.set_xlim(-135, 135)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
    axs[0].legend(loc="upper left")
    fig.suptitle(f"방위각별 비교: 같은 자세의 실차 스캔과 시뮬레이터 스캔 ({out['scans']}개, 주행 {len(out['runs'])}개)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    path = os.path.join(args.out, "fig_bearing_profiles.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _fig_residuals(labels, series, P) -> str:
    plt = _style()
    real = series["real"]["rng"]
    deg = np.degrees(P["angles"])
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), dpi=150, layout="constrained",
                            gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    edges = np.arange(-135, 136, 7.5)
    c = 0.5 * (edges[:-1] + edges[1:])
    cols = {"notilt": SERIES["notilt"], "notilt_geo": MUTED, "final": SERIES["final"]}
    for v in [v for v in ("notilt", "notilt_geo", "final") if v in series]:
        s = series[v]
        both = s["ok"] & series["real"]["ok"] & (s["dmap"] <= 0.10) & (series["real"]["dmap"] <= 0.10)
        d = s["rng"] - real
        med = [np.median(d[both & ((deg >= lo) & (deg < hi))[None, :]]) * 100
               if (both & ((deg >= lo) & (deg < hi))[None, :]).sum() > 200 else np.nan
               for lo, hi in zip(edges[:-1], edges[1:])]
        lab = labels.get(v, v) + (" (잡음 0)" if v == "notilt_geo" else "")
        axs[0].plot(c, med, color=cols[v], lw=2, marker="o", ms=4, mec="white", mew=1.0, label=lab)
        dd = d[both] * 100
        hh, be = np.histogram(dd, bins=np.arange(-30, 30.5, 0.5))
        lab2 = f"{lab}\n  −30 cm보다 짧음 {100 * np.mean(dd < -30):.1f} %, +30 cm보다 김 {100 * np.mean(dd > 30):.1f} %"
        axs[1].plot(0.5 * (be[:-1] + be[1:]), 100 * hh / len(dd), color=cols[v], lw=2, label=lab2)
    axs[0].axhline(0, color=AXISC, lw=0.8)
    axs[0].set_xlabel("방위각 [°] (+ = 왼쪽, 0 = 정면)")
    axs[0].set_ylabel("시뮬레이터 − 실차 거리, 중앙값 [cm]")
    axs[0].set_xticks(np.arange(-135, 136, 45))
    axs[0].set_xlim(-135, 135)
    axs[0].set_title("(a) 벽에 맞은 빔의 거리 차이, 방위각별")
    axs[0].legend(loc="lower center", ncol=3)
    axs[1].axvline(0, color=AXISC, lw=0.8)
    axs[1].set_xlabel("시뮬레이터 − 실차 거리 [cm]")
    axs[1].set_ylabel("빔 비율 [% / 0.5 cm]")
    axs[1].set_title("(b) 같은 빔의 거리 차이 분포 (둘 다 지도 벽 근처)")
    axs[1].legend(loc="upper right", fontsize=9.5)
    axs[1].set_xlim(-30, 30)
    fig.suptitle("거리 차이: 지도로 세운 벽은 실제 벽보다 몇 cm 앞에 있고 (방위와 무관), 지금 시뮬레이터의 원점 오류는"
                 " 방위에 따라 달라진다", x=0.01, ha="left", fontsize=13, fontweight="bold")
    path = os.path.join(args.out, "fig_residuals.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _fig_examples(labels, series, P, rmap) -> str:
    plt = _style()
    runs = P["run"]
    th = P["angles"]
    picks = []
    for name in ("slow_2", "very_fast_normal_2"):
        js = np.flatnonzero(runs == name)
        if len(js):
            mid = js[len(js) // 3: 2 * len(js) // 3]
            s = series["real"]
            score = ((s["dmap"][mid] > FLOOR_MIN_DIST) & s["ok"][mid] & (s["rng"][mid] < 8)).sum(axis=1)
            picks.append(int(mid[np.argsort(score)[(3 * len(score)) // 4]]))   # upper quartile of floor returns
    cols = ["real"] + [v for v in ("notilt", "tilt", "final") if v in series]
    fig, axs = plt.subplots(len(picks), len(cols), figsize=(4.2 * len(cols), 4.9 * len(picks)), dpi=150,
                            layout="constrained", squeeze=False)
    G = P["yaw"].shape[1]
    for i, j in enumerate(picks):
        gx, gy, gyaw = P["xy"][j, G // 2, 0], P["xy"][j, G // 2, 1], P["yaw"][j, G // 2]
        c, s_ = math.cos(-gyaw), math.sin(-gyaw)
        wx, wy = rmap.occ_xy[:, 0] - gx, rmap.occ_xy[:, 1] - gy
        lx, ly = c * wx - s_ * wy, s_ * wx + c * wy
        near = (np.abs(lx) < 14) & (np.abs(ly) < 14)
        for k, key in enumerate(cols):
            ax = axs[i, k]
            ax.scatter(-ly[near], lx[near], s=1.5, c=AXISC, lw=0, rasterized=True)
            rng, ok = series[key]["rng"][j], series[key]["ok"][j]
            off = ok & (series[key]["dmap"][j] > FLOOR_MIN_DIST)
            px, py = rng * np.cos(th), rng * np.sin(th)
            col = SERIES[key]
            ax.scatter(-py[ok & ~off], px[ok & ~off], s=3, c=col, lw=0, rasterized=True)
            ax.scatter(-py[off], px[off], s=10, c=col, marker="x", lw=0.9, rasterized=True)
            nr = ~ok
            ax.scatter(-1.0 * np.sin(th[nr]), 1.0 * np.cos(th[nr]), s=14, c="#e34948", marker=".", lw=0, rasterized=True)
            ax.plot([0], [0], marker="^", color=INK, ms=7)
            ax.set_xlim(-9, 9)
            ax.set_ylim(-5, 12)
            ax.set_aspect("equal")
            title = "실차" if key == "real" else labels.get(key, key)
            ax.set_title(f"{title}\n지도 밖 점 {int(off.sum())}개 (×), 반사 없음 {int(nr.sum())}개", fontsize=11)
            if k == 0:
                ax.set_ylabel(f"{runs[j]}, 스캔 {int(P['scan'][j])}\n앞 [m]")
            ax.set_xlabel("오른쪽 [m]")
    fig.suptitle("같은 자세의 스캔 (레이저 좌표, 위가 앞). 회색: 지도의 벽, 점: 지도 벽 근처의 점, ×: 지도에서 25 cm 넘게"
                 " 떨어진 점, 빨간 점(반지름 1 m): 반사 없는 빔의 방향", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    path = os.path.join(args.out, "fig_example_scans.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _fig_noise(out, labels, per_beam) -> str:
    plt = _style()
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), dpi=150, layout="constrained",
                            gridspec_kw=dict(width_ratios=[1.2, 1.0]))
    ax = axs[0]
    if per_beam is not None:
        sn = out["real_static_noise"]
        ax.scatter(per_beam["range"], per_beam["sigma_mad"] * 1e3, s=7, c=SERIES["real"], lw=0, alpha=0.55,
                   label=f"실차, 빔마다 (정지한 차, 40초, 스캔 {sn['scans']}개; 1 mm 단위 출력이라 계단)", rasterized=True)
        ax.axhline(sn["sigma_mad_mm"], color=SERIES["real"], lw=1.5)
        ax.text(0.15, sn["sigma_mad_mm"] + 0.5, f"실차 중앙값 {sn['sigma_mad_mm']:.1f} mm", color=INK, fontsize=10.5)
    ax.axhline(10.0, color=SERIES["notilt"], lw=2, label="지금 시뮬레이터 (ros2_sim.py 기본값 10 mm)")
    ax.set_ylim(0, 14)
    ax.set_xlabel("거리 [m]")
    ax.set_ylabel("같은 빔의 시간에 따른 거리 잡음 σ [mm]")
    ax.set_title("(a) 정지한 차의 거리 잡음")
    leg = ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    leg.set_zorder(10)
    ax = axs[1]
    keys = ["real"] + [v for v in ("notilt", "notilt_geo", "final") if v in out["variants"]]
    vals = [out["real"]["wall_noise"]["sigma_mad_mm"]] + [out["variants"][v]["wall_noise"]["sigma_mad_mm"] for v in keys[1:]]
    names = ["실차"] + [labels.get(v, v) + (" (잡음 0)" if v == "notilt_geo" else "") for v in keys[1:]]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, vals, height=0.5, color=[SERIES.get(k, MUTED) for k in keys])
    for yy, v in zip(y, vals):
        ax.text(v + 0.15, yy, f"{v:.1f} mm", va="center", color=INK, fontsize=10.5)
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel("평평한 벽에서 직선 둘레의 거리 잔차 σ [mm]")
    ax.set_title(f"(b) 주행 중, 평평한 벽 ({out['real']['wall_noise']['windows']}개 구간, 빔 {WALL_WIN}개씩)")
    ax.grid(axis="y", visible=False)
    fig.suptitle("거리 잡음: 실차 Hokuyo 약 3 mm, 지금 시뮬레이터 10 mm", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    path = os.path.join(args.out, "fig_noise.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ============================================================================================== digest
def stage_digest() -> None:
    """Scans of the default lidar at fixed poses (raceline points), with the physics stepping."""
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg

    wp_path = os.path.join(os.path.dirname(os.path.abspath(args.map)), "global_waypoints.json")
    with open(wp_path) as f:
        data = json.load(f)
    pts = None
    for key in ("global_traj_wpnts_iqp", "global_traj_wpnts_sp", "centerline_waypoints"):
        pts = data.get(key, {}).get("wpnts", [])
        if pts:
            break
    idx = np.linspace(0, len(pts) - 1, args.poses, endpoint=False).astype(int)
    poses = [(float(pts[i]["x_m"]), float(pts[i]["y_m"]), float(pts[i]["psi_rad"])) for i in idx]
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml=args.map, sensors=("scan",), scan_noise_std=args.scan_noise, seed=0), sim)
        sim.reset()
        rs.start()
        scans, states, hits, pos_w, quat_w = [], [], [], [], []

        def grab(x):
            return np.array((x.torch if hasattr(x, "torch") else x)[0].cpu().numpy(), copy=True)

        for p in poses:
            rs.reset(p)
            for _ in range(20):                      # 0.1 s: the suspension settles a little
                rs.step()
            scans.append(rs.scan()[0].cpu().numpy().astype(np.float32))
            x, y, yaw = (float(t[0]) for t in rs.pose())
            states.append([x, y, yaw])
            d = rs.scene["scan"].data
            hits.append(grab(d.ray_hits_w))
            pos_w.append(grab(d.pos_w))
            quat_w.append(grab(d.quat_w))
        scans = np.stack(scans)
        out = {
            "map": os.path.abspath(args.map), "scan_noise_std": args.scan_noise, "device": args.device,
            "poses_requested": poses, "poses_after_settle": states,
            "scan_shape": list(scans.shape), "scan_geometry": list(rs.scan_geometry()),
            "sha256_scans": _sha(scans), "sha256_per_pose": [_sha(s) for s in scans],
            "finite_share": float(np.isfinite(scans).mean()),
            "min_range": float(np.nanmin(np.where(np.isfinite(scans), scans, np.nan))),
            "median_range": float(np.nanmedian(np.where(np.isfinite(scans), scans, np.nan))),
        }
        print("[digest] " + json.dumps({k: out[k] for k in ("sha256_scans", "finite_share", "min_range", "median_range")}), flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(out, f, indent=1)
        if args.save_npz:
            np.savez_compressed(args.save_npz, scans=scans, states=np.array(states), hits=np.stack(hits),
                                pos_w=np.stack(pos_w), quat_w=np.stack(quat_w), poses=np.array(poses))
        sys.stdout.flush()
        os._exit(0)


def main() -> None:
    if args.stage == "digest":
        stage_digest()
    elif args.stage == "tilt":
        stage_tilt()
    elif args.stage == "poses":
        stage_poses()
    elif args.stage == "render":
        stage_render()
    elif args.stage == "compare":
        stage_compare()
    else:
        raise SystemExit(f"stage {args.stage} not written yet")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
