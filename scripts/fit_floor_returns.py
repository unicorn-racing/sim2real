"""Fit the 2D lidar's floor-return model (RacingSimCfg ``scan_floor_*``, ``racing_sim.REAL_HOKUYO_V2``) to the real
Hokuyo's floor returns, and measure any floor model the same way in the real room.

Real data: the 2026-11-11 runs (``~/imu_odometry/data/real/1111/{raw,aligned}``) with the GLIM ground truth and
the room map ``kd_1111_v1_real``, through ``compare_scan_real.py`` (RealRun, RoomMap, fit_floor_plane, imported).

Labels per return (2D endpoint in the room map at the beam's own laser pose; real: deskewed GLIM pose, simulated: the
true pose): 1 wall (cell centre < 0.15 m from an occupied cell), 2 free (free cell, > 0.25 m from every occupied cell,
r > 0.3 m), 3 other, 0 no return. Per scan: the floor line ``1/r = A cos b + B sin b`` fitted robustly to the free
returns below 8 m (>= 30, inliers spanning >= 40 deg). Floor return = free return within 10 % of that line. Statistics:
floor share of the returns, the line at cruise (A, B; r0 = 1/A straight ahead), its regressions on the accelerations,
the floor range straight ahead by longitudinal acceleration, and p_floor = floor / (floor + wall behind the line +
no return) by floor range of the line (the 2026-11-15-floor-mask definitions).

Stages (``drive`` starts the simulator, the others are numpy only):

``label``  per-beam labels, per-scan lines and accelerations of the real runs -> ``<work>/label/<run>.npz``
           (GLIM a_long / a_lat as 0.2 s means, MicroStrain specific force low-passed 50 ms).
``paths``  real GT paths in the room map frame (laser path, ROS base 0.270 m behind it) -> ``<work>/paths.npz``.
``drive``  (Isaac) one physx car per path (``num_envs``; the cars share the room and do not collide), following its
           run with the run's timing (speed = real speed 0.1 s ahead + 1/s x arc-length lag, pure pursuit with
           lookahead 0.5 m + 0.25 s x speed; a car > 1 m off its path is put back on it at rest). Records at 40 Hz the
           scan of the configured model, the level rays' own ranges (``geo``), pose, attitude, laser origin and body
           quaternion; per physics step body velocity and IMU -> ``<work>/drive_<name>.npz``.
``stats``  statistics of the real labels (``--real``) or of a drive (``--drive``; ``--model`` applies a floor model
           offline to the drive's level-ray ranges, as RacingSim.scan() computes it) -> ``--out`` json.
``fit``    the v2 values from the real statistics (all runs), the real statistics of the driven runs and one drive:
           1. lower-edge tilt: the drive's exact lower-edge line at cruise gets the real cruise A and B;
           2. onset = the lower edge of the first floor-range bin whose p_floor exceeds half the table's maximum;
           3. p(r) = pmax / (1 + (r / r50)^k) above the onset, weighted least squares on the p_floor table;
           4. lost = no-return share of the beams that have the floor in reach (r_floor < 8 m) and do not return it,
              minus the drive's own baseline (dropout and geometry);
           5. closed loop on the drive (common random numbers): tilt pitch, roll and the jitter scale s such that the
              simulated statistics have the real cruise A, B and floor share; the jitter's pitch / roll ratio is the
              real residual of A / B after the accelerometer regression (minus the simulator's own), its time constant
              from that residual's lag-1 correlation at 40 Hz.
           Prints the RacingSimCfg values and the cruise pose they hold for (racing_sim.REAL_HOKUYO_V2_POSE: laser height,
           chassis pitch and roll; ``scan_options(laser_height=)`` moves the tilt to a car whose laser stands elsewhere).
           On the 2026-11-16 drive it gives REAL_HOKUYO_V2 to within 0.003 deg (tilt, jitter) and 0.002 s (tau): those
           values came from a first pass of the same procedure with the residual inputs rounded.

    python scripts/fit_floor_returns.py --stage label --work W
    python scripts/fit_floor_returns.py --stage paths --work W
    OMNI_KIT_ACCEPT_EULA=YES python scripts/fit_floor_returns.py --stage drive --work W --name v1 --like-real v1
    python scripts/fit_floor_returns.py --stage stats --work W --real all --out W/real38.json
    python scripts/fit_floor_returns.py --stage stats --work W --real driven --out W/real12.json
    python scripts/fit_floor_returns.py --stage stats --work W --drive W/drive_v1.npz --out W/sim_v1.json
    python scripts/fit_floor_returns.py --stage fit --work W --drive W/drive_v1.npz --out W/fit.json
    OMNI_KIT_ACCEPT_EULA=YES python scripts/fit_floor_returns.py --stage drive --work W --name v2 --like-real v2
    python scripts/fit_floor_returns.py --stage stats --work W --drive W/drive_v2.npz --out W/sim_v2.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _early_stage() -> str:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--stage", default="")
    return p.parse_known_args()[0].stage


STAGE = _early_stage()
DRIVEN = ["slow_2", "slow_normal_1", "fast_1", "fast_2", "fast_normal_1", "fast_normal_2", "very_fast_normal_1",
          "very_fast_normal_2", "launch_2", "launch_normal_1", "launch_normal_2", "overshoot_2"]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stage", required=True, choices=["label", "paths", "drive", "stats", "fit"])
parser.add_argument("--work", required=True, help="folder for labels, paths and drives")
parser.add_argument("--runs", default="", help="label: runs (default all 38); paths / drive: runs (default the 12 driven)")
parser.add_argument("--jobs", type=int, default=8, help="numpy worker processes")
parser.add_argument("--out", default="", help="stats / fit: json to write")
parser.add_argument("--real", default="", help="stats: 'all', 'driven' or a comma list of labelled runs")
parser.add_argument("--drive", default="", help="stats / fit: a drive npz")
parser.add_argument("--model", default="", help="stats: floor model json applied offline to the drive (see floor_scans)")
parser.add_argument("--seed", type=int, default=0)
g = parser.add_argument_group("drive")
g.add_argument("--name", default="drive", help="drive: output <work>/drive_<name>.npz")
g.add_argument("--like-real", default="v2", choices=["v1", "v2"], help="drive: racing_sim.scan_options(like_real)")
g.add_argument("--scan-json", default="{}", help="drive: RacingSimCfg 2D lidar fields on top of --like-real (json)")
g.add_argument("--suspension", default="real")
g.add_argument("--wall-height", type=float, default=1.5)
g.add_argument("--settle", type=float, default=1.5)
g.add_argument("--seconds", type=float, default=0.0, help="drive: reference time [s] (0 = the longest path)")
g.add_argument("--dt", type=float, default=0.005)
if STAGE == "drive":
    from isaaclab.app import add_launcher_args, launch_simulation

    add_launcher_args(parser)
args = parser.parse_args()
if STAGE == "drive" and not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"

import numpy as np  # noqa: E402

ALIGNED = os.path.expanduser("~/imu_odometry/data/real/1111/aligned")
LASER_X = 0.270                     # UNICORN_5.LASER_MOUNT x: laser ahead of the ROS base
P_BINS = [(2.0, 2.5), (2.5, 3.0), (3.0, 3.25), (3.25, 3.5), (3.5, 3.75), (3.75, 4.0), (4.0, 4.5), (4.5, 5.0), (5.0, 5.5),
          (5.5, 6.0), (6.0, 7.0), (7.0, 8.0)]
A_BINS = ((-9, -6), (-6, -4), (-4, -2), (-2, -0.5), (-0.5, 0.5), (0.5, 2), (2, 4), (4, 7), (7, 12))
REACH = 8.0
_C = None


def csr():
    """compare_scan_real.py as a module (its parser reads sys.argv at import: give it a numpy stage)."""
    global _C
    if _C is None:
        saved = sys.argv
        sys.argv = ["compare_scan_real.py", "--stage", "compare"]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import compare_scan_real as C
        sys.argv = saved
        _C = C
    return _C


def lowpass(t, x, tau):
    """Causal first-order low-pass (time constant tau [s]) on irregular samples."""
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        a = 1.0 - math.exp(-max(t[i] - t[i - 1], 0.0) / tau)
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def fit_lines(cls, rng, ang):
    """Per-scan robust floor line (A, B, inliers, span [deg]) on the free returns below 8 m."""
    C = csr()
    fit = np.full((len(cls), 4), np.nan)
    for j in range(len(cls)):
        m = (cls[j] == 2) & (rng[j] < 8.0)
        if m.sum() < 30:
            continue
        f = C.fit_floor_plane(ang[m], rng[j][m].astype(np.float64))
        if f is None:
            continue
        A, B, w = f
        fit[j] = [A, B, w.sum(), math.degrees(np.ptp(ang[m][w]))]
    return fit


# ============================================================================================== label
def label_job(name):
    from scipy.ndimage import uniform_filter1d

    C = csr()
    calib = C.load_calib()
    rmap = C.RoomMap()
    run = C.RealRun(name, calib)
    run.set_offset_centre(rmap)
    idx = run.valid_scans()
    cls = np.zeros((len(idx), run.nbeam), np.uint8)
    for pts, sc, th, r, ib in run.points(idx, rmax=C.NO_RETURN, with_beam=True):
        d, st = rmap.lookup(pts[:, 0], pts[:, 1])
        js = np.searchsorted(idx, sc)
        c = np.full(len(r), 3, np.uint8)
        c[d < 0.15] = 1
        c[(d > C.FLOOR_MIN_DIST) & (st == 0) & (r > 0.3)] = 2
        cls[js, ib] = c
    rng = run.ranges[idx].astype(np.float32)
    fit = fit_lines(cls, rng, run.angles)
    t_mid = run.t_scan[idx] + run.tau + 0.5 * run.span
    pV, _ = run.attitude_V_floor(t_mid)
    d = np.load(os.path.join(ALIGNED, name + ".npz"))
    t = d["t_abs"].astype(np.float64)
    vx = d["lin_vel_b"][:, 0].astype(np.float64)
    along = uniform_filter1d(np.gradient(uniform_filter1d(vx, 40), t), 40)
    alat = uniform_filter1d(vx * d["ang_vel_b"][:, 2].astype(np.float64), 40)
    z = np.load(os.path.join(C.RAW_DIR, name + ".npz"))
    o = np.argsort(z["ms_th"].astype(np.float64), kind="stable")
    ms, tm = z["ms"][o], z["ms_th"].astype(np.float64)[o]
    np.savez_compressed(os.path.join(args.work, "label", name + ".npz"), cls=cls, rng=rng.astype(np.float16), ang=run.angles,
                        fit=fit, pitch=pV, a_long=np.interp(t_mid, t, along), a_lat=np.interp(t_mid, t, alat),
                        v=np.interp(t_mid, t, uniform_filter1d(vx, 40)), spin=np.interp(t_mid, t, d["spin"].astype(float)) > 0,
                        fx=np.interp(t_mid, tm, lowpass(tm, -ms[:, 0].astype(np.float64), 0.05)),
                        fy=np.interp(t_mid, tm, lowpass(tm, -ms[:, 1].astype(np.float64), 0.05)))
    return name, len(idx), int((cls == 2).sum())


def stage_label():
    from concurrent.futures import ProcessPoolExecutor

    os.makedirs(os.path.join(args.work, "label"), exist_ok=True)
    runs = [s for s in args.runs.split(",") if s] or sorted(
        os.path.basename(f)[:-4] for f in glob.glob(os.path.join(csr().RAW_DIR, "*.npz")) if not os.path.basename(f).startswith("damaged"))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r in ex.map(label_job, runs):
            print("[label]", r, flush=True)


# ============================================================================================== paths
def stage_paths():
    C = csr()
    calib = C.load_calib()
    rmap = C.RoomMap()
    out = {}
    runs = [s for s in args.runs.split(",") if s] or DRIVEN
    for name in runs:
        run = C.RealRun(name, calib)
        run.set_offset_centre(rmap)
        t = np.arange(run.t_gt[0] + 0.1, run.t_gt[-1] - 0.1, 0.01)
        p, R = run.laser_pose(t)
        M = R.as_matrix()
        lxy = run.correct_xy(p[:, :2])
        yaw = np.unwrap(np.arctan2(M[:, 1, 0], M[:, 0, 0]) + run.off_yaw) - calib["dyaw"]
        bx, by = lxy[:, 0] - LASER_X * np.cos(yaw), lxy[:, 1] - LASER_X * np.sin(yaw)
        v, _ = run.speed_yawrate(t)
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(bx), np.diff(by)))]
        for k, val in (("t", t - t[0]), ("x", bx), ("y", by), ("yaw", yaw), ("v", v), ("s", s)):
            out[f"{name}__{k}"] = val
        print(f"[paths] {name:20s} {t[-1] - t[0]:6.1f} s, {s[-1]:6.1f} m, v max {v.max():.2f} m/s", flush=True)
    out["runs"] = np.array(runs)
    np.savez_compressed(os.path.join(args.work, "paths.npz"), **out)


# ============================================================================================== drive
def stage_drive():
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg, scan_options
    from unicorn_sim.vehicles import UNICORN_5 as car

    P = np.load(os.path.join(args.work, "paths.npz"))
    runs = [s for s in args.runs.split(",") if s] or [str(x) for x in P["runs"]]
    E = len(runs)
    paths = [{k: P[f"{r}__{k}"] for k in ("t", "x", "y", "yaw", "v", "s")} for r in runs]
    t_ref_max = args.seconds if args.seconds > 0 else max(p["t"][-1] for p in paths)
    lidar = scan_options(args.like_real)
    for k, v in json.loads(args.scan_json).items():
        lidar[k] = tuple(v) if isinstance(v, list) else v

    def cp(x):        # on the CPU device .cpu().numpy() is a view of a buffer the simulator overwrites
        x = x.torch if hasattr(x, "torch") else x
        return np.array(x.cpu().numpy(), copy=True)

    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml=csr().MAP_YAML, wall_height=args.wall_height, sensors=("scan", "imu"),
                                    num_envs=E, dynamics="physx", suspension=args.suspension, seed=args.seed, **lidar), sim)
        sim.reset()
        rs.start()
        dev = rs.device
        rs.reset(torch.tensor([[p["x"][0], p["y"][0], p["yaw"][0]] for p in paths], dtype=torch.float32, device=dev))
        dt = rs.dt
        n_settle = int(round(args.settle / dt))
        scan_dec = int(round(1.0 / (40.0 * dt)))
        amin, ainc, nb = rs.scan_geometry()
        k_near = np.zeros(E, dtype=np.int64)
        active = np.ones(E, dtype=bool)
        resets = [[] for _ in range(E)]
        steer, vcmd = np.zeros(E), np.zeros(E)
        rec = {k: [] for k in ("t", "x", "y", "yaw", "roll", "pitch", "lx", "ly", "lz", "qx", "qy", "qz", "qw", "active")}
        stp = {k: [] for k in ("t", "vx", "wz", "ax", "ay")}
        geo_l, scan_l = [], []
        t0 = time.time()
        for n in range(n_settle + int(math.ceil((t_ref_max + 0.5) / dt))):
            t_rel = (n - n_settle) * dt
            if n % 2 == 0:
                x, y, yaw = (cp(a).astype(np.float64) for a in rs.pose())
                vx = cp(rs.twist()[0]).astype(np.float64)
                for e in range(E):
                    p = paths[e]
                    i_ref = min(int(round(max(t_rel, 0.0) / 0.01)), len(p["t"]) - 1)
                    if t_rel < 0.0 or not active[e] or i_ref >= len(p["t"]) - 1:
                        active[e] = active[e] and not (t_rel >= 0.0 and i_ref >= len(p["t"]) - 1)
                        vcmd[e] = steer[e] = 0.0
                        continue
                    lo, hi = max(0, k_near[e] - 10), min(len(p["t"]), k_near[e] + 150)
                    d2 = (p["x"][lo:hi] - x[e]) ** 2 + (p["y"][lo:hi] - y[e]) ** 2
                    k = lo + int(np.argmin(d2))
                    k_near[e] = k
                    if math.sqrt(float(d2[k - lo])) > 1.0:
                        resets[e].append(round(t_rel, 3))
                        rs.reset(torch.tensor([[p["x"][i_ref], p["y"][i_ref], p["yaw"][i_ref]]], dtype=torch.float32,
                                              device=dev), env_ids=torch.tensor([e], device=dev))
                        k_near[e] = i_ref
                        vcmd[e] = steer[e] = 0.0
                        continue
                    vcmd[e] = float(np.clip(p["v"][min(i_ref + 10, len(p["v"]) - 1)] + (p["s"][i_ref] - p["s"][k]), 0.0, 10.0))
                    j = min(max(int(np.searchsorted(p["s"], p["s"][k] + 0.5 + 0.25 * max(vx[e], 0.0))), k + 1), len(p["s"]) - 1)
                    dxw, dyw = p["x"][j] - x[e], p["y"][j] - y[e]
                    c, s_ = math.cos(yaw[e]), math.sin(yaw[e])
                    lxl, lyl = c * dxw + s_ * dyw, -s_ * dxw + c * dyw
                    steer[e] = math.atan2(2.0 * car.WHEELBASE * math.sin(math.atan2(lyl, lxl)), max(math.hypot(lxl, lyl), 0.2))
                rs.set_command(torch.as_tensor(vcmd, dtype=torch.float32), torch.as_tensor(steer, dtype=torch.float32))
            rs.step()
            vb = cp(rs.robot.data.root_link_lin_vel_b)
            wb = cp(rs.robot.data.root_link_ang_vel_b)
            acc = cp(rs.imu()[1])
            for k_, v_ in (("t", np.full(E, t_rel)), ("vx", vb[:, 0]), ("wz", wb[:, 2]), ("ax", acc[:, 0]), ("ay", acc[:, 1])):
                stp[k_].append(np.asarray(v_, np.float32))
            if (n + 1) % scan_dec == 0 and t_rel >= -0.25:
                scan_l.append(cp(rs.scan()).astype(np.float32))
                d = rs.scene["scan"].data
                org = rs.scan_origin()
                hits = d.ray_hits_w.torch if hasattr(d.ray_hits_w, "torch") else d.ray_hits_w
                geo = cp(torch.linalg.norm(hits - org.unsqueeze(1), dim=-1)).astype(np.float32)
                geo_l.append(np.where(np.isfinite(geo), geo, np.inf).astype(np.float32))
                q, o = cp(d.quat_w), cp(org)
                x, y, yaw = (cp(a) for a in rs.pose())
                roll, pitch, _ = (cp(a) for a in rs.attitude())
                for k_, v_ in (("t", np.full(E, t_rel)), ("x", x), ("y", y), ("yaw", yaw), ("roll", roll), ("pitch", pitch),
                               ("lx", o[:, 0]), ("ly", o[:, 1]), ("lz", o[:, 2]), ("qx", q[:, 0]), ("qy", q[:, 1]),
                               ("qz", q[:, 2]), ("qw", q[:, 3]), ("active", active & (t_rel >= 0))):
                    rec[k_].append(np.array(v_, copy=True))
            if n % 4000 == 0:
                print(f"[drive] t {t_rel:6.1f} s, {time.time() - t0:5.0f} s wall, active {int(active.sum())}", flush=True)
            if t_rel > 0 and not active.any():
                break
        out = {f"rec_{k}": np.stack(v, axis=1) for k, v in rec.items()}
        out.update({f"step_{k}": np.stack(v, axis=1) for k, v in stp.items()})
        out["geo"], out["scan"] = np.stack(geo_l, axis=1), np.stack(scan_l, axis=1)
        conf = {"runs": runs, "lidar": {k: (list(v) if isinstance(v, tuple) else v) for k, v in lidar.items()},
                "scan_config": rs.scan_config(), "suspension": args.suspension, "wall_height": args.wall_height,
                "seed": args.seed, "dt": dt, "angles": [amin, ainc, nb], "resets": resets, "seconds_wall": time.time() - t0}
        out["conf"] = np.array(json.dumps(conf))
        path = os.path.join(args.work, f"drive_{args.name}.npz")
        np.savez(path, **out)
        print(f"[drive] {path}: {out['geo'].shape[1]} scans per car, resets {[len(r) for r in resets]}, "
              f"{time.time() - t0:.0f} s", flush=True)
        sys.stdout.flush()
        os._exit(0)


# ============================================================================================== floor model (numpy)
def floor_range(rec, e, ang, tilt_deg, dtilt=None):
    """(S, beams) distance from the laser to where the lower edge meets z = 0, as RacingSim.scan(); dtilt (S, 2) [deg]."""
    from scipy.spatial.transform import Rotation

    q = np.stack([rec["qx"][e], rec["qy"][e], rec["qz"][e], rec["qw"][e]], axis=-1)
    R = Rotation.from_quat(q).as_matrix()
    dt = np.zeros((len(q), 2)) if dtilt is None else dtilt
    p = np.radians(tilt_deg[0] + dt[:, 0])[:, None]
    r = np.radians(tilt_deg[1] + dt[:, 1])[:, None]
    u0, u1, u2 = np.cos(ang)[None, :], np.sin(ang)[None, :] * np.cos(r), np.sin(ang)[None, :] * np.sin(r)
    dx, dy, dz = u0 * np.cos(p) + u2 * np.sin(p), u1, -u0 * np.sin(p) + u2 * np.cos(p)
    down = -(R[:, 2, 0:1] * dx + R[:, 2, 1:2] * dy + R[:, 2, 2:3] * dz)
    with np.errstate(divide="ignore"):
        return np.where(down > 1e-6, rec["lz"][e].astype(np.float64)[:, None] / np.maximum(down, 1e-6), np.inf)


def floor_scans(m, geo, rec, e, ang, gen):
    """Scans of one car with floor model m from its level-ray ranges (numpy twin of RacingSim.scan(), own draws).
    m: {"kind": "v1", "tilt", "prob", "near", "far", "lost"} or {"kind": "v2", "tilt", "on", "pmax", "r50", "k", "lost",
    "reach", "jitter": [sd pitch, sd roll [deg], tau [s]]}; common: "dropout" 0.005, "noise" 0.003, "max_range" 30."""
    rng = geo.astype(np.float64).copy()
    rng[~np.isfinite(rng) | (rng > m.get("max_range", 30.0))] = np.inf
    dtilt = None
    if m.get("jitter"):
        sp, sr, tau = m["jitter"]
        rho = math.exp(-0.025 / tau)
        w = gen.standard_normal((len(rng), 2)) * np.array([sp, sr]) * math.sqrt(1 - rho * rho)
        dtilt = np.empty((len(rng), 2))
        dtilt[0] = gen.standard_normal(2) * np.array([sp, sr])
        for i in range(1, len(rng)):
            dtilt[i] = rho * dtilt[i - 1] + w[i]
    rf = floor_range(rec, e, ang, m["tilt"], dtilt)
    u = gen.random(rng.shape)
    if m["kind"] == "v1":
        meets = (rf < rng) & (rf <= m["far"])
        p = m["prob"] * np.clip((m["far"] - rf) / (m["far"] - m["near"]), 0.0, 1.0) * (rf >= m["near"])
    else:
        meets = (rf < rng) & (rf <= m.get("reach", REACH))
        with np.errstate(over="ignore"):
            p = np.where(rf >= m["on"], m["pmax"] / (1.0 + (np.maximum(rf, 1e-6) / m["r50"]) ** m["k"]), 0.0)
    floor = meets & (u < p)
    lost = meets & ~floor & (u < p + m["lost"] * (1.0 - p))
    rng = np.where(lost, np.inf, np.where(floor, rf, rng))
    rng = np.where(gen.random(rng.shape) < m.get("dropout", 0.005), np.inf, rng)
    fin = np.isfinite(rng)
    return np.where(fin, np.maximum(rng + gen.standard_normal(rng.shape) * m.get("noise", 0.003), 0.06), rng)


# ============================================================================================== statistics
def scan_stats(cls, r, b, fit, nr):
    ok = np.isfinite(fit[:, 0]) & (fit[:, 3] >= 40)
    A, B = np.where(ok, fit[:, 0], np.nan), np.where(ok, fit[:, 1], np.nan)
    qm = A[:, None] * np.cos(b)[None, :] + B[:, None] * np.sin(b)[None, :]
    valid = cls > 0
    q = np.where(valid, 1 / np.maximum(r, 1e-3), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        online = (cls == 2) & (np.abs(q - qm) < 0.1 * np.abs(qm)) & (qm > 0)
        rf = np.where(qm > 0, 1 / qm, np.inf)
        wallb = (cls == 1) & (q < qm * 0.9)
    floor = np.where(ok[:, None], online, (cls == 2) & ~ok[:, None] & (np.abs(b)[None, :] <= math.pi / 2) & (r < 8))
    prob = []
    for lo, hi in P_BINS:
        z = ok[:, None] & (rf >= lo) & (rf < hi)
        prob.append([int((z & online).sum()), int((z & wallb).sum()), int((z & nr).sum())])
    edges = np.arange(-135, 136, 15)
    deg = np.degrees(b)
    byb = [[int(floor[:, (deg >= lo) & ((deg < hi) if hi < 135 else (deg <= hi))].sum()),
            int(nr[:, (deg >= lo) & ((deg < hi) if hi < 135 else (deg <= hi))].sum()),
            int(((deg >= lo) & ((deg < hi) if hi < 135 else (deg <= hi))).sum() * len(cls))] for lo, hi in zip(edges[:-1], edges[1:])]
    tot = dict(returns=int(valid.sum()), beams=int(cls.size), floor=int(floor.sum()), no_return=int(nr.sum()),
               scans=int(len(cls)), scans_fit=int(ok.sum()))
    return tot, prob, byb, {"A": A, "B": B, "floor": floor.sum(1), "returns": valid.sum(1)}


def summarize(per_run, feats):
    names = sorted(per_run)
    tot = {k: int(sum(per_run[n][0][k] for n in names)) for k in per_run[names[0]][0]}
    prob = np.sum([np.array(per_run[n][1], float) for n in names], axis=0)
    byb = np.sum([np.array(per_run[n][2], float) for n in names], axis=0)
    S = {k: np.concatenate([per_run[n][3][k] for n in names]) for k in per_run[names[0]][3]}
    F = {k: np.concatenate([feats[n][k] for n in names]) for k in feats[names[0]]}
    out = {"runs": names, "totals": tot, "floor_share_of_returns": tot["floor"] / tot["returns"],
           "no_return_share_of_beams": tot["no_return"] / tot["beams"], "scans_with_line_share": tot["scans_fit"] / tot["scans"],
           "p_floor": [{"r_floor": [lo, hi], "floor": int(p[0]), "wall_beyond": int(p[1]), "no_return": int(p[2]),
                        "p_floor": float(p[0] / p.sum()) if p.sum() else None,
                        "p_no_return": float(p[2] / p.sum()) if p.sum() else None,
                        "no_return_of_not_floor": float(p[2] / (p[1] + p[2])) if p[1] + p[2] else None}
                       for (lo, hi), p in zip(P_BINS, prob)],
           "by_bearing_15deg": {"edges_deg": list(range(-135, 136, 15)), "floor_share_of_beams": (byb[:, 0] / byb[:, 2]).tolist(),
                                "no_return_share": (byb[:, 1] / byb[:, 2]).tolist()}}
    ok = np.isfinite(S["A"])
    drive = ok & (F["v"] > 1.0) & ~F["spin"]
    st = drive & (np.abs(F["a_lat"]) < 2)

    def lin(x, y):
        if len(x) < 20:
            return None
        c = np.polyfit(x, y, 1)
        return {"slope": float(c[0]), "intercept": float(c[1]), "corr": float(np.corrcoef(x, y)[0, 1]), "n": int(len(x))}
    out["regressions"] = {"A_on_a_long": lin(F["a_long"][st], S["A"][st]), "A_on_fx": lin(F["fx"][st], S["A"][st]),
                          "B_on_fy": lin(F["fy"][drive], S["B"][drive]), "A_on_pitch_rad": lin(F["pitch"][st], S["A"][st])}
    for key, x, y, m in (("A", F["fx"], S["A"], st), ("B", F["fy"], S["B"], drive)):
        if m.sum() > 20:
            c = np.polyfit(x[m], y[m], 1)
            res = np.full(len(y), np.nan)
            res[m] = y[m] - np.polyval(c, x[m])
            a, b2 = res[:-1], res[1:]
            mm = np.isfinite(a) & np.isfinite(b2)
            out["regressions"][f"{key}_residual"] = {"sd": float(np.nanstd(res[m])), "lag1": float(np.corrcoef(a[mm], b2[mm])[0, 1])}
    cr = st & (np.abs(F["a_long"]) < 0.5)
    crb = drive & (np.abs(F["a_lat"]) < 0.5)
    out["cruise"] = {"scans_with_line": int(cr.sum()), "A_median": float(np.median(S["A"][cr])) if cr.sum() else None,
                     "B_median": float(np.median(S["B"][crb])) if crb.sum() else None,
                     "r0_median_m": float(np.median(1 / S["A"][cr])) if cr.sum() else None}
    out["by_a_long"] = []
    for lo, hi in A_BINS:
        m = st & (F["a_long"] >= lo) & (F["a_long"] < hi)
        m2 = (F["v"] > 1.0) & ~F["spin"] & (np.abs(F["a_lat"]) < 2) & (F["a_long"] >= lo) & (F["a_long"] < hi)
        out["by_a_long"].append({"a_long": [lo, hi], "scans": int(m2.sum()), "scans_with_line": int(m.sum()),
                                 "r0_median_m": float(np.median(1 / S["A"][m])) if m.sum() > 10 else None,
                                 "floor_share": float(S["floor"][m2].sum() / max(S["returns"][m2].sum(), 1)) if m2.sum() >= 20 else None})
    return out


def real_job(path):
    d = np.load(path)
    cls, r = d["cls"], d["rng"].astype(np.float64)
    st = scan_stats(cls, r, d["ang"], d["fit"], (cls == 0) & (r > 59))
    return os.path.basename(path)[:-4], st, {k: d[k] for k in ("a_long", "a_lat", "v", "spin", "fx", "fy", "pitch")}


_W: dict = {}


def sim_job(a):
    """One car of a drive: labels at the true laser pose and attitude, lines, statistics, accelerations."""
    from scipy.ndimage import uniform_filter1d
    from scipy.spatial.transform import Rotation

    path, e, model, seed = a
    C = csr()
    if path not in _W:
        D = np.load(path)
        conf = json.loads(str(D["conf"]))
        amin, ainc, nb = conf["angles"]
        _W[path] = (D, conf, amin + ainc * np.arange(int(nb)), C.RoomMap(), {k[4:]: D[k] for k in D.files if k.startswith("rec_")})
    D, conf, ang, rmap, rec = _W[path]
    act = rec["active"][e].astype(bool) & (rec["t"][e] >= 0.5)
    scan = D["scan"][e] if model is None else floor_scans(model, D["geo"][e], rec, e, ang, np.random.default_rng([seed, e]))
    R = Rotation.from_quat(np.stack([rec["qx"][e], rec["qy"][e], rec["qz"][e], rec["qw"][e]], axis=-1)[act]).as_matrix()
    r = scan[act].astype(np.float64)
    ok = np.isfinite(r) & (r <= 30.0)
    dw = np.einsum("sij,bj->sbi", R, np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=-1))
    rr = np.where(ok, r, 0.0)
    px = rec["lx"][e][act][:, None] + rr * dw[..., 0]
    py = rec["ly"][e][act][:, None] + rr * dw[..., 1]
    d, sta = (v.reshape(r.shape) for v in rmap.lookup(px.ravel(), py.ravel()))
    cls = np.full(r.shape, 3, np.uint8)
    cls[d < 0.15] = 1
    cls[(d > C.FLOOR_MIN_DIST) & (sta == 0) & (r > 0.3)] = 2
    cls[~ok] = 0
    r = np.where(ok, r, np.inf)
    st = scan_stats(cls, r, ang, fit_lines(cls, r, ang), cls == 0)
    t = D["step_t"][e].astype(np.float64)
    vx = D["step_vx"][e].astype(np.float64)
    ts = rec["t"][e][act].astype(np.float64)
    feats = {"a_long": np.interp(ts, t, uniform_filter1d(np.gradient(uniform_filter1d(vx, 40), t), 40)),
             "a_lat": np.interp(ts, t, uniform_filter1d(vx * D["step_wz"][e].astype(np.float64), 40)),
             "v": np.interp(ts, t, uniform_filter1d(vx, 40)), "spin": np.zeros(len(ts), bool),
             "fx": np.interp(ts, t, lowpass(t, D["step_ax"][e].astype(np.float64), 0.05)),
             "fy": np.interp(ts, t, lowpass(t, D["step_ay"][e].astype(np.float64), 0.05)),
             "pitch": rec["pitch"][e][act].astype(np.float64)}
    return conf["runs"][e], st, feats


_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=args.jobs)
    return _POOL


def real_stats(which: str) -> dict:
    files = sorted(glob.glob(os.path.join(args.work, "label", "*.npz")))
    if which == "driven":
        files = [f for f in files if os.path.basename(f)[:-4] in DRIVEN]
    elif which != "all":
        files = [f for f in files if os.path.basename(f)[:-4] in which.split(",")]
    res = list(pool().map(real_job, files))
    return summarize({n: s for n, s, _ in res}, {n: f for n, _, f in res})


def sim_stats(drive: str, model=None, seed=0) -> dict:
    E = len(json.loads(str(np.load(drive)["conf"]))["runs"])
    res = list(pool().map(sim_job, [(drive, e, model, seed) for e in range(E)]))
    return summarize({n: s for n, s, _ in res}, {n: f for n, _, f in res})


def stage_stats():
    if args.real:
        out = real_stats(args.real)
        out["source"] = {"real": args.real, "labels": os.path.join(args.work, "label")}
    else:
        model = json.loads(args.model) if args.model else None
        out = sim_stats(args.drive, model, args.seed)
        out["source"] = {"drive": os.path.abspath(args.drive), "model": model, "seed": args.seed}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("floor_share_of_returns", "no_return_share_of_beams", "scans_with_line_share", "cruise")}))


# ============================================================================================== fit
def stage_fit():
    from scipy.ndimage import uniform_filter1d
    from scipy.optimize import least_squares

    real_all, real_drv = real_stats("all"), real_stats("driven")
    D = np.load(args.drive)
    conf = json.loads(str(D["conf"]))
    rec = {k[4:]: D[k] for k in D.files if k.startswith("rec_")}
    sim0 = sim_stats(args.drive)                                   # the drive's own scans (its baseline)
    # 1. tilt: exact lower-edge line of the drive at cruise -> the real cruise A, B
    masks = []
    for e in range(len(conf["runs"])):
        t, vx = D["step_t"][e].astype(np.float64), D["step_vx"][e].astype(np.float64)
        ts = rec["t"][e].astype(np.float64)
        al = np.interp(ts, t, uniform_filter1d(np.gradient(uniform_filter1d(vx, 40), t), 40))
        at = np.interp(ts, t, uniform_filter1d(vx * D["step_wz"][e].astype(np.float64), 40))
        act = rec["active"][e].astype(bool) & (ts >= 0.5) & (np.interp(ts, t, uniform_filter1d(vx, 40)) > 1.0)
        masks.append((act & (np.abs(al) < 0.5) & (np.abs(at) < 2.0), act & (np.abs(at) < 0.5)))
    ang2 = np.array([0.0, math.pi / 2])

    def line(tilt):
        A = np.concatenate([1.0 / floor_range(rec, e, ang2, tilt)[mA, 0] for e, (mA, _) in enumerate(masks)])
        B = np.concatenate([1.0 / floor_range(rec, e, ang2, tilt)[mB, 1] for e, (_, mB) in enumerate(masks)])
        return np.array([np.median(A), np.median(B)])

    tgt = np.array([real_all["cruise"]["A_median"], real_all["cruise"]["B_median"]])
    tilt = np.array(conf["lidar"].get("scan_floor_tilt_deg", [2.95, -0.45]), float)
    for _ in range(6):
        f = line(tilt)
        if np.all(np.abs(f - tgt) < 1e-5):
            break
        J = np.stack([(line(tilt + d) - f) / 0.01 for d in (np.array([0.01, 0.0]), np.array([0.0, 0.01]))], axis=1)
        tilt = tilt + np.linalg.solve(J, tgt - f)
    h = float(np.median(np.concatenate([rec["lz"][e][m] for e, (m, _) in enumerate(masks)])))
    pose = {"laser_height_m": round(h, 4),           # racing_sim.REAL_HOKUYO_V2_POSE: the drive's cruise pose
            "pitch_deg": round(float(np.degrees(np.median(np.concatenate([rec["pitch"][e][m] for e, (m, _) in enumerate(masks)])))), 3),
            "roll_deg": round(float(np.degrees(np.median(np.concatenate([rec["roll"][e][m] for e, (_, m) in enumerate(masks)])))), 3)}
    # 2.-3. onset and p(r)
    rows = [r for r in real_all["p_floor"] if r["p_floor"] is not None]
    lo, hi = np.array([r["r_floor"][0] for r in rows]), np.array([r["r_floor"][1] for r in rows])
    p = np.array([r["p_floor"] for r in rows])
    n = np.array([r["floor"] + r["wall_beyond"] + r["no_return"] for r in rows], float)
    on = float(lo[np.argmax(p > 0.5 * p.max())])
    sel = lo >= on - 1e-9

    def bin_avg(q, a, b):
        return np.array([np.mean(q[0] / (1.0 + (np.arange(x0 + 0.005, x1, 0.01) / q[1]) ** q[2])) for x0, x1 in zip(a, b)])
    lsq = least_squares(lambda q: np.sqrt(n[sel]) * (bin_avg(q, lo[sel], hi[sel]) - p[sel]), [0.8, 4.1, 10.0],
                        bounds=([0.0, 3.0, 1.0], [1.0, 8.0, 40.0]))
    pmax, r50, k = (float(v) for v in lsq.x)
    # 4. lost
    nr = sum(r["no_return"] for r in real_all["p_floor"] if r["r_floor"][1] <= REACH + 1e-9)
    nf = sum(r["no_return"] + r["wall_beyond"] for r in real_all["p_floor"] if r["r_floor"][1] <= REACH + 1e-9)
    base = next(r["no_return_of_not_floor"] for r in sim0["p_floor"] if r["r_floor"] == [6.0, 7.0])
    if conf["scan_config"].get("scan_floor_model", "v1") != "v1" or conf["scan_config"]["scan_floor_range"][1] > 6.0:
        base = float(conf["scan_config"].get("scan_dropout", 0.005))   # the drive's model already loses beams at 6-7 m
    lost = nr / nf - base
    # 5. closed loop: tilt and jitter scale -> the driven runs' cruise A, B and floor share
    ra, rb = real_all["regressions"]["A_residual"], real_all["regressions"]["B_residual"]
    sa, sb = sim0["regressions"]["A_residual"], sim0["regressions"]["B_residual"]
    sp0 = math.degrees(math.sqrt(max(ra["sd"] ** 2 - sa["sd"] ** 2, 0.0)) * h)
    sr0 = math.degrees(math.sqrt(max(rb["sd"] ** 2 - sb["sd"] ** 2, 0.0)) * h)
    tau = -0.025 / math.log(ra["lag1"])

    def model(x):
        return {"kind": "v2", "tilt": [float(x[0]), float(x[1])], "on": on, "pmax": pmax, "r50": r50, "k": k, "lost": lost,
                "reach": REACH, "jitter": [float(x[2] * sp0), float(x[2] * sr0), tau]}

    def meas(x):
        o = sim_stats(args.drive, model(x), args.seed)
        return np.array([o["cruise"]["A_median"], o["cruise"]["B_median"], o["floor_share_of_returns"]]), o
    target = np.array([real_drv["cruise"]["A_median"], real_drv["cruise"]["B_median"], real_drv["floor_share_of_returns"]])
    x = np.array([tilt[0], tilt[1], 1.0])
    hist = []
    for it in range(5):
        f, full = meas(x)
        hist.append({"x": x.tolist(), "f": f.tolist()})
        print(f"[fit] closed loop {it}: tilt {x[0]:.3f} {x[1]:.3f} jitter scale {x[2]:.3f} -> A {f[0]:.4f} B {f[1]:.4f} "
              f"floor share {f[2]:.4f} (targets {target[0]:.4f} {target[1]:.4f} {target[2]:.4f})", flush=True)
        if np.all(np.abs(f - target) < np.array([0.003, 0.002, 0.002])):
            break
        J = np.stack([(meas(x + d)[0] - f) / d.max() for d in np.diag([0.05, 0.05, 0.25])], axis=1)
        x = np.maximum(x + np.clip(np.linalg.solve(J, target - f), -np.array([0.3, 0.3, 1.0]), [0.3, 0.3, 1.0]), [0.5, -3.0, 0.0])
    m = model(x)
    cfg = {"scan_floor_tilt_deg": [round(m["tilt"][0], 3), round(m["tilt"][1], 3)], "scan_floor_model": "v2",
           "scan_floor_prob": round(pmax, 3), "scan_floor_range": [on, REACH], "scan_floor_r50": round(r50, 3),
           "scan_floor_k": round(k, 2), "scan_floor_lost": round(lost, 3),
           "scan_floor_jitter_deg": [round(m["jitter"][0], 3), round(m["jitter"][1], 3)], "scan_floor_jitter_tau": round(tau, 3)}
    out = {"racing_sim_cfg": cfg, "reference_pose": pose, "model": m, "open_loop_tilt_deg": tilt.tolist(), "laser_height_cruise_m": h,
           "jitter_open_loop_deg": [sp0, sr0], "closed_loop": hist, "targets": target.tolist(), "achieved": f.tolist(),
           "real_all": {k_: real_all[k_] for k_ in ("floor_share_of_returns", "cruise", "regressions", "p_floor")},
           "real_driven": {k_: real_drv[k_] for k_ in ("floor_share_of_returns", "cruise")}, "drive": os.path.abspath(args.drive)}
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    print("[fit] RacingSimCfg:", json.dumps(cfg))
    print("[fit] REAL_HOKUYO_V2_POSE:", json.dumps(pose))


def main():
    {"label": stage_label, "paths": stage_paths, "drive": stage_drive, "stats": stage_stats, "fit": stage_fit}[args.stage]()


if __name__ == "__main__":
    main()
    if _POOL is not None:
        _POOL.shutdown()  # os._exit skips the executor's own shutdown, which would leave its workers running
    sys.stdout.flush()
    os._exit(0)
