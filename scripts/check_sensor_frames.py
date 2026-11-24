"""Geometric check of the simulated sensor frames, and of the old 2D lidar origin bit for bit.

``--stage geometry``
    A closed room (6 m x 4 m inside, walls 3 m high) built from a generated occupancy map on the
    flat ground, with cars at 8 poses. Every 2D lidar range and every Mid-360 point of ``RacingSim``
    is compared with a ray cast done here against the planes of the room, from the car's true 3D
    pose (USD body pose and the ROS base offset) and the static transforms the ROS bridge
    publishes (``UNICORN_5.static_transforms``). The same is done for the computations before
    2026-11-15 (2D ranges with ``scan_from_laser=False``; Mid-360 points relative to the chassis
    origin in the chassis orientation) to show that the check sees the error. Floor hits are checked
    as well (range and hit height against the plane z = 0, apart from the walls); ``--scan-tilt-deg``
    tilts the 2D scan plane so that its rays meet the floor, ``--lidar-ground plane`` checks the floor
    the ray casters saw before 2026-11-15 (``RacingSimCfg.lidar_ground``).
``--stage digest``
    Scans with ``scan_from_laser=False`` at the 8 raceline poses of
    ``compare_scan_real.py --stage digest``, hashed the same way: the hash must equal that of the
    default lidar before 2026-11-15 (map ``f``, noise 0: ``e6961c45...``; noise 0.01: ``c554650c...``).

    python scripts/check_sensor_frames.py --stage geometry --dynamics physx --out geo_physx.json
    python scripts/check_sensor_frames.py --stage geometry --dynamics single_track --mid360-pitch-deg 15 --out g.json
    python scripts/check_sensor_frames.py --stage geometry --scan-tilt-deg 2.95,-0.45 [--lidar-ground plane] --out g.json
    python scripts/check_sensor_frames.py --stage digest --map <stack>/maps/f/f.yaml --scan-noise 0 --out d.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stage", required=True, choices=["geometry", "digest"])
parser.add_argument("--out", default="", help="json to write")
parser.add_argument("--dynamics", default="physx", choices=["physx", "single_track"], help="geometry")
parser.add_argument("--mid360-pitch-deg", type=float, default=None,
                    help="geometry: mount the Mid-360 with this nose-down pitch [deg] (rays and transform) instead of "
                         "UNICORN_5.LIVOX_PITCH_DEG, to check that the mount rotation is undone")
parser.add_argument("--scan-tilt-deg", default="0,0",
                    help="geometry: RacingSimCfg.scan_tilt_deg, pitch,roll [deg] of the 2D scan plane (rays and expected "
                         "directions), e.g. 2.95,-0.45 to put the forward beams on the floor 3.4 m ahead")
parser.add_argument("--lidar-ground", default="tiles", choices=["tiles", "plane"],
                    help="RacingSimCfg.lidar_ground: the floor the ray casters intersect (plane = before 2026-11-15)")
parser.add_argument("--settle", type=float, default=0.5, help="geometry: seconds stepped at rest before the first check")
parser.add_argument("--tol", type=float, default=0.01, help="geometry: the check passes when every error is below this [m]")
parser.add_argument("--save-npz", default="", help="geometry: also save the Mid-360 points, hits and expected ranges here")
parser.add_argument("--map", default="", help="digest: map_server yaml")
parser.add_argument("--scan-noise", type=float, default=0.0, help="digest: RacingSimCfg.scan_noise_std [m]")
parser.add_argument("--poses", type=int, default=8, help="digest: number of poses along the raceline")
add_launcher_args(parser)
args = parser.parse_args()
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"

import numpy as np  # noqa: E402

RES = 0.05
ROOM = (-3.0, 3.0, -2.0, 2.0)
"""Inner wall faces of the room: x_min, x_max, y_min, y_max [m] (cell boundaries of the map)."""
MAP_ORIGIN = (-4.0, -3.0)
MAP_CELLS = (160, 120)
WALL_H = 3.0
POSES = [(1.23, 0.0, 0.0), (-1.0, 0.5, 0.6), (0.3, -0.8, 2.4), (-1.8, -0.2, -1.2),
         (0.0, 1.0, 3.0), (2.0, -1.0, -2.5), (-2.2, 1.2, -0.3), (1.0, 1.0, 1.57)]
"""ROS base frame (x, y, yaw) of each car. Car 0 has its laser 1.500 m from the front wall (x = 3)."""


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_room_map(folder: str) -> str:
    """Occupancy map (png + yaml) of the room: free inside ROOM, occupied around it."""
    from PIL import Image

    nx, ny = MAP_CELLS
    occ = np.ones((ny, nx), dtype=bool)                       # row 0 at the bottom
    i0, i1 = (int(round((v - MAP_ORIGIN[0]) / RES)) for v in ROOM[:2])
    j0, j1 = (int(round((v - MAP_ORIGIN[1]) / RES)) for v in ROOM[2:])
    occ[j0:j1, i0:i1] = False
    Image.fromarray(np.where(occ[::-1], 0, 255).astype(np.uint8)).save(os.path.join(folder, "room.png"))
    path = os.path.join(folder, "room.yaml")
    with open(path, "w") as f:
        f.write(f"image: room.png\nresolution: {RES}\norigin: [{MAP_ORIGIN[0]}, {MAP_ORIGIN[1]}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return path


def cast(o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance along unit rays (o, d: (N, 3)) to the first surface of the room: the ground z = 0
    and the four inner wall faces up to WALL_H; inf where a ray leaves over the walls. Also
    returns whether that surface is the ground."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(d[:, 2] < -1e-12, -o[:, 2] / d[:, 2], np.inf)
        t_wall = np.full(len(o), np.inf)
        for axis, val in ((0, ROOM[0]), (0, ROOM[1]), (1, ROOM[2]), (1, ROOM[3])):
            tw = (val - o[:, axis]) / d[:, axis]
            tw = np.where(np.isfinite(tw) & (tw > 0.0), tw, np.inf)
            z = o[:, 2] + np.where(np.isfinite(tw), tw, 0.0) * d[:, 2]
            t_wall = np.minimum(t_wall, np.where((z >= 0.0) & (z <= WALL_H), tw, np.inf))
    floor = t_floor < t_wall
    return np.where(floor, t_floor, t_wall), floor


def quat_matrix(q) -> np.ndarray:
    """Rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def stats(err: np.ndarray) -> dict:
    a = np.abs(err[np.isfinite(err)])
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "max_abs_m": float(a.max()), "p99_abs_m": float(np.percentile(a, 99)),
            "mean_m": float(np.mean(err[np.isfinite(err)])), "median_abs_m": float(np.median(a))}


# ============================================================================================== geometry
def stage_geometry() -> None:
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.vehicles import UNICORN_5 as car

    pitch = car.LIVOX_PITCH_DEG if args.mid360_pitch_deg is None else float(args.mid360_pitch_deg)
    if args.mid360_pitch_deg is not None:
        # RacingSim builds the Mid-360 with UNICORN_5.make_mid360; give it the test mount pitch.
        make = car.make_mid360
        car.make_mid360 = lambda *a, **k: make(*a, **{**k, "pitch_deg": pitch})
    tf = car.static_transforms(livox_pitch_deg=pitch)
    t_laser, R_laser = np.array(tf["laser"][0]), quat_matrix(tf["laser"][1])
    t_livox, R_livox = np.array(tf["livox_frame"][0]), quat_matrix(tf["livox_frame"][1])
    # The scan plane tilt is not in the transforms (as on the real car): the rays get it from the mount.
    tilt = tuple(float(v) for v in args.scan_tilt_deg.split(","))
    R_tilt = quat_matrix(car._quat_pitch_roll(*tilt)) if tilt != (0.0, 0.0) else np.eye(3)
    ros_off = np.array(car.ROS_BASE_IN_USD_BASE)
    for x, y, yaw in POSES:                                    # whole body inside the room, 0.2 m margin
        c, s = math.cos(yaw), math.sin(yaw)
        for fx in (-0.08, 0.44):
            for fy in (-0.15, 0.15):
                px, py = x + c * fx - s * fy, y + s * fx + c * fy
                assert ROOM[0] + 0.2 < px < ROOM[1] - 0.2 and ROOM[2] + 0.2 < py < ROOM[3] - 0.2, (x, y, yaw)

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg

    folder = tempfile.mkdtemp(prefix="room_map_")
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml=write_room_map(folder), wall_height=WALL_H, num_envs=len(POSES),
                                    sensors=("scan", "mid360"), dynamics=args.dynamics, scan_noise_std=0.0, seed=0,
                                    scan_tilt_deg=tilt, lidar_ground=args.lidar_ground), sim)
        sim.reset()
        rs.start()
        rs.reset(torch.tensor(POSES, dtype=torch.float32, device=rs.device))
        amin, ainc, nbeam = rs.scan_geometry()
        bearing = amin + ainc * np.arange(nbeam)
        beam_dir = np.stack([np.cos(bearing), np.sin(bearing), np.zeros(nbeam)], axis=-1)    # laser frame
        from isaaclab.utils.math import quat_apply_inverse

        def grab(x):
            t = x.torch if hasattr(x, "torch") else x
            return np.array(t.cpu().numpy(), dtype=np.float64, copy=True)

        # The Mid-360 ray directions in livox_frame: the ray caster's own (stored in the body frame,
        # mount rotation applied; undone here with the transform's rotation), and the scan pattern.
        sensor = rs.scene["mid360"]
        ray_dirs = (R_livox.T @ grab(sensor.ray_directions)[0].T).T
        _, pattern_dirs = sensor.cfg.pattern_cfg.func(sensor.cfg.pattern_cfg, rs.device)
        pattern_dirs = pattern_dirs.cpu().numpy().astype(np.float64)
        pattern_vs_rays_deg = np.degrees(np.arccos(np.clip(np.sum(ray_dirs * pattern_dirs, axis=-1)
                                                           / np.linalg.norm(ray_dirs, axis=-1), -1.0, 1.0)))

        checks = []
        dump: dict = {}
        steps_done = 0
        for t_check in (args.settle, args.settle + 0.25):
            while steps_done * rs.dt < t_check - 1e-9:
                rs.set_command(0.0, 0.0)
                rs.step()
                steps_done += 1
            pos_u, quat_u = grab(rs.robot.data.root_link_pos_w), grab(rs.robot.data.root_link_quat_w)
            scan_new = grab(rs.scan())
            scan_hits = grab(rs.scene["scan"].data.ray_hits_w)
            rs.cfg.scan_from_laser = False                     # the computation before 2026-11-15
            scan_old = grab(rs.scan())
            rs.cfg.scan_from_laser = True
            md = rs.scene["mid360"].data
            hits_w, mpos_w, mquat_w = grab(md.ray_hits_w), grab(md.pos_w), grab(md.quat_w)
            cars = []
            acc: dict = {}

            def add(key, v):
                acc.setdefault(key, []).append(np.asarray(v, dtype=np.float64))

            for e in range(rs.num_envs):
                R_b = quat_matrix(quat_u[e])
                p_b = pos_u[e] + R_b @ ros_off                  # ROS base frame origin in the world
                # 2D lidar: range along each beam from the laser of the transforms (scan plane tilted by the mount)
                o = p_b + R_b @ t_laser
                d = (R_b @ R_laser @ R_tilt @ beam_dir.T).T
                t_exp, floor2d = cast(np.repeat(o[None], nbeam, 0), d)
                both = np.isfinite(t_exp) & np.isfinite(scan_new[e])
                add("scan_new", np.where(both, scan_new[e] - t_exp, np.nan))
                add("scan_old", np.where(both, scan_old[e] - t_exp, np.nan))
                # floor beams, wall beams (hit at least 5 cm above the floor) and the foot of the walls apart
                z_exp2d = o[2] + np.where(np.isfinite(t_exp), t_exp, 0.0) * d[:, 2]
                s_floor = both & floor2d
                s_wall = both & ~floor2d & (z_exp2d >= 0.05)
                s_foot = both & ~floor2d & (z_exp2d < 0.05)
                add("scan_floor", (scan_new[e] - t_exp)[s_floor])
                add("scan_wall", (scan_new[e] - t_exp)[s_wall])
                add("scan_foot", (scan_new[e] - t_exp)[s_foot])
                add("scan_floor_z", scan_hits[e][s_floor, 2])
                add("scan_floor_elev_deg", np.degrees(np.arcsin(np.clip(d[s_floor, 2], -1.0, 1.0))))
                add("scan_lost", [int((np.isfinite(t_exp) & ~np.isfinite(scan_new[e])).sum())])
                # Mid-360: the points as RacingSim.points() returns them (livox_frame) ...
                p_l = rs.points(e).astype(np.float64)
                keep = rs._last_point_mask.cpu().numpy()
                h = hits_w[e][keep]
                r_l = np.linalg.norm(p_l, axis=-1)
                u_l = p_l / r_l[:, None]
                o_m = p_b + R_b @ t_livox
                d_m = (R_b @ R_livox @ u_l.T).T
                tm, floor = cast(np.repeat(o_m[None], len(p_l), 0), d_m)
                world = o_m + (R_b @ R_livox @ p_l.T).T         # through the published transforms
                rd = ray_dirs[keep] / np.linalg.norm(ray_dirs[keep], axis=-1, keepdims=True)
                dir_new = np.degrees(np.arccos(np.clip(np.sum(u_l * rd, axis=-1), -1.0, 1.0)))
                # ... and as computed before 2026-11-15: chassis origin and orientation
                rel = torch.as_tensor(h - mpos_w[e], dtype=torch.float32)
                q = torch.as_tensor(mquat_w[e], dtype=torch.float32).expand(len(rel), 4)
                p_old = quat_apply_inverse(q, rel).numpy().astype(np.float64)
                r_old = np.linalg.norm(p_old, axis=-1)
                u_old = p_old / r_old[:, None]
                d_old = (R_b @ R_livox @ u_old.T).T
                tmo, floor_old = cast(np.repeat(o_m[None], len(p_old), 0), d_old)
                world_old = o_m + (R_b @ R_livox @ p_old.T).T
                dir_old = np.degrees(np.arccos(np.clip(np.sum(u_old * rd, axis=-1), -1.0, 1.0)))
                # Wall returns at least 5 cm above the floor, floor returns, and the foot of the walls (where a
                # floor hit that is a little off can come before the wall) are reported apart.
                wall = np.isfinite(tm) & ~floor & (o_m[2] + np.where(np.isfinite(tm), tm, 0.0) * d_m[:, 2] >= 0.05)
                wall_old = np.isfinite(tmo) & ~floor_old & (o_m[2] + np.where(np.isfinite(tmo), tmo, 0.0) * d_old[:, 2] >= 0.05)
                low = np.isfinite(tm) & ~wall
                m_floor = np.isfinite(tm) & floor
                m_foot = low & ~floor
                add("mid_wall_new", (r_l - tm)[wall])
                add("mid_floor_new", (r_l - tm)[m_floor])
                add("mid_foot_new", (r_l - tm)[m_foot])
                add("mid_floor_elev_deg", np.degrees(np.arcsin(np.clip(d_m[m_floor, 2], -1.0, 1.0))))
                add("mid_wall_old", (r_old - tmo)[wall_old])
                add("mid_tf_new", np.linalg.norm(world - h, axis=-1))
                add("mid_tf_old", np.linalg.norm(world_old - h, axis=-1))
                add("mid_dir_new_deg", dir_new)
                add("mid_dir_old_deg", dir_old)
                # the scene: wall hits on the wall planes, floor hits on z = 0
                add("hit_off_wall_m", np.min(np.abs(np.stack([h[:, 0] - ROOM[0], h[:, 0] - ROOM[1], h[:, 1] - ROOM[2],
                                                              h[:, 1] - ROOM[3]], axis=-1)), axis=-1)[wall])
                add("hit_floor_z_m", h[floor, 2])
                if args.save_npz:
                    # every ray of both sensors with its expected surface, to compare runs ray by ray
                    d_all = (R_b @ R_livox @ (ray_dirs / np.linalg.norm(ray_dirs, axis=-1, keepdims=True)).T).T
                    t_all, floor_all = cast(np.repeat(o_m[None], len(d_all), 0), d_all)
                    for key, val in (("points_livox", p_l), ("hits_w", h), ("expected_range", tm), ("floor", floor),
                                     ("livox_origin_w", o_m), ("keep", keep), ("dir_err_deg", dir_new),
                                     ("pose_usd", np.concatenate([pos_u[e], quat_u[e]])),
                                     ("mid_hits_all", hits_w[e]), ("mid_origin", o_m), ("mid_expected_all", t_all),
                                     ("mid_floor_all", floor_all),
                                     ("mid_expected_z_all", o_m[2] + np.where(np.isfinite(t_all), t_all, 0.0) * d_all[:, 2]),
                                     ("scan_hits_all", scan_hits[e]), ("scan_origin", o), ("scan_expected_all", t_exp),
                                     ("scan_floor_all", floor2d), ("scan_expected_z_all", z_exp2d), ("scan", scan_new[e])):
                        dump[f"t{len(checks)}_car{e}_{key}"] = val
                k0 = int(np.argmin(np.abs(bearing)))
                rear = np.abs(np.abs(bearing) - math.radians(135.0)) < 1e-6
                cars.append({
                    "pose_requested": list(POSES[e]),
                    "laser_origin_w": o.round(5).tolist(), "livox_origin_w": o_m.round(5).tolist(),
                    "body_roll_pitch_deg": [round(math.degrees(math.atan2(R_b[2, 1], R_b[2, 2])), 4),
                                            round(math.degrees(-math.asin(R_b[2, 0])), 4)],
                    "beam_0deg": {"expected": float(t_exp[k0]), "new": float(scan_new[e][k0]), "old": float(scan_old[e][k0])},
                    "beams_pm135deg": {"expected": t_exp[rear].round(5).tolist(), "new": scan_new[e][rear].round(5).tolist(),
                                       "old": scan_old[e][rear].round(5).tolist()},
                    "scan_new": stats(acc["scan_new"][-1]), "scan_old": stats(acc["scan_old"][-1]),
                    "scan_floor_beams": int(s_floor.sum()), "scan_wall_foot_beams": int(s_foot.sum()),
                    "mid360_points": int(len(p_l)), "mid360_wall_points": int(wall.sum()),
                    "mid360_floor_points": int(m_floor.sum()), "mid360_wall_foot_points": int(m_foot.sum()),
                    # a return the cast here says misses: only acceptable at the top edge of a wall
                    "mid360_points_without_expected_hit": int((~np.isfinite(tm) & (np.abs(h[:, 2] - WALL_H) > 0.01)).sum()),
                    "mid360_points_at_wall_top_edge": int((~np.isfinite(tm) & (np.abs(h[:, 2] - WALL_H) <= 0.01)).sum()),
                    "mid360_wall_new": stats(acc["mid_wall_new"][-1]), "mid360_wall_old": stats(acc["mid_wall_old"][-1]),
                })
            cat = {k: np.concatenate(v) for k, v in acc.items()}
            scan_new_all, scan_old_all = np.stack(acc["scan_new"]), np.stack(acc["scan_old"])
            sector = {}
            for name, lo, hi in (("front_|b|<5", 0, 5), ("side_85-95", 85, 95), ("rear_125-135", 125, 135.01)):
                m = (np.abs(np.degrees(bearing)) >= lo) & (np.abs(np.degrees(bearing)) < hi)
                sector[name] = {"new": stats(scan_new_all[:, m].ravel()), "old": stats(scan_old_all[:, m].ravel())}
            def zstats(z: np.ndarray) -> dict:
                return {"n": int(z.size), "min": float(z.min()), "p50": float(np.median(z)), "p99": float(np.percentile(z, 99)),
                        "max": float(z.max())} if z.size else {"n": 0}

            def elev(x: np.ndarray) -> list:
                return [float(x.min()), float(x.max())] if x.size else []

            summary = {
                "t_s": round(steps_done * rs.dt, 4),
                "scan_range_error_new": stats(cat["scan_new"]), "scan_range_error_old_scan_from_body": stats(cat["scan_old"]),
                "scan_by_bearing": sector,
                "mid360_wall_range_error_new": stats(cat["mid_wall_new"]),
                "mid360_wall_range_error_old": stats(cat["mid_wall_old"]),
                "mid360_point_vs_ray_caster_hit_through_tf_new": stats(cat["mid_tf_new"]),
                "mid360_point_vs_ray_caster_hit_through_tf_old": stats(cat["mid_tf_old"]),
                "mid360_direction_vs_ray_caster_rays_deg_new": {"max": float(cat["mid_dir_new_deg"].max()),
                                                                "p99": float(np.percentile(cat["mid_dir_new_deg"], 99))},
                "mid360_direction_vs_ray_caster_rays_deg_old": {"max": float(cat["mid_dir_old_deg"].max()),
                                                                "median": float(np.median(cat["mid_dir_old_deg"]))},
                "mid360_ray_caster_rays_vs_regenerated_pattern_deg_max": float(pattern_vs_rays_deg.max()),
                "mid360_wall_hits_off_wall_planes_m": stats(cat["hit_off_wall_m"]),
                "floor": {
                    "lidar_ground": args.lidar_ground,
                    "note": "range - geometry and hit height of the returns whose first surface is the floor z = 0, and of "
                            "the wall foot (wall hit < 5 cm above the floor). lidar_ground=plane: the ray casters see Isaac "
                            "Lab's 2e6 m two-triangle plane (isaaclab/utils/mesh.py _create_plane_trimesh) merged with the "
                            "ground asset's 100 m quad, intersected in float32; tiles: 10 m tiles over the map + margin",
                    "mid360_floor_range_error": stats(cat["mid_floor_new"]),
                    "mid360_floor_hit_height_m": zstats(cat["hit_floor_z_m"]),
                    "mid360_floor_elevation_deg": elev(cat["mid_floor_elev_deg"]),
                    "mid360_wall_foot_range_error": stats(cat["mid_foot_new"]),
                    "scan_floor_range_error": stats(cat["scan_floor"]),
                    "scan_floor_hit_height_m": zstats(cat["scan_floor_z"]),
                    "scan_floor_elevation_deg": elev(cat["scan_floor_elev_deg"]),
                    "scan_wall_range_error": stats(cat["scan_wall"]),
                    "scan_wall_foot_range_error": stats(cat["scan_foot"]),
                    "scan_beams_without_return_but_expected": int(cat["scan_lost"].sum()),
                },
                "cars": cars,
            }
            g = summary["floor"]
            ok = (summary["scan_range_error_new"]["max_abs_m"] < args.tol
                  and summary["mid360_wall_range_error_new"]["max_abs_m"] < args.tol
                  and summary["mid360_point_vs_ray_caster_hit_through_tf_new"]["max_abs_m"] < args.tol
                  and all(c["mid360_points_without_expected_hit"] == 0 for c in cars)
                  and all(g[k].get("max_abs_m", 0.0) < args.tol
                          for k in ("mid360_floor_range_error", "mid360_wall_foot_range_error", "scan_floor_range_error"))
                  and g["scan_beams_without_return_but_expected"] == 0)
            summary["pass"] = bool(ok)
            checks.append(summary)
            print(f"[geometry] t={summary['t_s']}s pass={ok} | 2D new max {summary['scan_range_error_new']['max_abs_m']:.2e} m, "
                  f"old (from body) front {sector['front_|b|<5']['old']['mean_m']:+.4f} rear {sector['rear_125-135']['old']['mean_m']:+.4f} m "
                  f"| beam 0 of car 0: expected {cars[0]['beam_0deg']['expected']:.4f} new {cars[0]['beam_0deg']['new']:.4f} "
                  f"old {cars[0]['beam_0deg']['old']:.4f} | Mid-360 walls new max {summary['mid360_wall_range_error_new']['max_abs_m']:.2e} m "
                  f"(n {summary['mid360_wall_range_error_new']['n']}), dir vs rays max {summary['mid360_direction_vs_ray_caster_rays_deg_new']['max']:.1e} deg, "
                  f"old max {summary['mid360_wall_range_error_old']['max_abs_m']:.3f} m, old dir median "
                  f"{summary['mid360_direction_vs_ray_caster_rays_deg_old']['median']:.2f} deg | via tf new max "
                  f"{summary['mid360_point_vs_ray_caster_hit_through_tf_new']['max_abs_m']:.1e} old "
                  f"{summary['mid360_point_vs_ray_caster_hit_through_tf_old']['max_abs_m']:.3f} m", flush=True)
            mf, sf = g["mid360_floor_range_error"], g["scan_floor_range_error"]
            print(f"[geometry] t={summary['t_s']}s floor ({args.lidar_ground}): Mid-360 {mf['n']} points, range err max |"
                  f"{mf.get('max_abs_m', float('nan')):.2e}| m (mean {mf.get('mean_m', float('nan')):+.2e}), hit z "
                  f"[{g['mid360_floor_hit_height_m'].get('min', float('nan')):+.1e}, {g['mid360_floor_hit_height_m'].get('max', float('nan')):+.1e}] m, "
                  f"wall foot max |{g['mid360_wall_foot_range_error'].get('max_abs_m', float('nan')):.2e}| m | 2D {sf['n']} beams, range err "
                  f"max |{sf.get('max_abs_m', float('nan')):.2e}| m (mean {sf.get('mean_m', float('nan')):+.2e}), hit z "
                  f"[{g['scan_floor_hit_height_m'].get('min', float('nan')):+.1e}, {g['scan_floor_hit_height_m'].get('max', float('nan')):+.1e}] m, "
                  f"walls max |{g['scan_wall_range_error'].get('max_abs_m', float('nan')):.2e}| m", flush=True)
        out = {
            "stage": "geometry", "dynamics": args.dynamics, "device": args.device, "tolerance_m": args.tol,
            "lidar_ground": args.lidar_ground, "lidar_ground_extent_m": rs.lidar_ground_extent, "scan_tilt_deg": list(tilt),
            "mid360_pitch_deg": pitch, "room_inner_faces_m": list(ROOM), "wall_height_m": WALL_H, "map_resolution_m": RES,
            "static_transforms": {k: [list(v[0]), list(v[1])] for k, v in tf.items() if k in ("laser", "livox_frame")},
            "scan_config": rs.scan_config(), "checks": checks, "pass": all(c["pass"] for c in checks),
        }
        if args.out:
            with open(args.out, "w") as f:
                json.dump(out, f, indent=1)
        if args.save_npz:
            np.savez_compressed(args.save_npz, **dump)
        shutil.rmtree(folder, ignore_errors=True)            # the generated room map
        sys.stdout.flush()
        os._exit(0)


# ============================================================================================== digest
def stage_digest() -> None:
    """compare_scan_real.py --stage digest with scan_from_laser=False (the old default lidar)."""
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg

    with open(os.path.join(os.path.dirname(os.path.abspath(args.map)), "global_waypoints.json")) as f:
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
        rs = RacingSim(RacingSimCfg(map_yaml=args.map, sensors=("scan",), scan_noise_std=args.scan_noise, seed=0,
                                    scan_from_laser=False, lidar_ground=args.lidar_ground), sim)
        sim.reset()
        rs.start()
        old, new = [], []
        for p in poses:
            rs.reset(p)
            for _ in range(20):                                # 0.1 s, as compare_scan_real.py
                rs.step()
            old.append(rs.scan()[0].cpu().numpy().astype(np.float32))
            if args.scan_noise == 0.0:                         # a second draw would change the noise sequence
                rs.cfg.scan_from_laser = True
                new.append(rs.scan()[0].cpu().numpy().astype(np.float32))
                rs.cfg.scan_from_laser = False
        old = np.stack(old)
        out = {"stage": "digest", "map": os.path.abspath(args.map), "scan_noise_std": args.scan_noise, "device": args.device,
               "poses": poses, "scan_from_laser": False, "lidar_ground": args.lidar_ground,
               "sha256_scans_scan_from_body": _sha(old), "scan_shape": list(old.shape)}
        if new:
            new = np.stack(new)
            amin, ainc, nbeam = rs.scan_geometry()
            deg = np.degrees(amin + ainc * np.arange(nbeam))
            diff = old - new
            out["sha256_scans_default_from_laser"] = _sha(new)
            out["old_minus_new_median_m"] = {
                name: float(np.nanmedian(np.where(np.isfinite(diff[:, m]), diff[:, m], np.nan)))
                for name, m in (("front_|b|<5", np.abs(deg) < 5), ("side_85-95", (np.abs(deg) >= 85) & (np.abs(deg) < 95)),
                                ("rear_125-135", np.abs(deg) >= 125))
            }
        print("[digest] " + json.dumps({k: v for k, v in out.items() if k != "poses"}), flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(out, f, indent=1)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    {"geometry": stage_geometry, "digest": stage_digest}[args.stage]()
    os._exit(0)
