"""UNICORN_5 (physx) driving a real 11-11 GT path in a hall USD, chase-camera frames (Isaac Sim 6.2 RTX).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=<worktree> ~/miniforge3/envs/racing-sim/bin/python \
        scripts/scene/drive_hall_demo.py --hall <hall_v1_flat.usda> --variant flat --layout <hall_v1_layout.json> \
        --spec <scene_spec.json> --run slow_normal_1 --t0 20 --seconds 10 --out <frames_dir>

Scene: ``RacingSim`` (``map_yaml=""``, no sensors, ``dynamics="physx"``) + the hall from
:func:`unicorn_sim.worlds.hall.spawn_hall` (the RacingSim ground plane deactivated, the car on the hall's
collision meshes); ``racing_sim.py`` is not changed. Path: the GLIM GT of ``--run`` (MicroStrain IMU position,
``gt`` of the converted npz) from ``--t0`` for ``--seconds`` + 2 s, moved to the floor frame with
``T_floor_from_map`` of scene_spec. The car starts at rest on the path (base frame from the GT pose and the
IMU -> base_link offset) and follows it with pure pursuit (lookahead 0.8 m + 0.3 s * v, speed = the GT speed
at the nearest path point, at most ``--vmax``). A free camera 1.0 m behind and 0.5 m above the car (smoothed heading)
renders ``--fps`` frames per second to ``<out>/frame_XXXX.png``; ``<out>/track.json`` has the car and path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--hall", required=True)
parser.add_argument("--variant", required=True, choices=["flat", "mapped"])
parser.add_argument("--layout", required=True)
parser.add_argument("--spec", required=True)
parser.add_argument("--run", default="slow_normal_1")
parser.add_argument("--t0", type=float, default=20.0, help="seconds after the first GT sample")
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--fps", type=float, default=12.5)
parser.add_argument("--vmax", type=float, default=3.0)
parser.add_argument("--size", type=int, nargs=2, default=[320, 240])
parser.add_argument("--out", required=True)
parser.add_argument("--dt", type=float, default=0.005)
parser.add_argument("--straight", type=float, nargs=4, default=None, metavar=("X", "Y", "YAW", "V"),
                    help="collision check instead of the GT path: drive straight from (X, Y, YAW) of the base frame at V m/s")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg  # noqa: E402
from unicorn_sim.worlds.hall import floor_height_fn, spawn_hall  # noqa: E402

RAW = os.path.expanduser("~/imu_odometry/data/real/1111/raw")
P_BASE_IN_V = np.array([-0.2537, 0.0439])     # base_link in V (x forward), from stream C's IMU chain (estimate)


def gt_path():
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation

    d = np.load(os.path.join(RAW, f"{args.run}.npz"))
    gt, t = d["gt"], d["gt_th"]
    t, iu = np.unique(t, return_index=True)
    gt = gt[iu]
    T = np.array(json.load(open(args.spec))["frames"]["T_floor_from_map"])
    p = gt[:, :3] @ T[:3, :3].T + T[:3, 3]
    R = Rotation.from_matrix(T[:3, :3]) * Rotation.from_quat(gt[:, 3:7]) * Rotation.from_euler("z", math.pi)
    xv = R.apply([1.0, 0.0, 0.0])
    yaw = np.arctan2(xv[:, 1], xv[:, 0])
    tt = t - t[0]
    m = (tt >= args.t0) & (tt <= args.t0 + args.seconds + 2.0)
    sp = CubicSpline(tt[m], p[m, :2], axis=0)
    ts = np.arange(tt[m][0], tt[m][-1], 0.01)
    xy = sp(ts)
    v = np.linalg.norm(sp(ts, 1), axis=1)
    yw = np.interp(ts, tt[m], np.unwrap(yaw[m]))
    return ts, xy, v, yw


def main():
    os.makedirs(args.out, exist_ok=True)
    if args.straight:
        x0, y0, yw0, v0 = args.straight
        ss = np.arange(0.0, 30.0, 0.01)
        path = np.c_[x0 + ss * math.cos(yw0), y0 + ss * math.sin(yw0)] + np.array([math.cos(yw0), math.sin(yw0)]) * 0.25
        vpath = np.full(len(ss), v0)
        yawp = np.full(len(ss), yw0)
        ts = ss
    else:
        ts, path, vpath, yawp = gt_path()
    floor = floor_height_fn(args.layout, args.variant)
    c, s = math.cos(yawp[0]), math.sin(yawp[0])
    bx = path[0, 0] + c * P_BASE_IN_V[0] - s * P_BASE_IN_V[1]
    by = path[0, 1] + s * P_BASE_IN_V[0] + c * P_BASE_IN_V[1]
    if args.straight:
        bx, by = args.straight[0], args.straight[1]
    start = (float(bx), float(by), float(yawp[0]))
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device or "cuda:0", physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=(), dynamics="physx"), sim)
        n_col = spawn_hall(os.path.abspath(args.hall))
        # the car's instanced meshes do not render through the Fabric scene delegate here ("cannot find protoPath"):
        # make them plain prims for this demo (visual only; the physics is the same)
        from pxr import Usd

        stage = sim_utils.get_current_stage()
        n_inst = 0
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot")):
            if p.IsInstanceable():
                p.SetInstanceable(False)
                n_inst += 1
        print(f"[drive] de-instanced {n_inst} car prims", flush=True)
        # The articulation's own meshes are not drawn by the RTX camera in this setup (Isaac Lab 3 / Fabric; seen
        # 2026-11-23: no car in any view, the same USD alone renders fine). For the pictures, a physics-free copy
        # of the car USD is drawn instead and every link of it is put at the pose of the simulated link each frame.
        vis = stage.DefinePrim("/World/CarVis", "Xform")
        vis.GetReferences().AddReference(rs.car.USD_PATH)
        from pxr import UsdGeom, UsdPhysics

        for p in list(Usd.PrimRange(vis)):
            if p.IsInstanceable():
                p.SetInstanceable(False)
        for p in list(Usd.PrimRange(vis)):
            if p.IsA(UsdPhysics.Joint):
                p.SetActive(False)
                continue
            for api in (UsdPhysics.ArticulationRootAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MassAPI):
                if p.HasAPI(api):
                    p.RemoveAPI(api)
            if p.HasAttribute("physics:collisionEnabled"):
                p.GetAttribute("physics:collisionEnabled").Set(False)
        vis_links = {}
        for p in vis.GetChildren():
            if p.IsA(UsdGeom.Xformable):
                vis_links[p.GetName()] = UsdGeom.Xformable(p)
        from isaaclab.sensors import Camera, CameraCfg

        cam = Camera(CameraCfg(prim_path="/World/ChaseCam", update_period=0.0, height=args.size[1], width=args.size[0],
                               data_types=["rgb"],
                               spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955,
                                                                clipping_range=(0.05, 100.0))))
        sim.reset()
        rs.start()
        rs.reset(start)
        # lift the car by the floor height at the start (the as-mapped floor is not at z = 0)
        dz = floor(start[0], start[1])
        if abs(dz) > 1e-4:
            from unicorn_sim.sim.racing_sim import _torch

            pos = _torch(rs.robot.data.root_link_pos_w).clone()
            quat = _torch(rs.robot.data.root_link_quat_w).clone()
            pos[:, 2] += dz
            rs.robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1),
                                                  env_ids=torch.arange(1, device=rs.device))
        print(f"[drive] hall {args.hall} ({args.variant}), {n_col} collision meshes, start {start}, floor dz {dz:.3f}", flush=True)
        from pxr import Gf
        from unicorn_sim.sim.racing_sim import _torch

        print(f"[drive] visual copy links: {sorted(vis_links)}; sim bodies: {list(rs.robot.body_names)}", flush=True)
        L = 0.344
        n_steps = int(round((args.seconds + 0.5) / rs.dt))
        every = max(1, int(round(1.0 / (args.fps * rs.dt))))
        cam_yaw = None
        log = {"path_xy": path[::10].tolist(), "car": [], "frames": [], "variant": args.variant, "run": args.run,
               "t0": args.t0, "start": start, "floor_dz": dz}
        kf = 0
        for k in range(n_steps):
            x, y, yaw = (float(t[0]) for t in rs.pose())
            vx = float(rs.twist()[0][0])
            d = np.hypot(path[:, 0] - x, path[:, 1] - y)
            i = int(np.argmin(d))
            ld = 0.8 + 0.3 * max(vx, 0.0)
            j = i
            acc = 0.0
            while j + 1 < len(path) and acc < ld:
                acc += float(np.hypot(*(path[j + 1] - path[j])))
                j += 1
            dx, dy = path[j, 0] - x, path[j, 1] - y
            alpha = math.atan2(dy, dx) - yaw
            steer = math.atan2(2.0 * L * math.sin(alpha), max(ld, 1e-3))
            v_cmd = min(float(vpath[i]), args.vmax) if k * rs.dt > 0.3 else 0.0
            rs.set_command(v_cmd, steer)
            rs.step(render=False)
            if k * rs.dt >= 0.5 and k % every == 0:
                cam_yaw = yaw if cam_yaw is None else cam_yaw + 0.25 * math.atan2(math.sin(yaw - cam_yaw), math.cos(yaw - cam_yaw))
                ch, sh = math.cos(cam_yaw), math.sin(cam_yaw)
                fz = floor(x, y)
                eye = torch.tensor([[x - 1.0 * ch, y - 1.0 * sh, fz + 0.5]], device=rs.device)
                tgt = torch.tensor([[x + 1.0 * ch, y + 1.0 * sh, fz + 0.12]], device=rs.device)
                cam.set_world_poses_from_view(eye, tgt)
                bp = _torch(rs.robot.data.body_link_pose_w)[0].cpu().numpy().astype(np.float64)
                for bi, bn in enumerate(rs.robot.body_names):
                    xf = vis_links.get(bn)
                    if xf is None:
                        continue
                    qx, qy, qz, qw = bp[bi, 3:7]
                    M = Gf.Matrix4d().SetRotate(Gf.Quatd(float(qw), float(qx), float(qy), float(qz)))
                    M.SetTranslateOnly(Gf.Vec3d(*map(float, bp[bi, :3])))
                    if not xf.GetOrderedXformOps() or xf.GetOrderedXformOps()[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
                        xf.ClearXformOpOrder()
                        xf.AddTransformOp()
                    xf.GetOrderedXformOps()[0].Set(M)
                sim.render()
                cam.update(rs.dt, force_recompute=True)
                img = cam.data.output["rgb"]
                img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img))[0, ..., :3].cpu().numpy()
                from PIL import Image

                Image.fromarray(img.astype(np.uint8)).save(os.path.join(args.out, f"frame_{kf:04d}.png"))
                log["frames"].append({"k": kf, "t": k * rs.dt, "x": x, "y": y, "yaw": yaw, "v": vx, "path_dist": float(d[i])})
                kf += 1
            if k % 200 == 0:
                print(f"[drive] t {k * rs.dt:5.2f} pose ({x:6.2f},{y:6.2f},{yaw:5.2f}) v {vx:4.2f} cmd ({v_cmd:4.2f},{steer:5.2f}) "
                      f"path dist {d[i]:.3f} base_link z above the floor {float(_z(rs)) - floor(x, y):.3f}", flush=True)
            log["car"].append([k * rs.dt, x, y, yaw, vx])
        pd = [f["path_dist"] for f in log["frames"]]
        log["path_dist_median_m"] = float(np.median(pd))
        log["path_dist_max_m"] = float(np.max(pd))
        log["car"] = log["car"][::10]
        json.dump(log, open(os.path.join(args.out, "track.json"), "w"))
        print(f"[drive] {kf} frames, path distance median {np.median(pd):.3f} max {np.max(pd):.3f} m", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _z(rs):
    from unicorn_sim.sim.racing_sim import _torch

    return _torch(rs.robot.data.root_link_pos_w)[0, 2]


if __name__ == "__main__":
    main()
