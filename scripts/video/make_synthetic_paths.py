"""Ground-truth camera paths for the synthetic phone video through hall v1 (floor frame F).

Two clips like the user will shoot (plan 7.2): ``car`` at car height (0.25 m) looking ahead with a slow yaw
wobble, and ``stand`` at standing height (1.5 m) looking sideways out of the loop and 15 deg down with a yaw
sweep. Both follow one lap (42 m) of the 11-11 GT path of ``slow_normal_1`` moved to F with T_floor_from_map.
Cameras use the OpenCV convention (x right, y down, z forward); T_F_cam maps camera to F.

    rsim/bin/python scripts/video/make_synthetic_paths.py --out <dir>/gt_paths.json [--frames 200]
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=200, help="frames per clip")
ap.add_argument("--run", default="slow_normal_1")
ap.add_argument("--lap", type=int, nargs=2, default=[50, 300], help="GT sample range of one lap")
ap.add_argument("--spec", default=s2r_paths.results("2026-11-23-scene", "scene_spec.json"))
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--hfov-deg", type=float, default=69.0, help="iPhone main camera ~26 mm equivalent")
args = ap.parse_args()

d = np.load(f"~/imu_odometry/data/real/1111/raw/{args.run}.npz")
gt = d["gt"]
T = np.array(json.load(open(args.spec))["frames"]["T_floor_from_map"])
p = gt[args.lap[0]:args.lap[1] + 1, :3] @ T[:3, :3].T + T[:3, 3]
xy = p[:, :2]
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
L = s[-1]


def resample(n):
    ss = np.linspace(0, L, n, endpoint=False)
    q = np.stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], 1)
    # smooth tangent (central difference over +-0.5 m)
    a = np.stack([np.interp((ss + 0.5) % L, s, xy[:, k]) - np.interp((ss - 0.5) % L, s, xy[:, k]) for k in (0, 1)], 1)
    yaw = np.arctan2(a[:, 1], a[:, 0])
    return ss, q, yaw


def cam_pose(c, yaw, pitch, roll):
    """OpenCV camera at c with heading yaw (rad, from +x), pitch (rad, + = up), roll (rad) -> T_F_cam."""
    fwd = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.cross(fwd, left)
    x, y = -left, -up                              # camera x right, y down
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = cr * x + sr * y, -sr * x + cr * y
    R = np.stack([x, y, fwd], 1)
    Tm = np.eye(4)
    Tm[:3, :3], Tm[:3, 3] = R, c
    return Tm


n = args.frames
ss, q, yaw = resample(n)
ph = 2 * math.pi * ss / L
area = 0.5 * np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])
out_side = -1.0 if area > 0 else 1.0               # CCW loop: outside is to the right
paths = {"car": [], "stand": []}
for k in range(n):
    paths["car"].append(cam_pose(np.r_[q[k], 0.25], yaw[k] + math.radians(20) * math.sin(3 * ph[k]),
                                 math.radians(3.0), 0.0))
    paths["stand"].append(cam_pose(np.r_[q[k], 1.5 + 0.03 * math.sin(12 * ph[k])],
                                   yaw[k] + out_side * math.radians(90) + math.radians(35) * math.sin(2 * ph[k]),
                                   math.radians(-15.0), math.radians(2.0) * math.sin(5 * ph[k])))
f = args.width / 2 / math.tan(math.radians(args.hfov_deg) / 2)
K = [[f, 0, args.width / 2], [0, f, args.height / 2], [0, 0, 1]]
json.dump({"frame": "F (floor frame of scene_spec)", "convention": "OpenCV camera, T_F_cam (camera -> F)",
           "K": K, "width": args.width, "height": args.height, "lap_length_m": L, "run": args.run,
           "lap": args.lap, "paths": {k: [m.tolist() for m in v] for k, v in paths.items()}},
          open(args.out, "w"), indent=1)
print(f"lap {L:.1f} m, {n} frames per clip, f = {f:.1f} px, loop {'CCW' if area > 0 else 'CW'}")
