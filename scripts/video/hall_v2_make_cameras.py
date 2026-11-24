"""Camera poses for render_isaac_cameras.py from look-at views in the hall room frame (hall_v2_views.json).

    python scripts/video/hall_v2_make_cameras.py --views scripts/video/hall_v2_views.json --layout <hall_v2_layout.json> \
        --frames <work>/frames/hall --out <cameras.json> [--orbit 72 --orbit-centre 8 7 1.45]

Writes the cameras_F.json format (OpenCV camera, T_F_cam, K, image = the matched video frame). ``--orbit N`` adds N
views turning on the spot at ``--orbit-centre`` (a, b, z), for the side-by-side GIF.
"""
import argparse
import json
import math
import os

import numpy as np


def look_at(eye, tgt):
    f = np.asarray(tgt, float) - eye
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, f], 1)
    T[:3, 3] = eye
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orbit", type=int, default=0)
    ap.add_argument("--orbit-centre", type=float, nargs=3, default=[8.0, 7.0, 1.45])
    ap.add_argument("--orbit-pitch", type=float, default=12.0)
    a = ap.parse_args()
    V = json.load(open(a.views))
    L = json.load(open(a.layout))
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    F = lambda p: np.r_[p[0] * e1 + p[1] * e2, p[2]]   # noqa: E731
    f, W, H = V["focal_px"], V["width"], V["height"]
    K = [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]
    cams = []
    for v in V["views"]:
        cams.append({"name": f"view_{v['name']}", "frame": v["frame"], "K": K, "width": W, "height": H,
                     "T_F_cam": look_at(F(v["eye"]), F(v["target"])).tolist(),
                     "image": os.path.join(a.frames, f"hall_{v['frame']:06d}.jpg")})
    for k in range(a.orbit):
        ang = 2 * math.pi * k / a.orbit
        c = F(a.orbit_centre)
        d = math.cos(ang) * e1 + math.sin(ang) * e2
        t = c + np.r_[d * 10, 10 * math.tan(math.radians(a.orbit_pitch))]
        cams.append({"name": f"orbit_{k:03d}", "K": K, "width": W, "height": H, "T_F_cam": look_at(c, t).tolist(), "image": None})
    json.dump({"frame": "F", "convention": "OpenCV camera, T_F_cam camera -> F", "cameras": cams}, open(a.out, "w"), indent=1)
    print(len(cams), "cameras")


if __name__ == "__main__":
    main()
