"""Read COLMAP text models (cameras.txt, images.txt, points3D.txt) with numpy only (no pycolmap).

COLMAP stores world-to-camera poses: x_cam = R(q) x_world + t (OpenCV camera: x right, y down, z forward).
"""

import os

import numpy as np


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        e = line.split()
        cams[int(e[0])] = {"model": e[1], "width": int(e[2]), "height": int(e[3]),
                           "params": np.array([float(x) for x in e[4:]])}
    return cams


def read_images(path, with_points=False):
    """-> {name: {id, camera_id, R (w2c), t, T_w_c (4x4 camera -> world), center, [xys, p3d_ids]}}"""
    ims = {}
    lines = [ln for ln in open(path) if not ln.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if not e:
            continue
        q = np.array([float(x) for x in e[1:5]])
        t = np.array([float(x) for x in e[5:8]])
        R = qvec2rotmat(q)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ t
        rec = {"id": int(e[0]), "camera_id": int(e[8]), "R": R, "t": t, "T_w_c": T, "center": T[:3, 3]}
        if with_points:
            pts = lines[i + 1].split()
            a = np.array([float(x) for x in pts]).reshape(-1, 3) if pts else np.zeros((0, 3))
            rec["xys"], rec["p3d_ids"] = a[:, :2], a[:, 2].astype(np.int64)
        ims[e[9]] = rec
    return ims


def read_points(path):
    """-> xyz (n, 3), rgb (n, 3) uint8, error (n,), track length (n,), ids (n,)"""
    xyz, rgb, err, tl, ids = [], [], [], [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        e = line.split()
        ids.append(int(e[0]))
        xyz.append([float(x) for x in e[1:4]])
        rgb.append([int(x) for x in e[4:7]])
        err.append(float(e[7]))
        tl.append((len(e) - 8) // 2)
    return (np.array(xyz).reshape(-1, 3), np.array(rgb, np.uint8).reshape(-1, 3), np.array(err), np.array(tl),
            np.array(ids))


def read_model(d, with_points=False):
    return (read_cameras(os.path.join(d, "cameras.txt")), read_images(os.path.join(d, "images.txt"), with_points),
            read_points(os.path.join(d, "points3D.txt")))


def K_of(cam):
    """Pinhole K (distortion ignored) from a COLMAP camera."""
    m, p = cam["model"], cam["params"]
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        f, cx, cy = p[:3]
        fx = fy = f
    else:
        fx, fy, cx, cy = p[:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
