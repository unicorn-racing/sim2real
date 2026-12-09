"""Room frame of a lidar map: level the floor, turn the walls onto the axes, cut away what is outside -> a cleaned cloud + frame.

    python scripts/room/room_frame.py --pcd <map.pcd> --traj <traj.pcd> --out <dir> [--crop xmin xmax ymin ymax]

1. Floor: RANSAC plane on the lowest 20 % of the points inside --crop, then a robust plane through 0.5 m cell medians of the
   band +-0.06 m around it (each cell counts once). Rotate the floor normal onto +z, floor at z = 0.
2. Yaw: the walls' direction from the 1.9-2.4 m band (walls and tall furniture, few beams): angle histogram of the
   gradients of its 5 cm occupancy image, modulo 90 deg; rotate so the walls run along x and y.
3. Clean: drop floor mirror points (z < -0.08), points above the ceiling + 0.1 m and outside the crop.
Writes <out>/room_frame.json (4x4 map -> room transform, floor plane, yaw, tilt, cell-median floor flatness),
<out>/room_cloud.npz (x, y, z float32 in the room frame), <out>/traj_room.npy, <out>/floor_flatness.png.
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", required=True); ap.add_argument("--traj", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--crop", type=float, nargs=4, default=[-6, 11, -19, 23])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = np.asarray(o3d.io.read_point_cloud(a.pcd).points)
    T = np.asarray(o3d.io.read_point_cloud(a.traj).points)
    x0, x1, y0, y1 = a.crop
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    low = P[P[:, 2] < np.percentile(P[:, 2], 20)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(low))
    pl, _ = pc.segment_plane(0.03, 3, 3000)
    n = np.array(pl[:3]); n = n / np.linalg.norm(n) * np.sign(pl[2]); d = pl[3] / np.linalg.norm(pl[:3]) * np.sign(pl[2])
    h = P @ n + d
    band = P[np.abs(h) < 0.06]
    # cell medians, refit
    cells = np.floor(band[:, :2] / 0.5).astype(np.int64)
    key = cells[:, 0] * 100000 + cells[:, 1]
    order = np.argsort(key); key = key[order]; B = band[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    med = np.array([np.median(B[s:e], 0) for s, e in zip(starts, np.r_[starts[1:], len(B)]) if e - s >= 20])
    A = np.c_[med[:, 0], med[:, 1], np.ones(len(med))]
    for _ in range(3):
        c, *_ = np.linalg.lstsq(A, med[:, 2], rcond=None)
        r = med[:, 2] - A @ c
        keep = np.abs(r) < 3 * np.median(np.abs(r)) + 1e-3
        A, med = A[keep], med[keep]
    c, *_ = np.linalg.lstsq(A, med[:, 2], rcond=None)
    n = np.array([-c[0], -c[1], 1.0]); n /= np.linalg.norm(n)
    # rotation taking n to z
    v = np.cross(n, [0, 0, 1.0]); s = np.linalg.norm(v); cth = n[2]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R1 = np.eye(3) + K + K @ K * ((1 - cth) / s ** 2) if s > 1e-9 else np.eye(3)
    Q = P @ R1.T
    z0 = np.median((med @ R1.T)[:, 2])
    Q[:, 2] -= z0
    resid = (med @ R1.T)[:, 2] - z0
    # yaw from the 1.9-2.4 m band
    W = Q[(Q[:, 2] > 1.9) & (Q[:, 2] < 2.4)]
    g = 0.05
    ij = np.floor((W[:, :2] - W[:, :2].min(0)) / g).astype(int)
    img = np.zeros(ij.max(0) + 1, np.float32); img[ij[:, 0], ij[:, 1]] = 1
    gx, gy = np.gradient(img)
    mag = np.hypot(gx, gy); ang = np.arctan2(gy, gx)[mag > 0] % (np.pi / 2)
    hist, edges = np.histogram(ang, bins=180, range=(0, np.pi / 2), weights=mag[mag > 0])
    k = np.argmax(np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5) / 5, "valid"))
    yaw = 0.5 * (edges[k] + edges[k + 1])
    if yaw > np.pi / 4:
        yaw -= np.pi / 2
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    R2 = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Q = Q @ R2.T
    ceil_z = np.percentile(Q[:, 2], 99.5)
    keep = (Q[:, 2] > -0.08) & (Q[:, 2] < ceil_z + 0.1)
    n_mirror = int((Q[:, 2] <= -0.08).sum())
    Q = Q[keep]
    M = np.eye(4); M[:3, :3] = R2 @ R1; M[:3, 3] = R2 @ np.array([0, 0, -z0])
    Tr = (np.c_[T, np.ones(len(T))] @ M.T)[:, :3]
    np.savez_compressed(os.path.join(a.out, "room_cloud.npz"), xyz=Q.astype(np.float32))
    np.save(os.path.join(a.out, "traj_room.npy"), Tr.astype(np.float32))
    tilt = float(np.degrees(np.arccos(abs(n[2]))))
    info = {"pcd": os.path.basename(a.pcd), "map_to_room": M.round(6).tolist(), "floor_tilt_deg": round(tilt, 3),
            "yaw_deg": round(float(np.degrees(yaw)), 3), "points": int(len(Q)), "mirror_points_removed": n_mirror,
            "ceiling_p995_z": round(float(ceil_z), 3),
            "floor_cells": int(len(resid)), "floor_cell_median_p5_p50_p95_cm": [round(float(v) * 100, 2) for v in np.percentile(resid, [5, 50, 95])],
            "extent": {"x": [round(float(Q[:, 0].min()), 2), round(float(Q[:, 0].max()), 2)],
                       "y": [round(float(Q[:, 1].min()), 2), round(float(Q[:, 1].max()), 2)]}}
    json.dump(info, open(os.path.join(a.out, "room_frame.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mc = med @ R1.T @ R2.T
    fig, ax = plt.subplots(figsize=(7, 10))
    sc = ax.scatter(mc[:, 0], mc[:, 1], c=resid * 100, cmap="RdBu_r", vmin=-3, vmax=3, s=12, marker="s")
    plt.colorbar(sc, label="floor height [cm] (0.5 m cell medians)"); ax.set_aspect("equal"); ax.grid(True)
    ax.plot(Tr[:, 0], Tr[:, 1], "k-", lw=0.6); ax.set_title(f"floor after levelling (tilt {tilt:.2f} deg removed)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "floor_flatness.png"), dpi=90)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
