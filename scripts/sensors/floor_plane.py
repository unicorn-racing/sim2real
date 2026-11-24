#!/usr/bin/env python3
"""Floor plane of the 11-11 GLIM prior map ``kd_1111_v1.pcd`` (plan section 6, step C4).

RANSAC (open3d ``segment_plane``) on the low points, then a least-squares refit on the inliers
(|residual| < ``--refine-tol``), then a flatness check per 1 m tile: the tile floor is the mode of the residual within +-12 cm of
the global plane (the map floor is several cm thick and has a mirror tail below it), and a
trimmed plane around that mode gives the tile offset and tilt.

Output (``--out``): ``floor_plane.json`` with the plane ``n . p + d = 0`` (n unit, pointing up,
map frame) so that the height of a map point above the floor is ``n . p + d``; ``floor_tiles.npz``;
``floor_plane.png``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

PCD = os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd")


def load_pcd(path: str = PCD) -> np.ndarray:
    raw = open(path, "rb").read()
    i = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    hdr = raw[:i].decode()
    assert "FIELDS x y z" in hdr and "TYPE F F F" in hdr, hdr
    return np.frombuffer(raw[i:], dtype="<f4").reshape(-1, 3).astype(np.float64)


def lsq_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    if n[2] < 0:
        n = -n
    return n, -float(n @ c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zmax", type=float, default=0.3, help="candidate points below this map z [m]")
    ap.add_argument("--ransac-tol", type=float, default=0.03)
    ap.add_argument("--refine-tol", type=float, default=0.02)
    ap.add_argument("--tile", type=float, default=1.0)
    ap.add_argument("--band", type=float, default=0.12, help="tile floor search band around the global plane [m]")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import open3d as o3d
    os.makedirs(args.out, exist_ok=True)
    X = load_pcd()
    cand = X[X[:, 2] < args.zmax]
    o3d.utility.random.seed(args.seed)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cand))
    model, inl = pc.segment_plane(distance_threshold=args.ransac_tol, ransac_n=3, num_iterations=20000)
    a, b, c, d0 = model
    n0 = np.array([a, b, c]); s = np.linalg.norm(n0); n0 /= s; d0 /= s
    if n0[2] < 0:
        n0, d0 = -n0, -d0
    # refine: iterate LSQ on points within tol of the current plane (all map points)
    n, d = n0, d0
    for _ in range(5):
        res = X @ n + d
        m = np.abs(res) < args.refine_tol
        n, d = lsq_plane(X[m])
    res = X @ n + d
    inl_m = np.abs(res) < args.refine_tol
    F = X[inl_m]
    tilt = np.degrees(np.arccos(n[2]))
    # tilt direction: the plane rises along -n_xy
    tilt_dir = np.degrees(np.arctan2(-n[1], -n[0]))
    # points below the floor (sanity: should be few; multipath / noise)
    below = int(np.sum(res < -0.05))
    # tiles: local floor = mode of the residual within +-band of the global plane (the map floor is
    # several cm thick and has a mirror tail below), then a trimmed plane around that mode
    T = args.tile
    band = X[np.abs(res) < args.band]
    rb = band @ n + d
    ij = np.floor(band[:, :2] / T).astype(int)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    tiles = []
    edges = np.arange(-args.band, args.band + 1e-9, 0.005)
    ker = np.exp(-0.5 * (np.arange(-6, 7) * 0.005 / 0.01) ** 2)
    for k in range(len(keys)):
        sel = inv == k
        if sel.sum() < 100:
            continue
        h, _ = np.histogram(rb[sel], bins=edges)
        hs = np.convolve(h, ker, mode="same")
        mode = 0.5 * (edges[np.argmax(hs)] + edges[np.argmax(hs) + 1])
        P = band[sel][np.abs(rb[sel] - mode) < args.refine_tol]
        if len(P) < 50:
            continue
        tn, td = lsq_plane(P)
        cxy = (keys[k] + 0.5) * T
        cz = -(td + tn[0] * cxy[0] + tn[1] * cxy[1]) / tn[2]
        off = float(np.array([cxy[0], cxy[1], cz]) @ n + d)
        ang = float(np.degrees(np.arccos(np.clip(abs(tn @ n), -1, 1))))
        rms = float(np.sqrt(np.mean((P @ tn + td) ** 2)))
        q = np.percentile(rb[sel], [16, 50, 84])
        tiles.append((cxy[0], cxy[1], int(sel.sum()), off, ang, rms, mode, q[1], 0.5 * (q[2] - q[0])))
    tiles = np.array(tiles)
    out = {
        "pcd": PCD, "n_points": int(len(X)), "frame": "GLIM map frame (kd_1111_v1)",
        "convention": "height above floor of a map point p = n . p + d (n unit, n_z > 0)",
        "n": n.tolist(), "d": float(d),
        "tilt_from_map_z_deg": float(tilt), "tilt_direction_deg": float(tilt_dir),
        "ransac": {"zmax": args.zmax, "tol": args.ransac_tol, "n_cand": int(len(cand)), "n_inliers": len(inl),
                   "n": n0.tolist(), "d": float(d0), "seed": args.seed},
        "refine_tol": args.refine_tol, "n_inliers": int(inl_m.sum()),
        "inlier_residual_rms_m": float(np.sqrt(np.mean(res[inl_m] ** 2))),
        "inlier_extent_xy": [F[:, 0].min(), F[:, 0].max(), F[:, 1].min(), F[:, 1].max()],
        "n_points_below_floor_5cm": below,
        "tiles": {"size_m": T, "count": int(len(tiles)),
                  "offset_m_p5_p50_p95": np.percentile(tiles[:, 3], [5, 50, 95]).tolist(),
                  "offset_m_abs_max": float(np.abs(tiles[:, 3]).max()),
                  "tilt_vs_global_deg_p50_p95": np.percentile(tiles[:, 4], [50, 95]).tolist(),
                  "rms_in_tile_m_p50": float(np.median(tiles[:, 5])),
                  "band_m": args.band,
                  "floor_halfwidth_16_84_m_p50": float(np.median(tiles[:, 8]))},
        "floor_residual_hist_all_points": {"edges_m": np.arange(-0.3, 0.301, 0.01).tolist(),
                                           "counts": np.histogram(res, bins=np.arange(-0.3, 0.301, 0.01))[0].tolist()},
    }
    with open(os.path.join(args.out, "floor_plane.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "floor_tiles.npz"), tiles=tiles,
                        cols=np.array(["x", "y", "n_band", "offset_m", "tilt_vs_global_deg", "rms_m", "mode_m",
                                       "median_m", "halfwidth_16_84_m"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sc = ax[0].scatter(tiles[:, 0], tiles[:, 1], c=tiles[:, 3] * 100, s=18, marker="s", cmap="coolwarm",
                       vmin=-2, vmax=2)
    plt.colorbar(sc, ax=ax[0], label="tile plane offset from global floor plane [cm]")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("map x [m]"); ax[0].set_ylabel("map y [m]")
    ax[0].set_title(f"floor: tilt {tilt:.2f} deg from map z, rms {out['inlier_residual_rms_m'] * 100:.2f} cm")
    ax[1].hist(res[np.abs(res) < 0.3] * 100, bins=120, color="0.3")
    ax[1].set_xlabel("height above fitted floor [cm] (map points within 30 cm)"); ax[1].set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "floor_plane.png"), dpi=110)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
