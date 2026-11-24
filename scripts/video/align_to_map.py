"""Align a COLMAP model (arbitrary scale and frame) to the hall map: similarity transform into the floor frame F.

    rsim/bin/python scripts/video/align_to_map.py --model <colmap>/undist/sparse_txt --out <dir> \
        [--target pcd|mesh] [--dense <colmap>/undist/fused.ply] [--cam-height car=0.25]

Target (both in F, the floor frame of scene_spec: floor z = 0, GLIM yaw):
- ``pcd`` (default): the GLIM lidar map ``kd_1111_v1.pcd`` moved with ``T_floor_from_map``, 5 cm voxels.
- ``mesh``: points sampled on the hall mesh triangles (``hall_v1_<variant>_raycast.npz``), 1 per 4 cm^2.

Steps (no image features are used for the alignment; works on the point cloud alone):
1. Up direction: mean camera up vector (-y of the OpenCV cameras; a loop of a level-held phone averages out the
   pitch). Floor: the largest RANSAC plane whose normal is within 25 deg of that up and that has the cameras
   above it. Rotate the floor normal to +z and shift the floor to z = 0.
2. Coarse scale, yaw, x, y: top-view images (10 cm cells) of points on vertical surfaces (normal |n_z| < 0.35) of
   source and target; search scale (log grid; around ``--cam-height`` priors if given, else 0.25-1.1x the
   extent ratio) x yaw (3 deg, 20 cm cells) with FFT cross-correlation for x, y; then refine (0.5 deg, 10 cm).
3. Scaled ICP, point-to-plane (7 DoF: scale, rotation, translation; Gauss-Newton with Huber weights) with
   shrinking correspondence distance 1.0 -> 0.06 m.
``--init <alignment.json>`` skips steps 1-2 and refines from an earlier result (used to go from the pcd
alignment to the mesh: the bake needs the photos consistent with the mesh it paints, see docs/video_pipeline.md).
Output ``<out>/alignment.json`` (s, R, t, T_F_from_colmap, stats per stage, cloud-to-target distances),
``<out>/cameras_F.json`` (per registered image: undistorted image path, K, size, T_F_cam with the OpenCV
camera), ``<out>/cloud_F.npz`` (aligned source cloud, subsampled, for figures).
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

PCD = os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd")
SPEC = s2r_paths.results("2026-11-23-scene", "scene_spec.json")
MESH = s2r_paths.results("2026-11-23-hall-v1", "usd", "hall_v1_flat_raycast.npz")


def load_target(kind, pcd, spec, mesh, voxel):
    if kind == "pcd":
        T = np.array(json.load(open(spec))["frames"]["T_floor_from_map"])
        pc = o3d.io.read_point_cloud(pcd)
        pc.transform(T)
        pc = pc.voxel_down_sample(voxel)
    else:
        m = np.load(mesh)
        V, F = m["vertices"], m["triangles"]
        tri = V[F]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = int(area.sum() / 0.0004)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(F), n, p=area / area.sum())
        a, b = rng.random(n), rng.random(n)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        P = tri[idx, 0] + a[:, None] * (tri[idx, 1] - tri[idx, 0]) + b[:, None] * (tri[idx, 2] - tri[idx, 0])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    return np.asarray(pc.points), np.asarray(pc.normals)


def normals_knn(P, k=16):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(k))
    return np.asarray(pc.normals)


def find_floor(P, C, up, thr):
    """Largest plane with normal near ``up`` and the cameras above it. Returns (n, d) with n.x + d = 0, n up."""
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    rest = pc
    best = None
    for _ in range(8):
        if len(rest.points) < 100:
            break
        (a, b, c, d), inl = rest.segment_plane(thr, 3, 2000)
        n = np.array([a, b, c])
        nn = np.linalg.norm(n)
        n, d = n / nn, d / nn
        side = C @ n + d
        if np.median(side) < 0:
            n, d, side = -n, -d, -side
        ok = (n @ up > math.cos(math.radians(25))) and (side > 0).mean() > 0.9
        if ok and (best is None or len(inl) > best[2]):
            best = (n, d, len(inl))
        rest = rest.select_by_index(inl, invert=True)
    if best is None:
        raise SystemExit("no floor plane found")
    return best[0], best[1], best[2]


def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = a @ b
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def raster(xy, origin, cell, shape):
    ij = np.floor((xy - origin) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
    img = np.zeros(shape)
    np.add.at(img, (ij[ok, 0], ij[ok, 1]), 1.0)
    return img


def blur(img, s=1.0):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, s)


def topview_search(src_xy, tgt_xy, scales, yaws, cell=0.1):
    """Max over (scale, yaw, shift) of the cross-correlation of occupancy images. src_xy in levelled source units."""
    lo = tgt_xy.min(0) - 2.0
    shape_t = tuple((np.ceil((tgt_xy.max(0) + 2.0 - lo) / cell)).astype(int))
    T = np.minimum(raster(tgt_xy, lo, cell, shape_t), 3.0)
    T = blur(T, 1.0)
    T = (T - T.mean()) / (T.std() + 1e-12)
    S0 = 2 * max(shape_t)
    shape = (int(2 ** math.ceil(math.log2(S0))),) * 2
    FT = np.fft.rfft2(T, shape)
    c0 = src_xy.mean(0)
    best = (-np.inf, None)
    results = []
    for s in scales:
        q = (src_xy - c0) * s
        for yaw in yaws:
            cs, sn = math.cos(yaw), math.sin(yaw)
            r = q @ np.array([[cs, sn], [-sn, cs]])
            o = r.min(0) - 1.0
            shp = tuple(np.ceil((r.max(0) + 1.0 - o) / cell).astype(int))
            if shp[0] >= shape[0] // 2 or shp[1] >= shape[1] // 2:
                continue
            Sm = np.minimum(raster(r, o, cell, shp), 3.0)
            Sm = blur(Sm, 1.0)
            nrm = np.sqrt((Sm ** 2).sum()) + 1e-12
            FS = np.fft.rfft2(Sm, shape)
            corr = np.fft.irfft2(FT * np.conj(FS), shape)
            k = np.argmax(corr)
            v = corr.flat[k] / nrm
            i, j = np.unravel_index(k, shape)
            i = i - shape[0] if i > shape[0] // 2 else i
            j = j - shape[1] if j > shape[1] // 2 else j
            # source cell (0, 0) of Sm lands on target cell (i, j): world shift
            shift = lo + np.array([i, j]) * cell - o
            results.append((v, s, yaw))
            if v > best[0]:
                best = (v, (s, yaw, shift, c0))
    return best, results


def sim3_icp(src, tgt, tgt_n, s, R, t, dmax_list, iters=25, huber=None):
    tree = cKDTree(tgt)
    log = []
    for dmax in dmax_list:
        h = huber or dmax / 3
        for _ in range(iters):
            x = s * src @ R.T + t
            d, j = tree.query(x, distance_upper_bound=dmax)
            ok = np.isfinite(d)
            if ok.sum() < 50:
                break
            xo, q, n = x[ok], tgt[j[ok]], tgt_n[j[ok]]
            r = np.einsum("ij,ij->i", n, xo - q)
            w = np.where(np.abs(r) <= h, 1.0, h / np.abs(r))
            J = np.concatenate([np.einsum("ij,ij->i", n, xo)[:, None], np.cross(xo, n), n], 1)
            A = (J * w[:, None]).T @ J
            b = -(J * w[:, None]).T @ r
            dx = np.linalg.solve(A + 1e-9 * np.eye(7), b)
            ds, om, dt = dx[0], dx[1:4], dx[4:7]
            dR = Rotation.from_rotvec(om).as_matrix()
            s = s * (1 + ds)
            R = dR @ R
            t = (1 + ds) * dR @ t + dt
            if abs(ds) < 1e-6 and np.linalg.norm(om) < 1e-6 and np.linalg.norm(dt) < 1e-5:
                break
        x = s * src @ R.T + t
        d, _ = tree.query(x, distance_upper_bound=dmax)
        ok = np.isfinite(d)
        log.append({"dmax": dmax, "inlier_frac": float(ok.mean()), "median_m": float(np.median(d[ok])) if ok.any() else None,
                    "scale": float(s)})
    return s, R, t, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP text model (use the undistorted one for baking)")
    ap.add_argument("--images", default=None, help="image folder of the model (default: <model>/../images)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=["pcd", "mesh"], default="pcd")
    ap.add_argument("--pcd", default=PCD)
    ap.add_argument("--spec", default=SPEC)
    ap.add_argument("--mesh", default=MESH)
    ap.add_argument("--dense", default=None, help="fused.ply of the dense step (else the sparse points)")
    ap.add_argument("--cam-height", nargs="*", default=[], help="video=height_m priors, e.g. car=0.25")
    ap.add_argument("--max-err-px", type=float, default=2.0)
    ap.add_argument("--min-track", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--init", default=None, help="alignment.json to start from (skips floor and top-view search)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rep = {"args": vars(args)}

    cams, ims, (xyz, rgb, err, tl, _) = colmap_io.read_model(args.model)
    names = sorted(ims)
    C = np.array([ims[n]["center"] for n in names])
    Rwc = np.array([ims[n]["T_w_c"][:3, :3] for n in names])
    if args.dense:
        pc = o3d.io.read_point_cloud(args.dense)
        P = np.asarray(pc.points)
        rep["source"] = {"kind": "dense", "n": int(len(P))}
    else:
        keep = (err < args.max_err_px) & (tl >= args.min_track)
        P = xyz[keep]
        rep["source"] = {"kind": "sparse", "n_all": int(len(xyz)), "n": int(len(P))}
    # robust crop (far outliers of SfM)
    med = np.median(P, 0)
    dist = np.linalg.norm(P - med, axis=1)
    P = P[dist < 4 * np.percentile(dist, 90)]

    rng = np.random.default_rng(0)
    dmax_list = [1.0, 0.5, 0.25, 0.12, 0.06]
    if args.init:                     # start from an earlier alignment (e.g. to the pcd), skip steps 1-2
        M = np.array(json.load(open(args.init))["result"]["T_F_from_colmap"])
        s = float(np.cbrt(np.linalg.det(M[:3, :3])))
        R, t = M[:3, :3] / s, M[:3, 3]
        tgt, tgt_n = load_target(args.target, args.pcd, args.spec, args.mesh, args.voxel)
        rep["init"] = args.init
        dmax_list = [0.25, 0.12, 0.06]
    else:
        # 1. up and floor
        up = -np.mean(Rwc[:, :, 1], 0)
        up /= np.linalg.norm(up)
        ext = np.percentile(P, 98, 0) - np.percentile(P, 2, 0)
        thr = 0.003 * np.linalg.norm(ext)
        n, d, ninl = find_floor(P, C, up, thr)
        R0 = rot_a_to_b(n, np.array([0, 0, 1.0]))
        t0v = np.array([0, 0, d])          # after rotation, floor at z = -d -> shift +d
        lev = lambda X: X @ R0.T + t0v  # noqa: E731
        PL, CL = lev(P), lev(C)
        rep["floor"] = {"normal_colmap": n.tolist(), "angle_to_camera_up_deg": math.degrees(math.acos(min(1, n @ up))),
                        "inliers": int(ninl), "ransac_thr": thr}

        # 2. coarse top-view search
        tgt, tgt_n = load_target(args.target, args.pcd, args.spec, args.mesh, args.voxel)
        tv = np.abs(tgt_n[:, 2]) < 0.35
        tgt_xy = tgt[tv & (tgt[:, 2] > 0.1), :2]
        sn = normals_knn(PL)
        sv = (np.abs(sn[:, 2]) < 0.35) & (PL[:, 2] > 0)
        src_xy = PL[sv, :2]
        heights = {}
        for h in args.cam_height:
            k, v = h.split("=")
            sel = [i for i, nm in enumerate(names) if nm.split("/")[0] == k]
            if sel:
                heights[k] = float(v) / np.median(CL[sel, 2])
        t_ext = np.linalg.norm(np.percentile(tgt_xy, 98, 0) - np.percentile(tgt_xy, 2, 0))
        s_ext = np.linalg.norm(np.percentile(src_xy, 98, 0) - np.percentile(src_xy, 2, 0))
        if heights:
            s0 = float(np.median(list(heights.values())))
            scales = s0 * np.exp(np.linspace(math.log(0.8), math.log(1.25), 15))
        else:
            s0 = t_ext / s_ext
            scales = s0 * np.exp(np.linspace(math.log(0.25), math.log(1.1), 30))
        rep["scale_init"] = {"from_cam_height": heights, "extent_ratio": t_ext / s_ext, "s0": s0}
        rng = np.random.default_rng(0)
        if len(src_xy) > 60000:
            src_xy = src_xy[rng.choice(len(src_xy), 60000, replace=False)]
        yaws = np.radians(np.arange(0, 360, 3.0))
        (v1, (s1, y1, _, _)), res1 = topview_search(src_xy, tgt_xy, scales, yaws, cell=0.2)
        step = scales[1] / scales[0] if len(scales) > 1 else 1.05
        scales2 = s1 * np.exp(np.linspace(-1.2 * math.log(step), 1.2 * math.log(step), 9))
        yaws2 = y1 + np.radians(np.arange(-4, 4.01, 0.5))
        (v2, (s2, y2, shift, c0)), _ = topview_search(src_xy, tgt_xy, scales2, yaws2, cell=0.1)
        res1 = np.array(res1)
        # second-best peak with a different yaw (> 20 deg away): ambiguity check
        far = np.abs((res1[:, 2] - y1 + np.pi) % (2 * np.pi) - np.pi) > np.radians(20)
        rep["coarse"] = {"scale": s2, "yaw_deg": math.degrees(y2), "score": v2,
                         "second_peak_ratio": float(res1[far, 0].max() / v1) if far.any() else None,
                         "n_src_vertical": int(sv.sum()), "n_tgt_vertical": int(len(tgt_xy))}
        cs, snn = math.cos(y2), math.sin(y2)
        Rz = np.array([[cs, -snn, 0], [snn, cs, 0], [0, 0, 1.0]])
        # xy: r = R2d (s (p - c0)); target = r + shift ; z: s * z
        R = Rz @ R0
        s = s2
        t2 = np.zeros(3)
        t2[:2] = shift - (Rz[:2, :2] @ (s2 * c0))
        t = s * Rz @ t0v + t2
    # 3. scaled ICP
    src = P if len(P) <= 150000 else P[rng.choice(len(P), 150000, replace=False)]
    s, R, t, icp_log = sim3_icp(src, tgt, tgt_n, s, R, t, dmax_list)
    x = s * P @ R.T + t
    dd, _ = cKDTree(tgt).query(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    rep["icp"] = icp_log
    rep["result"] = {"scale": float(s), "R": R.tolist(), "t": t.tolist(), "T_F_from_colmap": T.tolist(),
                     "rotation_rpy_deg": Rotation.from_matrix(R).as_euler("xyz", degrees=True).tolist(),
                     "cloud_to_target_m": {"median": float(np.median(dd)), "p90": float(np.percentile(dd, 90)),
                                           "within_5cm": float((dd < 0.05).mean()),
                                           "within_10cm": float((dd < 0.10).mean())}}
    # cameras in F
    img_dir = args.images or os.path.join(os.path.dirname(os.path.abspath(args.model)), "images")
    out_c = []
    for nm in names:
        im = ims[nm]
        cam = cams[im["camera_id"]]
        Tw = im["T_w_c"]
        TF = np.eye(4)
        TF[:3, :3] = R @ Tw[:3, :3]
        TF[:3, 3] = s * R @ Tw[:3, 3] + t
        out_c.append({"name": nm, "image": os.path.join(img_dir, nm), "K": colmap_io.K_of(cam).tolist(),
                      "model": cam["model"], "params": cam["params"].tolist(), "width": cam["width"],
                      "height": cam["height"], "T_F_cam": TF.tolist()})
    hz = {}
    for c in out_c:
        hz.setdefault(c["name"].split("/")[0], []).append(c["T_F_cam"][2][3])
    rep["camera_height_m"] = {k: {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)),
                                  "p95": float(np.percentile(v, 95)), "n": len(v)} for k, v in hz.items()}
    json.dump({"frame": "F", "convention": "OpenCV camera, T_F_cam camera -> F", "cameras": out_c},
              open(os.path.join(args.out, "cameras_F.json"), "w"), indent=1)
    sub = rng.choice(len(x), min(len(x), 50000), replace=False)
    np.savez_compressed(os.path.join(args.out, "cloud_F.npz"), xyz=x[sub].astype(np.float32), dist=dd[sub].astype(np.float32))
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(os.path.join(args.out, "alignment.json"), "w"), indent=1)
    r = rep["result"]
    print(f"scale {r['scale']:.4f}, rpy {np.round(r['rotation_rpy_deg'], 2)}, cloud->{args.target} median "
          f"{r['cloud_to_target_m']['median'] * 100:.1f} cm, p90 {r['cloud_to_target_m']['p90'] * 100:.1f} cm, "
          f"<5 cm {r['cloud_to_target_m']['within_5cm']:.2f}; coarse {rep.get('coarse')}; {rep['seconds']:.0f} s")
    print("camera height in F (median m):", {k: round(v["median"], 3) for k, v in rep["camera_height_m"].items()})


if __name__ == "__main__":
    main()
