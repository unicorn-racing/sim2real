"""Hall geometry from the GLIM lidar map: pcd -> scene_spec.json (stream B, step B1).

    ~/miniforge3/envs/rsim/bin/python scripts/scene/pcd_to_scene_spec.py \
        --pcd ~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd \
        --out <results>/scene_spec.json [--labels <results>/point_labels.npz]

Pipeline (all CPU, open3d + numpy/scipy):
 1. Floor. RANSAC on the low points, then a robust plane through 0.5 m cell medians of the floor band
    (each cell counts once, so the dense centre does not dominate). The floor frame F is the map frame
    rotated by the smallest rotation that takes the floor normal to +z, shifted so the floor is z = 0.
    The GLIM yaw is kept, so F's xy is the 2D map's xy up to the tilt (< 2.5 cm in this room).
 2. Floor reflections. Points more than --mirror-below under the floor are mirror images of walls and
    tables seen in the glossy floor (they sit under the walls, down to -1.9 m). They are labelled, not fitted.
 3. Planes. Iterative RANSAC on a 2 cm voxel copy of the non-floor points (normals agree within 25 deg),
    each RANSAC plane split into connected pieces on a 10 cm raster in the plane (region growing), each
    piece refitted by weighted least squares (weight 1 below --focus-height, --upper-weight above), kept if
    it has >= --min-plane-pts points and >= 0.15 m^2.
 4. Classes. Vertical / horizontal / slanted by the normal; walls, wall jogs, furniture faces and tops,
    ceiling planes, door candidates by size, height and place (see classify()).
 5. Objects. Points in no plane are clustered (DBSCAN, 12 cm); each cluster gets a z-aligned box
    (min-area rectangle) or, if a circle fits clearly better, a vertical cylinder (tube).
 6. Residuals. Per primitive on its own points, and for every pcd point the distance to the nearest
    finite primitive surface (plane polygon, box surface, cylinder tube).
The pcd has no intensity; every surface and object carries "lidar_intensity": null for stream C.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.stats import binned_statistic_2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_geom as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pcd", default=os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd"))
ap.add_argument("--out", required=True)
ap.add_argument("--labels", default=None, help="npz with per-point labels and distances (for figures)")
ap.add_argument("--voxel", type=float, default=0.02)
ap.add_argument("--floor-band", type=float, default=0.12, help="|h| below this is floor")
ap.add_argument("--mirror-below", type=float, default=0.12, help="h < -this is a floor reflection")
ap.add_argument("--ransac-dist", type=float, default=0.03)
ap.add_argument("--inlier-dist", type=float, default=0.04)
ap.add_argument("--min-plane-pts", type=int, default=250)
ap.add_argument("--max-planes", type=int, default=400)
ap.add_argument("--focus-height", type=float, default=2.0)
ap.add_argument("--upper-weight", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
np.random.seed(args.seed)
o3d.utility.random.seed(args.seed)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ============================================================================ load
with open(args.pcd, "rb") as f:
    pcd_sha = hashlib.sha256(f.read()).hexdigest()
X = np.asarray(o3d.io.read_point_cloud(args.pcd).points)  # map frame, float64
N = len(X)
log("points", N)

# ============================================================================ 1. floor
low = X[X[:, 2] < 0.3]
pc_low = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(low))
m0, _ = pc_low.segment_plane(0.03, 3, 5000)
m0 = np.asarray(m0)
if m0[2] < 0:
    m0 = -m0
m0 /= np.linalg.norm(m0[:3])
CELL = 0.5
plane_cur = m0.copy()
floor_iters = []
for f_it in range(5):  # iterate: band and cell medians from the current plane, robust plane through them
    h0 = X @ plane_cur[:3] + plane_cur[3]
    band = np.abs(h0) < 0.15
    st = binned_statistic_2d(X[band, 0], X[band, 1], h0[band], statistic="median",
                             bins=[np.arange(X[:, 0].min(), X[:, 0].max() + CELL, CELL),
                                   np.arange(X[:, 1].min(), X[:, 1].max() + CELL, CELL)])
    cnt = binned_statistic_2d(X[band, 0], X[band, 1], None, statistic="count", bins=[st.x_edge, st.y_edge]).statistic
    ok = np.isfinite(st.statistic) & (cnt >= 20)
    cx = 0.5 * (st.x_edge[:-1] + st.x_edge[1:])
    cy = 0.5 * (st.y_edge[:-1] + st.y_edge[1:])
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    # cell-median points back in the map frame: z from h0 = n.p + d
    zc = (st.statistic - plane_cur[3] - plane_cur[0] * CX - plane_cur[1] * CY) / plane_cur[2]
    P_cells = np.c_[CX[ok], CY[ok], zc[ok]]

    def res_fn(q):  # plane z = a x + b y + c
        return P_cells[:, 2] - (q[0] * P_cells[:, 0] + q[1] * P_cells[:, 1] + q[2])

    q0 = np.array([-plane_cur[0] / plane_cur[2], -plane_cur[1] / plane_cur[2], -plane_cur[3] / plane_cur[2]])
    sol = least_squares(res_fn, q0, loss="soft_l1", f_scale=0.02)
    a_, b_, c_ = sol.x
    nv = np.array([-a_, -b_, 1.0])
    new_plane = np.r_[nv, -c_] / np.linalg.norm(nv)
    ang = float(np.degrees(np.arccos(min(1.0, abs(new_plane[:3] @ plane_cur[:3])))))
    floor_iters.append({"iter": f_it, "change_deg": ang, "offset_change_m": float(abs(new_plane[3] - plane_cur[3])),
                        "tilt_deg": float(np.degrees(np.arccos(new_plane[2]))), "cells": int(ok.sum())})
    plane_cur = new_plane
    if ang < 1e-3 and floor_iters[-1]["offset_change_m"] < 1e-4:
        break
n_floor = np.array([-a_, -b_, 1.0])
nn_ = np.linalg.norm(n_floor)
n_floor /= nn_
d_floor = -c_ / nn_
tilt_deg = float(np.degrees(np.arccos(n_floor[2])))
R_fm = G.rot_a_to_b(n_floor, G.EZ)
t_fm = np.array([0.0, 0.0, d_floor])
T_floor_from_map = np.eye(4)
T_floor_from_map[:3, :3] = R_fm
T_floor_from_map[:3, 3] = t_fm
T_map_from_floor = np.linalg.inv(T_floor_from_map)
P = X @ R_fm.T + t_fm  # floor frame
h = P[:, 2]
cell_res = res_fn(sol.x) * n_floor[2]  # vertical -> normal distance
# quadratic surface on the cell medians (map-frame warp / real unevenness indicator)
A = np.c_[P_cells[:, 0] ** 2, P_cells[:, 1] ** 2, P_cells[:, 0] * P_cells[:, 1], P_cells[:, 0], P_cells[:, 1], np.ones(len(P_cells))]
qcoef, *_ = np.linalg.lstsq(A, P_cells[:, 2] - (a_ * P_cells[:, 0] + b_ * P_cells[:, 1] + c_), rcond=None)
quad = A @ qcoef
log(f"floor tilt {tilt_deg:.3f} deg, slopes dz/dx {a_ * 1000:.1f} mm/m dz/dy {b_ * 1000:.1f} mm/m")

lab = np.full(N, -1, np.int32)  # -1 unassigned, -2 floor reflection, -3 floor, >=0 primitive id
is_mirror = h < -args.mirror_below
is_floor = np.abs(h) <= args.floor_band
lab[is_mirror] = -2
lab[is_floor] = -3
floor_stats = G.stats(h[is_floor])
floor_info = {
    "method": "RANSAC init (3 cm) on z_map<0.3, then iterated soft-L1 plane through 0.5 m cell medians of |h|<0.15 m about the current plane (cells with >= 20 pts) until it moves < 0.001 deg",
    "plane_in_map": [*n_floor.tolist(), float(d_floor)],
    "tilt_deg": tilt_deg,
    "slope_dz_dx_mm_per_m": float(a_ * 1000),
    "slope_dz_dy_mm_per_m": float(b_ * 1000),
    "tilt_azimuth_deg_downhill": float(np.degrees(np.arctan2(-b_, -a_))),
    "n_cells": int(ok.sum()),
    "iterations": floor_iters,
    "ransac_init_plane_in_map": m0.tolist(),
    "cell_median_residual_m": {
        "p5": float(np.percentile(cell_res, 5)), "median": float(np.median(cell_res)),
        "p95": float(np.percentile(cell_res, 95)), "abs_p95": float(np.percentile(np.abs(cell_res), 95)),
    },
    "quadratic_warp_on_cells_m": {"min": float(quad.min()), "max": float(quad.max()),
                                  "coef_x2_y2_xy_x_y_1": qcoef.tolist()},
    "floor_band_points": floor_stats,
    "note": "Cell-median residuals show the floor is higher in the room centre than at the walls (see fig_floor_flatness). "
            "Whether this is real floor shape or GLIM map warp is not known from the pcd alone; the spec uses one plane.",
}

# ============================================================================ 2. working cloud
cand = (lab == -1) & (h > args.floor_band)
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[cand]))
pcd_ds, _, trace = pc.voxel_down_sample_and_trace(args.voxel, pc.get_min_bound() - 1, pc.get_max_bound() + 1)
Y = np.asarray(pcd_ds.points)
pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.12, max_nn=30))
NY = np.asarray(pcd_ds.normals)
log("working voxels", len(Y), "from", cand.sum())

# ============================================================================ 3. planes
from scipy import ndimage  # noqa: E402

remaining = np.ones(len(Y), bool)
planes = []  # dicts with voxel indices


def vertical_ransac(idx, thr, iters=600, rng=np.random.default_rng(args.seed)):
    """RANSAC for a vertical plane (a line in xy) among voxels idx. Returns plane (a, b, 0, d) or None."""
    xy = Y[idx, :2]
    best, best_n = None, 0
    sub = idx if len(idx) < 60000 else rng.choice(idx, 60000, replace=False)
    sxy = Y[sub, :2]
    for _ in range(iters):
        i, j = rng.integers(0, len(sub), 2)
        dv = sxy[j] - sxy[i]
        L = np.linalg.norm(dv)
        if L < 0.3:
            continue
        nrm = np.array([-dv[1], dv[0]]) / L
        cnt = int((np.abs((sxy - sxy[i]) @ nrm) < thr).sum())
        if cnt > best_n:
            best_n, best = cnt, np.r_[nrm, 0.0, -nrm @ sxy[i]]
    return best


def fit_vertical(p, w):
    """Weighted LS vertical plane (normal horizontal) through points p."""
    w = w / w.sum()
    c = (w[:, None] * p[:, :2]).sum(0)
    q = p[:, :2] - c
    ev, evec = np.linalg.eigh((q * w[:, None]).T @ q)
    nrm = evec[:, 0]
    if nrm[0] < 0 or (nrm[0] == 0 and nrm[1] < 0):
        nrm = -nrm
    return np.r_[nrm, 0.0, -nrm @ c]


def extract(tag, ransac_dist, inlier_dist, min_pts, normal_cos, vertical_only, grow_cell, min_area, max_fails):
    fails = it = 0
    n0 = len(planes)
    while remaining.sum() > min_pts and len(planes) < args.max_planes and fails < max_fails:
        it += 1
        idx = np.where(remaining)[0]
        if vertical_only:
            idx = idx[np.abs(NY[idx, 2]) < 0.6]
            if len(idx) < min_pts:
                break
            m = vertical_ransac(idx, ransac_dist)
            if m is None:
                break
            inl = np.where(np.abs(G.plane_dist(m, Y[idx])) < ransac_dist)[0]
        else:
            sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Y[idx]))
            m, inl = sub.segment_plane(ransac_dist, 3, 3000)
            inl = np.asarray(inl)
            m = np.asarray(m) / np.linalg.norm(m[:3])
        if len(inl) < min_pts:
            break
        cand_i = idx[(np.abs(G.plane_dist(m, Y[idx])) < inlier_dist) & (np.abs(NY[idx] @ m[:3]) > normal_cos)]
        if len(cand_i) < min_pts:
            # a plane through clutter: take out its inliers whose normals disagree (they go to clustering)
            bad = idx[inl][np.abs(NY[idx[inl]] @ m[:3]) <= normal_cos]
            remaining[bad] = False
            fails += 1
            continue
        # region growing: connected pieces on a raster in the plane
        o, u, v = G.plane_frame(m, Y[cand_i].mean(0))
        uv = G.to_uv(Y[cand_i], o, u, v)
        lo = uv.min(0)
        ij = np.floor((uv - lo) / grow_cell).astype(int)
        grid = np.zeros(ij.max(0) + 1, bool)
        grid[ij[:, 0], ij[:, 1]] = True
        grid = ndimage.binary_dilation(grid, iterations=1)
        lab_g, ng = ndimage.label(grid, structure=np.ones((3, 3)))
        comp = lab_g[ij[:, 0], ij[:, 1]]
        kept_any = False
        for c in np.unique(comp):
            sel = cand_i[comp == c]
            if len(sel) < min_pts:
                continue
            w = np.where(Y[sel, 2] < args.focus_height, 1.0, args.upper_weight)
            pl = fit_vertical(Y[sel], w) if vertical_only else G.fit_plane(Y[sel], w)
            d = np.abs(G.plane_dist(pl, Y[sel]))
            sel = sel[d < inlier_dist]
            if len(sel) < min_pts:
                continue
            o2, u2, v2 = G.plane_frame(pl, Y[sel].mean(0))
            uv2 = G.to_uv(Y[sel], o2, u2, v2)
            area = len(np.unique(np.floor(uv2 / 0.05).astype(int), axis=0)) * 0.0025
            if area < min_area:
                continue
            planes.append({"plane": pl, "vox": sel, "pass": tag, "inlier_dist": inlier_dist})
            remaining[sel] = False
            kept_any = True
        if not kept_any:
            fails += 1
            remaining[idx[inl]] = False  # move on; these go to clustering
        else:
            fails = 0
        if it % 25 == 0:
            log(f"[{tag}] iter {it}: planes {len(planes)}, remaining voxels {remaining.sum()}")
    log(f"[{tag}] done: {len(planes) - n0} planes after {it} RANSAC runs, {remaining.sum()} voxels left")


# pass 1: clean planes (3 cm), any orientation
extract("fine", args.ransac_dist, args.inlier_dist, args.min_plane_pts, np.cos(np.radians(25)), False, 0.10, 0.15, 25)
# pass 2: rough vertical surfaces (curtains, wall relief) from what is left: 10 cm, vertical only, larger pieces
# give pass 2 every voxel not in a fine plane (pass 1 may have dropped clutter voxels from the pool)
in_fine = np.zeros(len(Y), bool)
for pl in planes:
    in_fine[pl["vox"]] = True
remaining[:] = ~in_fine
extract("rough", 0.10, 0.12, 4 * args.min_plane_pts, np.cos(np.radians(60)), True, 0.20, 1.0, 15)

# map voxel membership back to original points (trace: voxel -> original indices within cand)
cand_idx = np.where(cand)[0]
vox_owner = np.full(len(Y), -1, np.int32)
for k, pl in enumerate(planes):
    vox_owner[pl["vox"]] = k
orig_owner = np.full(N, -1, np.int32)
for vi, tr in enumerate(trace):
    if vox_owner[vi] >= 0:
        orig_owner[cand_idx[np.asarray(tr)]] = vox_owner[vi]

# ============================================================================ 4. surfaces: polygons, stats, classes
interior_xy = None  # set from the floor polygon below


def describe_plane(k, pl, pts):
    plane = pl["plane"]
    n = plane[:3]
    o, u, v = G.plane_frame(plane, pts.mean(0))
    uv = G.to_uv(pts, o, u, v)
    res = 0.05 if len(pts) < 200000 else 0.10
    pm = G.PlaneMask(uv, res=res, close_cells=3)
    polys = pm.polygons(simplify=0.05)
    d = G.plane_dist(plane, pts)
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    low_ = pts[:, 2] < args.focus_height
    orient = "horizontal" if abs(n[2]) > 0.95 else ("vertical" if abs(n[2]) < 0.10 else "slanted")
    return {
        "id": f"S{k:03d}",
        "orientation": orient,
        "normal_tilt_from_vertical_deg": float(np.degrees(np.arcsin(min(1.0, abs(n[2]))))) if orient != "horizontal" else None,
        "normal_tilt_from_up_deg": float(np.degrees(np.arccos(min(1.0, abs(n[2]))))) if orient == "horizontal" else None,
        "plane": plane.tolist(),
        "frame": {"origin": o.tolist(), "u": u.tolist(), "v": v.tolist()},
        "uv_range": [float(uv[:, 0].min()), float(uv[:, 0].max()), float(uv[:, 1].min()), float(uv[:, 1].max())],
        "length_u_m": float(np.ptp(uv[:, 0])),
        "length_v_m": float(np.ptp(uv[:, 1])),
        "z_range_m": [zmin, zmax],
        "area_m2": pm.area,
        "coverage": float(pm.area / max(np.ptp(uv[:, 0]) * np.ptp(uv[:, 1]), 1e-6)),
        "polygon_uv": [p.round(4).tolist() for p in polys[:3]],
        "polygon": [G.from_uv(p, o, u, v).round(4).tolist() for p in polys[:1]],
        "n_points": int(len(pts)),
        "fit_pass": pl["pass"],
        "inlier_dist_m": pl["inlier_dist"],
        "residual": {"all": G.stats(d), "below_focus": G.stats(d[low_]), "above_focus": G.stats(d[~low_])},
        "_mask": pm,
    }


surfaces = []
for k, pl in enumerate(planes):
    pts = P[orig_owner == k]
    surfaces.append(describe_plane(k, pl, pts))

# floor surface (z = 0) with the room outline from floor points
floor_pts = P[is_floor]
floor_plane = np.array([0.0, 0.0, 1.0, 0.0])
fo, fu, fv = G.plane_frame(floor_plane, np.array([0.0, 0.0, 0.0]))
_wall_like = np.zeros(N, bool)
for _k, _pl in enumerate(planes):
    if abs(_pl["plane"][2]) < 0.10:
        _wall_like |= (orig_owner == _k)
_outline_pts = np.r_[floor_pts, P[_wall_like & (h < args.focus_height)]]
fmask = G.PlaneMask(G.to_uv(_outline_pts, fo, fu, fv), res=0.10, close_cells=4)
fpoly = fmask.polygons(simplify=0.08)
floor_surface = {
    "id": "FLOOR", "class": "floor", "orientation": "horizontal", "plane": floor_plane.tolist(),
    "frame": {"origin": fo.tolist(), "u": fu.tolist(), "v": fv.tolist()},
    "polygon_uv": [p.round(4).tolist() for p in fpoly[:1]],
    "polygon": [G.from_uv(p, fo, fu, fv).round(4).tolist() for p in fpoly[:1]],
    "area_m2": fmask.area, "n_points": int(is_floor.sum()),
    "residual": {"all": G.stats(h[is_floor])},
    "material": {"suggested": "floor_glossy", "basis": "mirror images of walls under the floor in the pcd (specular floor)",
                 "status": "suggested, unverified (no photos)"},
    "lidar_intensity": None,
    "_mask": fmask,
}
fl_poly = np.array(fpoly[0]) if fpoly else None
room_centroid = fl_poly.mean(0) if fl_poly is not None else P[is_floor, :2].mean(0)

# dominant wall direction (for the report and for Blender convenience; the spec stays in GLIM yaw)
vert = [s for s in surfaces if s["orientation"] == "vertical"]
angs = np.array([np.degrees(np.arctan2(s["plane"][1], s["plane"][0])) % 90 for s in vert])
wts = np.array([s["area_m2"] for s in vert])
hist, edges = np.histogram(angs, bins=360, range=(0, 90), weights=wts)
room_yaw = float(edges[np.argmax(hist)] + 0.125)
log(f"dominant wall normal direction mod 90: {room_yaw:.2f} deg")


def inside_floor(xy):
    if fl_poly is None:
        return np.ones(len(xy), bool)
    from matplotlib.path import Path

    return Path(fl_poly).contains_points(xy)


def classify(s):
    n = np.array(s["plane"][:3])
    z0, z1 = s["z_range_m"]
    L = s["length_u_m"]
    Hh = s["length_v_m"]
    if s["orientation"] == "horizontal":
        zc = float(np.median([z0, z1]))
        if zc > 5.0:
            return "ceiling", "ceiling_panel"
        if zc < 2.5:
            return "furniture_top", "furniture_generic"
        return "horizontal_misc", "unknown"
    if s["orientation"] == "slanted":
        if z0 > 4.5:
            return "ceiling_slanted", "ceiling_panel"
        return "slanted_misc", "unknown"
    # vertical
    if z0 > 4.5:
        return "ceiling_vertical", "ceiling_panel"
    if z1 < 2.6:
        return "furniture_face", "furniture_generic"
    if Hh >= 2.5 and L >= 1.2:
        return "wall", "wall_painted"
    if Hh >= 2.5:
        return "wall_jog", "wall_painted"
    if z0 > 1.0 and z1 < 5.0 and s["area_m2"] > 3.0:
        return "wall_panel", "panel_unknown (screen or board?)"
    return "vertical_misc", "unknown"


for s in surfaces:
    cls, mat = classify(s)
    if s["fit_pass"] == "rough":
        cls = cls + "_rough"
        if cls.startswith("wall"):
            mat = "curtain_or_wall_relief"
    s["class"] = cls
    s["material"] = {"suggested": mat, "status": "suggested, unverified (no photos)"}
    s["lidar_intensity"] = None
    if cls == "wall" and s["residual"]["below_focus"].get("p95_m", 0) > 0.06:
        s["material"] = {"suggested": "curtain_fabric_or_uneven_wall",
                         "basis": f"p95 residual below {args.focus_height} m is {s['residual']['below_focus']['p95_m']:.3f} m (wavy surface)",
                         "status": "suggested, unverified (no photos)"}
    if s["orientation"] == "vertical":
        # interior side: the side of the room centroid; store the normal pointing into the room
        o = np.array(s["frame"]["origin"])
        nvec = np.array(s["plane"][:3])
        s["normal_into_room"] = (nvec if (np.r_[room_centroid, 1.0] - o) @ nvec > 0 else -nvec).tolist()

# ============================================================================ 4a. wall lean (map-warp check)
# lean > 0: the wall's top is further from the room than its foot. A plain tilt of the map would make
# opposite walls lean in opposite senses; the same sense on every side means the map is not a rigid copy
# of a box-shaped room (or the room is not box-shaped).
lean_rows = []
Mv = np.zeros((3, 3))
for s_ in surfaces:
    if s_["orientation"] != "vertical" or not s_["class"].startswith("wall"):
        continue
    n_ = np.array(s_["plane"][:3])
    nin = np.array(s_["normal_into_room"])
    nn_in = n_ if n_[:2] @ nin[:2] > 0 else -n_
    s_["lean_top_away_from_room_deg"] = float(np.degrees(np.arcsin(np.clip(nn_in[2], -1, 1))))
    s_["leaning_gt_2deg"] = bool(abs(s_["lean_top_away_from_room_deg"]) > 2.0)
    if s_["fit_pass"] == "fine" and s_["area_m2"] > 10:
        lean_rows.append({"id": s_["id"], "area_m2": s_["area_m2"],
                          "into_room_azimuth_deg": float(np.degrees(np.arctan2(nin[1], nin[0]))),
                          "lean_deg": s_["lean_top_away_from_room_deg"]})
        Mv += s_["area_m2"] * np.outer(n_, n_)
if lean_rows:
    ev_, evec_ = np.linalg.eigh(Mv)
    vv = evec_[:, 0] * np.sign(evec_[2, 0])
    leans = np.array([r["lean_deg"] for r in lean_rows])
    # per side (into-room azimuth snapped to the room axes), area-weighted mean lean
    sides = {}
    for r in lean_rows:
        k_side = int(np.round(((r["into_room_azimuth_deg"] - room_yaw) % 360) / 90.0)) % 4
        sides.setdefault(k_side, []).append(r)
    side_lean = {}
    for k_side, rows in sides.items():
        w_ = np.array([r["area_m2"] for r in rows])
        side_lean[k_side] = float(np.sum(w_ * np.array([r["lean_deg"] for r in rows])) / w_.sum())
    pairs = {}
    for a_s, b_s in ((0, 2), (1, 3)):
        if a_s in side_lean and b_s in side_lean:
            pairs[f"sides_{a_s}_{b_s}"] = {
                "into_room_azimuth_deg": [float((room_yaw + 90 * a_s + 180) % 360 - 180), float((room_yaw + 90 * b_s + 180) % 360 - 180)],
                "lean_deg": [side_lean[a_s], side_lean[b_s]],
                "symmetric_outward_part_deg": 0.5 * (side_lean[a_s] + side_lean[b_s]),
                "residual_tilt_part_deg": 0.5 * (side_lean[a_s] - side_lean[b_s]),
            }
    wall_check = {
        "per_side_pairs": pairs,
        "walls_used": lean_rows,
        "wall_implied_vertical_in_F": vv.tolist(),
        "angle_wall_vertical_to_floor_normal_deg": float(np.degrees(np.arccos(min(1.0, vv[2])))),
        "lean_deg_median": float(np.median(leans)),
        "lean_deg_range": [float(leans.min()), float(leans.max())],
        "share_leaning_outward": float((leans > 0).mean()),
        "note": "Every large wall leans outward at the top while the floor is higher in the middle: the map looks "
                "bowl-warped (cause not known: GLIM map drift or a lidar elevation-angle error are candidates; "
                "a real non-box room is not excluded). Primitives are fitted with weight on h < focus height.",
    }
else:
    wall_check = None
log("wall check", json.dumps({k: v for k, v in (wall_check or {}).items() if k != "walls_used"}))

# ============================================================================ 4b. door candidates
# A door in a wall: over 0.7-2.6 m of the wall's length, the wall is missing at 0.4-1.9 m (points lie
# behind it = recess or opening, in front of it = occluded, or none) while the wall is there at 2.3-2.8 m
# (lintel). Uses every non-reflection point within 0.6 m of the wall. Heuristic; reported with evidence.
doors = []
DC = 0.05
for s in [s for s in surfaces if s["class"] == "wall" and s["fit_pass"] == "fine"]:
    o = np.array(s["frame"]["origin"]); u = np.array(s["frame"]["u"]); nin = np.array(s["normal_into_room"])
    q = P - o
    uu, off = q @ u, q @ nin
    u0, u1 = s["uv_range"][0], s["uv_range"][1]
    m = (~is_mirror) & (uu > u0) & (uu < u1) & (np.abs(off) < 0.6) & (h > 0.0) & (h < 3.0)
    if m.sum() < 100:
        continue
    iu = np.floor((uu[m] - u0) / DC).astype(int)
    iz = np.floor(h[m] / DC).astype(int)
    nu = iu.max() + 1
    nz = int(3.0 / DC)
    wall_c = np.zeros((nu, nz), bool)
    behind_c = np.zeros((nu, nz), bool)
    front_c = np.zeros((nu, nz), bool)
    o_m = off[m]
    wall_c[iu[np.abs(o_m) < 0.04], iz[np.abs(o_m) < 0.04]] = True
    behind_c[iu[o_m < -0.06], iz[o_m < -0.06]] = True
    front_c[iu[o_m > 0.06], iz[o_m > 0.06]] = True
    zc_ = (np.arange(nz) + 0.5) * DC
    low_r = (zc_ > 0.4) & (zc_ < 1.9)
    top_r = (zc_ > 2.3) & (zc_ < 2.8)
    wall_low = wall_c[:, low_r].mean(1)
    lintel = wall_c[:, top_r].mean(1)
    behind_low = (behind_c[:, low_r] & ~wall_c[:, low_r]).mean(1)
    front_low = (front_c[:, low_r] & ~wall_c[:, low_r]).mean(1)
    door_col = (wall_low < 0.25) & (lintel > 0.4)
    door_col[:4] = False  # not at the wall's ends
    door_col[-4:] = False
    lab_r, nr = ndimage.label(ndimage.binary_closing(door_col, iterations=2))
    for r in range(1, nr + 1):
        cols = np.where(lab_r == r)[0]
        width = len(cols) * DC
        if not (0.7 <= width <= 2.6):
            continue
        b_ = float(behind_low[cols].mean())
        f_ = float(front_low[cols].mean())
        kind = "recess_or_opening_seen_behind" if b_ >= 0.3 else ("occluded_by_something_in_front" if f_ >= 0.3 else "no_points")
        doors.append({
            "id": f"D{len(doors):02d}", "class": "door_candidate", "wall": s["id"],
            "u_range": [float(u0 + cols[0] * DC), float(u0 + (cols[-1] + 1) * DC)],
            "width_m": width, "height_assumed_m": 2.1,
            "evidence": {"wall_cells_0.4-1.9m": float(wall_low[cols].mean()),
                         "lintel_wall_cells_2.3-2.8m": float(lintel[cols].mean()),
                         "behind_cells_0.4-1.9m": b_, "front_cells_0.4-1.9m": f_, "kind": kind},
            "confidence": "medium" if kind == "recess_or_opening_seen_behind" else "low",
            "material": {"suggested": "door", "status": "suggested, unverified (no photos)"},
            "lidar_intensity": None,
        })
log(f"door candidates: {len(doors)}")

# ============================================================================ 5. objects from leftovers
left = (lab == -1) & (orig_owner < 0) & (h > args.floor_band)
Lp = P[left]
pcl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Lp))
cl = np.asarray(pcl.cluster_dbscan(eps=0.12, min_points=8))
log("leftover points", len(Lp), "clusters", cl.max() + 1)
objects = []
obj_owner = np.full(N, -1, np.int32)
left_idx = np.where(left)[0]
def split_cluster(sel, max_len=2.5):
    """Split a cluster along its long xy axis (and in height) until every piece is <= max_len long."""
    out, stack = [], [sel]
    while stack:
        q = stack.pop()
        pts = Lp[q]
        if len(q) < 30:
            out.append(q)
            continue
        c, sz, yaw = G.min_area_rect(pts[:, :2])
        hz = np.ptp(pts[:, 2])
        if sz[0] <= max_len and hz <= max_len:
            out.append(q)
            continue
        if sz[0] >= hz:
            ax_ = np.array([np.cos(yaw), np.sin(yaw)])
            t = pts[:, :2] @ ax_
        else:
            t = pts[:, 2]
        k = max(2, int(np.ceil(np.ptp(t) / max_len)))
        edges = np.linspace(t.min(), t.max() + 1e-9, k + 1)
        part = np.digitize(t, edges[1:-1])
        for j in range(k):
            if (part == j).any():
                stack.append(q[part == j])
    return out


pieces = []
for c in range(cl.max() + 1):
    sel = np.where(cl == c)[0]
    if len(sel) < 30:
        continue
    pieces += split_cluster(sel)
for sel in pieces:
    if len(sel) < 30:
        continue
    pts = Lp[sel]
    z0, z1 = np.percentile(pts[:, 2], [0.5, 99.5])
    cen, size2, yaw = G.min_area_rect(pts[:, :2])
    box = {"center": [float(cen[0]), float(cen[1]), float((z0 + z1) / 2)],
           "size": [float(size2[0]), float(size2[1]), float(z1 - z0)], "yaw_deg": float(np.degrees(yaw))}
    db = G.dist_box_surface(pts, box["center"], box["size"], yaw)
    prim = "box"
    cyl = None
    if size2[0] < 1.4 * max(size2[1], 1e-3) and 0.15 < size2[0] < 2.5:
        ccen, rr = G.fit_circle(pts[:, :2])
        dc = G.dist_cylinder_surface(pts, ccen, rr, z0, z1)
        inside_rect = np.all(np.abs(ccen - cen) < size2[0] / 2)
        if (0.05 < rr < 1.2 and inside_rect and np.median(dc) < 0.05 and np.median(dc) < 0.6 * np.median(db)):
            prim = "cylinder"
            cyl = {"center_xy": ccen.tolist(), "radius": rr, "z_range": [float(z0), float(z1)]}
    d = dc if prim == "cylinder" else db
    if z0 > 4.5:
        cls, mat = "ceiling_fixture", "fixture_metal"
    elif z1 < 2.6:
        cls, mat = ("furniture" if max(size2) > 0.5 else "small_object"), "furniture_generic"
    else:
        cls, mat = "tall_object", "unknown"
    cen_xy = cyl["center_xy"] if cyl else box["center"][:2]
    if not inside_floor(np.array([cen_xy]))[0]:
        cls = "outside_" + cls
    k = len(objects)
    objects.append({
        "id": f"O{k:03d}", "class": cls, "primitive": prim, "box": box, "cylinder": cyl,
        "n_points": int(len(pts)), "residual": {"all": G.stats(d)},
        "visible_below_focus": bool(z0 < args.focus_height),
        "material": {"suggested": mat, "status": "suggested, unverified (no photos)"},
        "lidar_intensity": None,
    })
    obj_owner[left_idx[sel]] = k
log("objects", len(objects))

# ============================================================================ 6. cloud -> primitives distance
dmin = np.full(N, np.inf)
nearest = np.full(N, -1, np.int32)  # index into a combined list
prim_names = []


def upd(dist, mask_idx, name):
    k = len(prim_names)
    prim_names.append(name)
    better = dist < dmin[mask_idx]
    dmin[mask_idx[better]] = dist[better]
    nearest[mask_idx[better]] = k


all_idx = np.arange(N)
# floor
fd = np.sqrt(h ** 2 + fmask.outside_dist(P[:, :2] - fo[:2]) ** 2)
upd(fd, all_idx, "FLOOR")
for s in surfaces:
    pm = s["_mask"]
    o = np.array(s["frame"]["origin"]); u = np.array(s["frame"]["u"]); v = np.array(s["frame"]["v"])
    lo3 = np.minimum.reduce([G.from_uv(np.array([[pm.lo[0], pm.lo[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.hi[0], pm.hi[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.lo[0], pm.hi[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.hi[0], pm.lo[1]]]), o, u, v)[0]]) - 0.5
    hi3 = np.maximum.reduce([G.from_uv(np.array([[pm.lo[0], pm.lo[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.hi[0], pm.hi[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.lo[0], pm.hi[1]]]), o, u, v)[0],
                             G.from_uv(np.array([[pm.hi[0], pm.lo[1]]]), o, u, v)[0]]) + 0.5
    near = np.where(np.all((P > lo3) & (P < hi3), axis=1))[0]
    if len(near) == 0:
        continue
    q = P[near]
    dperp = G.plane_dist(np.array(s["plane"]), q)
    dpar = pm.outside_dist(G.to_uv(q, o, u, v))
    upd(np.sqrt(dperp ** 2 + dpar ** 2), near, s["id"])
for ob in objects:
    if ob["primitive"] == "cylinder":
        c = ob["cylinder"]
        near = np.where((np.abs(P[:, 0] - c["center_xy"][0]) < c["radius"] + 0.5) &
                        (np.abs(P[:, 1] - c["center_xy"][1]) < c["radius"] + 0.5))[0]
        dd = G.dist_cylinder_surface(P[near], c["center_xy"], c["radius"], *c["z_range"])
    else:
        b = ob["box"]
        r = 0.5 * np.hypot(b["size"][0], b["size"][1]) + 0.5
        near = np.where((np.abs(P[:, 0] - b["center"][0]) < r) & (np.abs(P[:, 1] - b["center"][1]) < r))[0]
        dd = G.dist_box_surface(P[near], b["center"], b["size"], np.radians(b["yaw_deg"]))
    upd(dd, near, ob["id"])

valid = ~is_mirror
below = valid & (h < args.focus_height)
above = valid & (h >= args.focus_height)


def dsum(m):
    d = dmin[m]
    out = G.stats(d)
    for t in (0.02, 0.05, 0.10):
        out[f"frac_within_{int(t * 100)}cm"] = float((d <= t).mean())
    return out


summary = {
    "cloud_to_primitives": {
        "all_points_excl_floor_reflections": dsum(valid),
        f"below_{args.focus_height}m": dsum(below),
        f"above_{args.focus_height}m": dsum(above),
        "floor_band_only": dsum(is_floor),
        "non_floor_below_focus": dsum(below & ~is_floor),
        "including_floor_reflections": dsum(np.ones(N, bool)),
    },
    "point_assignment": {
        "floor": int(is_floor.sum()), "floor_reflection": int(is_mirror.sum()),
        "planes": int((orig_owner >= 0).sum()), "objects": int((obj_owner >= 0).sum()),
        "unassigned_noise": int(((lab == -1) & (orig_owner < 0) & (obj_owner < 0)).sum()),
    },
    "counts": {"surfaces": len(surfaces), "objects": len(objects), "door_candidates": len(doors)},
}
cls_counts = {}
for s in surfaces:
    cls_counts[s["class"]] = cls_counts.get(s["class"], 0) + 1
for ob in objects:
    cls_counts[ob["class"]] = cls_counts.get(ob["class"], 0) + 1
summary["class_counts"] = cls_counts
log("summary", json.dumps(summary["cloud_to_primitives"]["all_points_excl_floor_reflections"]))

# ============================================================================ write
try:
    commit = subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                     text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status",
                                          "--porcelain", "--", "."], text=True).strip())
except Exception:
    commit, dirty = None, None


def clean(s):
    return {k: v for k, v in s.items() if not k.startswith("_")}


spec = {
    "schema": "racing-isaac-sim/scene_spec v0.1",
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "source": {"pcd": os.path.abspath(args.pcd), "pcd_sha256": pcd_sha, "n_points": N,
               "fields": "x y z (no intensity)", "code": "scripts/scene/pcd_to_scene_spec.py",
               "git_commit": commit, "git_dirty": dirty, "args": vars(args)},
    "frames": {
        "floor_frame": "F: GLIM map frame rotated by the smallest rotation taking the floor normal to +z, "
                       "then shifted so the floor plane is z = 0. GLIM yaw kept. Units m.",
        "T_floor_from_map": T_floor_from_map.tolist(),
        "T_map_from_floor": T_map_from_floor.tolist(),
        "floor_tilt_deg": tilt_deg,
        "dominant_wall_normal_deg_mod90": room_yaw,
        "note": "p_F = R p_map + t. Everything below is in F.",
    },
    "floor_fit": floor_info,
    "wall_vertical_check": wall_check,
    "focus_height_m": args.focus_height,
    "lidar_intensity_note": "pcd has no intensity; stream C fills lidar_intensity per surface/object from Mid-360 data",
    "floor": clean(floor_surface),
    "surfaces": [clean(s) for s in surfaces],
    "door_candidates": doors,
    "objects": objects,
    "summary": summary,
}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    json.dump(spec, f, indent=1)
log("wrote", args.out)
if args.labels:
    np.savez_compressed(args.labels, P=P.astype(np.float32), dmin=dmin.astype(np.float32),
                        plane_owner=orig_owner, obj_owner=obj_owner, lab=lab, nearest=nearest,
                        prim_names=np.array(prim_names))
    log("wrote", args.labels)
