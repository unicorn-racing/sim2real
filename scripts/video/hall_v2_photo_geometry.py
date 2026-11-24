"""Geometry the lidar map does not give, measured on the aligned video frames: ceiling lights, coffer coves,
curtain hems, doors (from the baked wall colour), for ``scripts/scene/hall_v2_layout.py --photo``.

    ~/miniforge3/envs/rsim/bin/python scripts/video/hall_v2_photo_geometry.py \
        --cameras <align_mesh>/cameras_F.json --mesh <hall_v1_flat_raycast.npz> --layout <hall_v1_layout.json> \
        --spec <scene_spec.json> --points <align_mesh>/cloud_F.npz --out <photo_geometry.json> \
        [--bake <bake dir of the v1 mesh> (doors)] [--fig <png>]

Downlights: in every frame the small saturated blobs (all channels >= ``--sat``, 3-``--max-area`` px at 1080 x 1920,
fill ratio of the bounding box > 0.4) are lamps or their reflections. The ray through each blob centre is cast
against the hall mesh; only hits on the ceiling count (floor reflections hit the floor and are dropped). Hits are
clustered (``--cluster`` m); a cluster seen in >= ``--min-frames`` frames is a downlight at the median hit,
compared with the lidar's ceiling fixtures of scene_spec (nearest centre).
Coves: the coffers are the connected "high" cells of the v1 ceiling height field; their four edges at the low
ceiling level are the LED coves (the photos show a bright band round every coffer); each edge is checked on the
frames (median sRGB brightness of the pixels 0.15 m inside the coffer edge, from the frames that see it).
Curtain hems: SfM points within 0.25 m of the v1 curtain sheet; per side the 2nd percentile of their height
(points on the fabric reach down to the hem). Compared with the lidar hem (v1 ``bottom_above_local_floor``).
Valance: the swag band at the top of the curtains (seen on the frames; lidar points 5.6-6.4 m show the swags);
its lower edge and swag period from the lidar points in front of the curtain line above 5 m.
Doors (``--bake``): along each wall, the baked colour of the 0.10-0.45 m band (white skirting panels everywhere
except doors, which are wood from the floor): runs of wood-coloured texels >= 0.7 m wide are door leaves.
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage


def idx(n):
    return int(os.path.splitext(os.path.basename(n))[0].split("_")[-1])


def downlights(cams, scene, tri_part, ceil_id, a):
    obs = []
    for c in cams:
        im = np.asarray(Image.open(c["image"]).convert("RGB"))
        sat = (im >= a.sat).all(-1)
        lab, n = ndimage.label(sat)
        if n == 0:
            continue
        objs = ndimage.find_objects(lab)
        area = ndimage.sum(sat, lab, np.arange(1, n + 1))
        cy, cx = np.array(ndimage.center_of_mass(sat, lab, np.arange(1, n + 1))).T
        K = np.array(c["K"])
        T = np.array(c["T_F_cam"])
        for k, sl in enumerate(objs):
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            if not (3 <= area[k] <= a.max_area) or area[k] / (h * w) < 0.4 or max(h, w) > 3 * min(h, w) + 2:
                continue
            d = np.array([(cx[k] + 0.5 - K[0, 2]) / K[0, 0], (cy[k] + 0.5 - K[1, 2]) / K[1, 1], 1.0])
            d /= np.linalg.norm(d)
            obs.append((idx(c["name"]), *T[:3, 3], *(T[:3, :3] @ d), area[k], K[0, 0]))
    if not obs:
        return [], {}
    O = np.array(obs)
    r = scene.cast_rays(o3d.core.Tensor(O[:, 1:7].astype(np.float32)))
    t = r["t_hit"].numpy()
    pid = r["primitive_ids"].numpy()
    ok = np.isfinite(t)
    on_ceil = np.zeros(len(O), bool)
    on_ceil[ok] = tri_part[pid[ok]] == ceil_id
    X = O[:, 1:4] + O[:, 4:7] * np.where(ok, t, 0)[:, None]
    floor_id = a.floor_id
    on_floor = np.zeros(len(O), bool)
    on_floor[ok] = tri_part[pid[ok]] == floor_id
    # gloss: blobs on the floor whose mirror ray (about z = 0) ends near a ceiling blob = lamp reflections.
    # Their solid angle vs the direct lamp blobs at the same path length tells how blurred the reflection is.
    Xc = X[on_ceil]
    gl = {}
    if on_floor.any() and len(Xc):
        Df = O[on_floor, 4:7].copy()
        Pf = X[on_floor]
        Dm = Df * np.array([1, 1, -1.0])
        tc = (np.median(Xc[:, 2]) - Pf[:, 2]) / np.maximum(Dm[:, 2], 1e-6)
        Q = Pf + Dm * tc[:, None]
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(Xc[:, :2]).query(Q[:, :2])
        mirror = dd < 0.3
        path_f = t[on_floor] + tc                               # camera -> floor -> lamp
        sa_f = O[on_floor, 7] / O[on_floor, 8] ** 2 * path_f ** 2  # blob solid angle x path^2 (m^2 at the lamp)
        sa_c = O[on_ceil, 7] / O[on_ceil, 8] ** 2 * t[on_ceil] ** 2
        gl = {"floor_blobs": int(on_floor.sum()), "mirror_consistent": int(mirror.sum()),
              "lamp_area_m2_direct_median": float(np.median(sa_c)),
              "lamp_area_m2_reflected_median": float(np.median(sa_f[mirror])) if mirror.any() else None,
              "note": "saturated-blob areas back-projected to the lamp distance; reflected / direct ~ 1 means a "
                      "mirror-like floor, >> 1 a blurred (rougher) one. Saturation makes both areas lower bounds."}
    X, fr = X[on_ceil], O[on_ceil, 0]
    # greedy clustering in xy
    order = np.argsort(X[:, 0])
    used = np.zeros(len(X), bool)
    out = []
    for i in order:
        if used[i]:
            continue
        m = (~used) & (np.linalg.norm(X[:, :2] - X[i, :2], axis=1) < a.cluster)
        c = np.median(X[m], 0)
        m = (~used) & (np.linalg.norm(X[:, :2] - c[:2], axis=1) < a.cluster)
        used |= m
        nf = len(np.unique(fr[m]))
        if nf >= a.min_frames:
            out.append({"xyz": np.median(X[m], 0).round(3).tolist(), "frames": int(nf), "obs": int(m.sum()),
                        "spread_m": float(np.median(np.linalg.norm(X[m, :2] - np.median(X[m, :2], 0), axis=1)))})
    stats = {"blobs": int(len(O)), "blobs_on_ceiling": int(on_ceil.sum()), "blobs_hit_floor_or_wall": int(ok.sum() - on_ceil.sum()),
             "floor_gloss": gl}
    return out, stats


def coffers(L):
    ch = L["ceiling_heightfield"]
    CZ = np.array(ch["z"], float)
    split = ch["levels_flat"]["split"]
    high = np.nan_to_num(CZ, nan=0) >= split
    lab, n = ndimage.label(high)
    out = []
    for k in range(1, n + 1):
        ii, jj = np.nonzero(lab == k)
        if len(ii) < 6:
            continue
        a0, a1 = ch["a0"] + ii.min() * ch["cell"], ch["a0"] + (ii.max() + 1) * ch["cell"]
        b0, b1 = ch["b0"] + jj.min() * ch["cell"], ch["b0"] + (jj.max() + 1) * ch["cell"]
        fill = len(ii) / ((ii.max() - ii.min() + 1) * (jj.max() - jj.min() + 1))
        out.append({"a": [float(a0), float(a1)], "b": [float(b0), float(b1)], "cells": int(len(ii)), "fill": float(fill)})
    return out, ch["levels_flat"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--points", required=True, help="cloud_F.npz of align_to_map (SfM points in F)")
    ap.add_argument("--pcd", default=os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd"))
    ap.add_argument("--bake", default=None)
    ap.add_argument("--sat", type=int, default=250)
    ap.add_argument("--max-area", type=int, default=900)
    ap.add_argument("--cluster", type=float, default=0.35)
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="")
    a = ap.parse_args()
    cams = json.load(open(a.cameras))["cameras"]
    L = json.load(open(a.layout))
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    m = np.load(a.mesh)
    pn = [str(s) for s in m["part_names"]]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(m["vertices"].astype(np.float32)), o3d.core.Tensor(m["triangles"].astype(np.uint32)))
    out = {"notes": []}
    # ---- downlights
    a.floor_id = pn.index("floor")
    dl, st = downlights(cams, scene, m["part"], pn.index("ceiling"), a)
    S = json.load(open(a.spec))
    fx = np.array([o["box"]["center"] for o in S["objects"] if o["class"] == "ceiling_fixture" and o.get("box")])
    for d in dl:
        dd = np.linalg.norm(fx[:, :2] - np.array(d["xyz"][:2]), axis=1)
        d["nearest_lidar_fixture_m"] = float(dd.min())
        d["nearest_lidar_fixture_z"] = float(fx[np.argmin(dd), 2])
    zc = float(np.median([d["xyz"][2] for d in dl])) if dl else None
    out["lights"] = {"downlights": {"points": [d["xyz"] for d in dl], "detail": dl, "detect": st, "radius": 0.06,
                                    "intensity": 20000.0, "color": [1.0, 0.95, 0.88],
                                    "note": "positions: photo blobs cast on the v1 ceiling; intensity: start value, "
                                            "set by the appearance loop"}}
    # ---- coves round the coffers
    cof, lev = coffers(L)
    segs = []
    zl = lev["low"]
    for c in cof:
        (a0, a1), (b0, b1) = c["a"], c["b"]
        for (pa, pb), (qa, qb) in (((a0, b0), (a1, b0)), ((a1, b0), (a1, b1)), ((a1, b1), (a0, b1)), ((a0, b1), (a0, b0))):
            p = pa * e1 + pb * e2
            q = qa * e1 + qb * e2
            segs.append([float(p[0]), float(p[1]), float(q[0]), float(q[1]), float(zl)])
    out["lights"]["coves"] = {"segments": segs, "coffers": cof, "height": 0.12, "intensity": 3000.0,
                              "color": [0.92, 0.96, 1.0],
                              "note": "coffers = connected high cells of the v1 ceiling height field (lidar); the photos "
                                      "show a lit cove band round each coffer; intensity set by the appearance loop"}
    # ---- curtain hems from SfM points
    pts = np.load(a.points)
    X = pts["xyz"] if "xyz" in pts.files else pts[pts.files[0]]
    pa, pb, pz = X[:, :2] @ e1, X[:, :2] @ e2, X[:, 2]
    out["curtains"] = {}
    T = np.array(S["frames"]["T_floor_from_map"])
    P = np.asarray(o3d.io.read_point_cloud(a.pcd).points) @ T[:3, :3].T + T[:3, 3]
    la, lb, lz = P[:, :2] @ e1, P[:, :2] @ e2, P[:, 2]
    for c in L["curtains"]:
        bs, off = np.array(c["b_samples"]), np.array(c["offset_from_wall"])
        sheet_a = c["wall_axis_value"] + c["into_room_sign_a"] * np.interp(pb, bs, off)
        near = (np.abs(pa - sheet_a) < 0.25) & (pb > bs[0] + 0.3) & (pb < bs[-1] - 0.3) & (pz < 3.0)
        rec = {"lidar_hem_above_floor": c["bottom_above_local_floor"], "sfm_points_near_sheet": int(near.sum())}
        if near.sum() > 30:
            rec["sfm_hem_p2"] = float(np.percentile(pz[near], 2))
            rec["sfm_hem_p5"] = float(np.percentile(pz[near], 5))
        # valance: lidar points in front of the curtain line, above 5 m
        sheet_l = c["wall_axis_value"] + c["into_room_sign_a"] * np.interp(lb, bs, off)
        inf = c["into_room_sign_a"] * (la - sheet_l)
        vm = (inf > -0.3) & (inf < 0.6) & (lz > 5.0) & (lz < lev["low"] - 0.05) & (lb > bs[0]) & (lb < bs[-1])
        if vm.sum() > 100:
            # lower edge per 10 cm of b: 5th percentile of z; swag = periodic dips of that edge
            bins = np.arange(bs[0], bs[-1], 0.1)
            lo = np.array([np.percentile(lz[vm & (lb >= x) & (lb < x + 0.1)], 5) if np.sum(vm & (lb >= x) & (lb < x + 0.1)) > 5
                           else np.nan for x in bins])
            good = np.isfinite(lo)
            if good.sum() > 20:
                y = np.interp(bins, bins[good], lo[good])
                y = y - y.mean()
                f = np.fft.rfftfreq(len(y), 0.1)
                spec = np.abs(np.fft.rfft(y))
                band = (f > 1 / 3.0) & (f < 1 / 0.8)
                per = float(1 / f[band][np.argmax(spec[band])]) if band.any() else 1.5
                rec["valance"] = {"z_bottom": float(np.percentile(lo[good], 10)), "swag_m":
                                  float(np.percentile(lo[good], 90) - np.percentile(lo[good], 10)),
                                  "period_m": per, "extra_offset": 0.08, "n_lidar_points": int(vm.sum())}
        out["curtains"][c["side"]] = rec
    # ---- doors from the baked wall colour
    if a.bake:
        out["doors"] = doors_from_bake(a.bake, L, e1, e2)
    json.dump(out, open(a.out, "w"), indent=1)
    print("downlights", len(dl), st, "| cove segments", len(segs), "| curtains",
          {k: {kk: v.get(kk) for kk in ("lidar_hem_above_floor", "sfm_hem_p2", "valance")} for k, v in out["curtains"].items()})
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 11))
        cm = (lz > 5.8)
        ax.scatter(la[cm][::5], lb[cm][::5], s=0.1, c="0.75", rasterized=True)
        for c in cof:
            (a0, a1), (b0, b1) = c["a"], c["b"]
            ax.plot([a0, a1, a1, a0, a0], [b0, b0, b1, b1, b0], "c-", lw=1)
        fa, fb = fx[:, :2] @ e1, fx[:, :2] @ e2
        ax.scatter(fa, fb, s=12, facecolors="none", edgecolors="b", label="lidar ceiling fixtures (scene_spec)")
        if dl:
            D = np.array([d["xyz"] for d in dl])
            ax.scatter(D[:, :2] @ e1, D[:, :2] @ e2, s=14, c="r", marker="x", label="downlights from the photos")
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize=8)
        ax.set_title("ceiling: pcd > 5.8 m (grey), coffers = cove lights (cyan), room frame (a, b)")
        plt.tight_layout()
        plt.savefig(a.fig, dpi=80)


def doors_from_bake(bake, L, e1, e2):
    """Runs of wood-coloured texels in the 0.10-0.45 m band of every wall (wall atlas of the bake)."""
    t = np.load(os.path.join(bake, "texels", "wall_painted.npz"))
    b = np.load(os.path.join(bake, "baked", "wall_painted_texels.npz"))
    pos, seen, rgb = t["pos"], b["seen"], b["rgb_srgb"].astype(np.float32)
    E = L["outline"]["edges"]
    a_, b_ = pos[:, :2] @ e1, pos[:, :2] @ e2
    band = (pos[:, 2] > 0.10) & (pos[:, 2] < 0.45) & seen
    out = []
    for i, e in enumerate(E):
        if e["kind"] != "wall":
            continue
        on = np.abs((b_ if e["axis"] == "b" else a_) - e["fitted"]) < 0.08
        u = (a_ if e["axis"] == "b" else b_)
        s = band & on
        if s.sum() < 50:
            continue
        uu = u[s]
        cc = rgb[s]
        # wood: red clearly above blue (r - b > 0.12 in sRGB 0-1) and not bright white
        wood = (cc[:, 0] - cc[:, 2] > 0.12) & (cc.mean(1) < 0.75)
        bins = np.arange(uu.min(), uu.max() + 0.05, 0.05)
        hw = np.histogram(uu[wood], bins)[0]
        ha = np.histogram(uu, bins)[0]
        frac = np.where(ha > 3, hw / np.maximum(ha, 1), np.nan)
        isw = np.nan_to_num(frac, nan=0) > 0.6
        lab, n = ndimage.label(isw)
        for k in range(1, n + 1):
            jj = np.nonzero(lab == k)[0]
            u0, u1 = bins[jj.min()], bins[jj.max() + 1]
            if u1 - u0 >= 0.7:
                out.append({"edge": i, "side": e["side"], "u_range": [float(u0), float(u1)], "width_m": float(u1 - u0),
                            "height": 2.1, "height_note": "assumed (B1 door candidates use 2.1 m)",
                            "wood_frac": float(np.nanmean(frac[jj]))})
    return out


if __name__ == "__main__":
    main()
