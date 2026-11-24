"""Albedo from the baked radiance: divide every texel by the irradiance of the estimated hall lights (B7 start).

    ~/miniforge3/envs/rsim/bin/python scripts/video/delight_texels.py --bake <bake> --layout <hall_v2_layout.json> \
        [--baked baked] [--out baked_albedo] [--ambient 0.35] [--cove-ratio 0.15] [--sub 3] [--target-wall 0.70]

The bake (``project_texels.py``) gives per texel the colour the camera saw (radiance, exposure-normalised).
With the light model of ``v2.lights`` (downlight discs pointing down, cove strips facing up into the coffers) the
direct irradiance at a texel is E_d = sum_l I_l cos(theta_texel) cos(theta_light) / d^2 x visible (open3d occlusion
rays, on every ``--sub``-th texel of each atlas row/column, nearest-neighbour in 3D for the rest), cove strips as
points every 0.5 m with intensity ``--cove-ratio`` x a downlight per point. Indirect light is one constant:
E = E_d + ambient x median(E_d over the floor). Albedo = radiance / E, scaled so the median of the wall group is
``--target-wall`` (linear), clipped to [0.02, 0.95]. Writes ``<bake>/<out>/<group>.png`` (sRGB, the same atlas
layout as the bake) and ``delight_report.json`` (E statistics per group, scale). Only the ratio of the light groups
and the ambient share matter here; the absolute light intensity is set by the exposure fit of the render loop.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_texture import linear_to_srgb, srgb_to_linear  # noqa: E402


def light_points(L, cove_ratio, cove_step=0.5):
    LV = L["v2"]["lights"]
    pts, nrm, w = [], [], []
    for p in LV.get("downlights", {}).get("points", []):
        pts.append([p[0], p[1], p[2] - 0.02])
        nrm.append([0, 0, -1.0])
        w.append(1.0)
    for x0, y0, x1, y1, zc in LV.get("coves", {}).get("segments", []):
        n = max(1, int(np.hypot(x1 - x0, y1 - y0) / cove_step))
        for t in (np.arange(n) + 0.5) / n:
            pts.append([x0 + t * (x1 - x0), y0 + t * (y1 - y0), zc + 0.03])
            nrm.append([0, 0, 1.0])
            w.append(cove_ratio)
    return np.array(pts), np.array(nrm), np.array(w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bake", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--baked", default="baked")
    ap.add_argument("--out", default="baked_albedo")
    ap.add_argument("--ambient", type=float, default=0.35)
    ap.add_argument("--cove-ratio", type=float, default=0.15)
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--target-wall", type=float, default=0.70)
    a = ap.parse_args()
    t0 = time.time()
    L = json.load(open(a.layout))
    lp, ln, lw = light_points(L, a.cove_ratio)
    m = np.load(os.path.join(a.bake, "texels", "mesh_tris.npz"))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(m["vertices"].astype(np.float32)), o3d.core.Tensor(m["triangles"].astype(np.uint32)))
    groups = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(a.bake, "texels", "*.npz"))
                    if not f.endswith("mesh_tris.npz"))
    E_all, rep = {}, {"lights": int(len(lp)), "downlights": int((lw == 1).sum()), "cove_points": int((lw < 1).sum()),
                      "ambient": a.ambient, "cove_ratio": a.cove_ratio, "groups": {}}
    for g in groups:
        T = np.load(os.path.join(a.bake, "texels", f"{g}.npz"))
        bp = os.path.join(a.bake, a.baked, f"{g}_texels.npz")
        if not os.path.exists(bp):
            continue
        res = int(T["res"])
        pix = T["pix"]
        iy, ix = pix // res, pix % res
        sub = (iy % a.sub == 0) & (ix % a.sub == 0)
        pos, nrm = T["pos"].astype(np.float64), T["nrm"].astype(np.float64)
        ps, ns = pos[sub], nrm[sub]
        E = np.zeros(len(ps))
        for k in range(len(lp)):
            d = lp[k] - ps
            dist = np.linalg.norm(d, axis=1)
            u = d / dist[:, None]
            ct = np.abs(np.einsum("ij,ij->i", ns, u))              # two-sided surfaces
            cl = np.clip(-(u @ ln[k]), 0, None)                     # Lambertian emitter facing ln
            c = ct * cl / dist ** 2 * lw[k]
            act = c > 1e-6
            if not act.any():
                continue
            o = ps[act] + ns[act] * np.sign(np.einsum("ij,ij->i", ns[act], u[act]))[:, None] * 0.01
            rays = np.concatenate([o, u[act]], 1).astype(np.float32)
            th = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            vis = th >= dist[act] - 0.05
            E[np.nonzero(act)[0][vis]] += c[act][vis]
        tree = cKDTree(ps)
        _, nn = tree.query(pos, k=1)
        E_all[g] = (E[nn], T, bp)
        rep["groups"][g] = {"texels": int(len(pos)), "E_direct_median": float(np.median(E))}
        print(f"{g}: {len(ps)} sample texels, E median {np.median(E):.3g}, {time.time() - t0:.0f} s", flush=True)
    floorE = np.median(E_all["floor_glossy"][0]) if "floor_glossy" in E_all else np.median(np.concatenate([v[0] for v in E_all.values()]))
    amb = a.ambient * floorE
    os.makedirs(os.path.join(a.bake, a.out), exist_ok=True)
    alb = {}
    for g, (E, T, bp) in E_all.items():
        B = np.load(bp)
        rad = srgb_to_linear(B["rgb_srgb"].astype(np.float32))
        alb[g] = (rad / (E + amb)[:, None], B["seen"])
    wall = alb.get("wall_painted")
    ref = np.median(wall[0][wall[1]].mean(1)) if wall is not None else np.median(np.concatenate([v[0][v[1]].mean(1) for v in alb.values()]))
    scale = a.target_wall / ref
    rep["scale"] = float(scale)
    rep["ambient_abs"] = float(amb)
    for g, (A, seen) in alb.items():
        E, T, bp = E_all[g]
        res = int(T["res"])
        pix = T["pix"]
        A = np.clip(A * scale, 0.02, 0.95)
        img = np.zeros((res * res, 3), np.float32)
        msk = np.zeros(res * res, bool)
        img[pix[seen]] = linear_to_srgb(A[seen])
        msk[pix[seen]] = True
        img = img.reshape(res, res, 3)
        msk = msk.reshape(res, res)
        isl = np.zeros(res * res, bool)
        isl[pix] = True
        isl = isl.reshape(res, res)
        todo = isl & ~msk
        if msk.any():
            for sig in (3, 12, 48):
                if not todo.any():
                    break
                wgt = ndimage.gaussian_filter(msk.astype(np.float32), sig)
                num = np.stack([ndimage.gaussian_filter(img[..., k] * msk, sig) for k in range(3)], -1)
                ok = todo & (wgt > 0.05)
                img[ok] = num[ok] / wgt[ok][:, None]
                todo &= ~ok
            img[todo] = img[msk].mean(0)
            _, (iy, ix) = ndimage.distance_transform_edt(~isl, return_indices=True)
            img = img[iy, ix]
        Image.fromarray((np.flipud(img) * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.bake, a.out, f"{g}.png"))
        rep["groups"][g]["albedo_median_lin"] = float(np.median(A[seen].mean(1))) if seen.any() else None
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(os.path.join(a.bake, a.out, "delight_report.json"), "w"), indent=1)
    print(json.dumps({g: v.get("albedo_median_lin") for g, v in rep["groups"].items()}), "scale", scale)


if __name__ == "__main__":
    main()
