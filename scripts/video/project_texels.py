"""Project registered frames onto the hall atlas texels: best view per texel, exposure normalisation, blending.

    rsim/bin/python scripts/video/project_texels.py --bake <bake> --cameras <align>/cameras_F.json \
        [--topk 3] [--blend weighted|best] [--no-exposure] [--depth-scale 0.5]

Input: ``<bake>/texels/<group>.npz`` and ``mesh_tris.npz`` (``blender/bake_from_photos.py prepare``), the
undistorted frames and their poses in F (``align_to_map.py``: ``cameras_F.json``, PINHOLE K, OpenCV camera).

Per frame: a depth image of the hall mesh from the frame's pose (open3d ray casting at ``--depth-scale`` of the
frame size); every texel in front of the camera, inside the image, not occluded (texel distance <= ray depth
+ ``--occl-tol`` + 2 % of the distance), and seen at more than ``--min-cos`` from grazing is a candidate.
Score = cos(view angle) / distance (the texel's footprint in pixels) x a mild image-border falloff. The
``--topk`` best frames per texel are kept (colour bilinear, linear light).
Exposure: per-frame gains from all observations of a random texel subset (log luminance = texel + frame
gain, alternating robust means; mean gain 1), applied before blending (``--no-exposure`` to skip).
Blend: ``weighted`` (weights (score / best score)^8, mostly the best view, soft at seams) or ``best``.
Output ``<bake>/baked/<group>.png`` (sRGB; unseen texels = blurred seen neighbours (3/12/48 px) or the group mean,
atlas gaps = nearest texel for mip/seam safety),
``<group>_coverage.png`` (white = seen), ``<group>_texels.npz`` (seen, sRGB colour per texel, views, best
frame), ``project_report.json`` (coverage per group, gains, time).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_texture import linear_to_srgb, srgb_to_linear  # noqa: E402


def load_image(path):
    if path.lower().endswith(".png"):
        a = np.asarray(o3d.io.read_image(path))
        if a.dtype == np.uint16:                     # 16-bit PNG from extract_frames --hdr linear: linear light
            return a[..., :3].astype(np.float32) / 65535.0
        return srgb_to_linear(a[..., :3].astype(np.float32) / 255.0).astype(np.float32)
    return srgb_to_linear(np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0).astype(np.float32)


def bilinear(img, u, v):
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(u).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(v).astype(int), 0, H - 2)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def depth_image(scene, K, T_F_cam, W, H, scale):
    w, h = int(W * scale), int(H * scale)
    # COLMAP pixel convention: the centre of pixel i is at coordinate i + 0.5
    u, v = np.meshgrid((np.arange(w) + 0.5) / scale, (np.arange(h) + 0.5) / scale)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    dw = d @ T_F_cam[:3, :3].T
    o = np.broadcast_to(T_F_cam[:3, 3], dw.shape)
    rays = o3d.core.Tensor(np.concatenate([o, dw], 1).astype(np.float32))
    t = scene.cast_rays(rays)["t_hit"].numpy().reshape(h, w)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bake", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--blend", choices=["weighted", "best"], default="weighted")
    ap.add_argument("--no-exposure", action="store_true")
    ap.add_argument("--depth-scale", type=float, default=0.5)
    ap.add_argument("--occl-tol", type=float, default=0.05, help="m, plus 2 %% of the distance")
    ap.add_argument("--min-cos", type=float, default=0.15)
    ap.add_argument("--max-dist", type=float, default=25.0)
    ap.add_argument("--expo-samples", type=int, default=200000)
    ap.add_argument("--outdir", default="baked", help="sub-folder of --bake for the results")
    ap.add_argument("--names", default=None, help="text file: only these frames (cameras_F 'name'), e.g. no hold-out")
    ap.add_argument("--exclude-dir", default=None,
                    help="<dir>/<image stem>.png, 255 = do not use this pixel (people, things not in the mesh); any size")
    args = ap.parse_args()
    t0 = time.time()
    B = os.path.abspath(args.bake)
    groups = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(B, "texels", "*.npz"))
                    if not f.endswith("mesh_tris.npz"))
    G = {g: np.load(os.path.join(B, "texels", f"{g}.npz")) for g in groups}
    pos = np.concatenate([G[g]["pos"] for g in groups]).astype(np.float64)
    nrm = np.concatenate([G[g]["nrm"] for g in groups]).astype(np.float64)
    offs = np.cumsum([0] + [len(G[g]["pix"]) for g in groups])
    N = len(pos)
    m = np.load(os.path.join(B, "texels", "mesh_tris.npz"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(m["vertices"].astype(np.float32)), o3d.core.Tensor(m["triangles"].astype(np.uint32)))
    cams = json.load(open(args.cameras))["cameras"]
    if args.names:
        keep_names = set(l.strip() for l in open(args.names) if l.strip())
        cams = [c for c in cams if c["name"] in keep_names]
    K_ = args.topk
    best_s = np.zeros((N, K_), np.float32)
    best_c = np.zeros((N, K_, 3), np.float32)
    best_i = np.full((N, K_), -1, np.int32)
    nviews = np.zeros(N, np.int32)
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(N, min(N, args.expo_samples), replace=False))
    is_samp = np.zeros(N, bool)
    is_samp[samp] = True
    obs_c, obs_t, obs_l, obs_rg, obs_bg = [], [], [], [], []
    for ci, c in enumerate(cams):
        K = np.array(c["K"])
        T = np.array(c["T_F_cam"])
        W, H = c["width"], c["height"]
        img = load_image(c["image"])
        assert img.shape[1] == W and img.shape[0] == H, (img.shape, W, H)
        Rcw = T[:3, :3].T
        ctr = T[:3, 3]
        rel = pos - ctr
        dist = np.linalg.norm(rel, axis=1)
        xc = rel @ Rcw.T
        z = xc[:, 2]
        ok = (z > 0.05) & (dist < args.max_dist)
        idx = np.nonzero(ok)[0]
        u = K[0, 0] * xc[idx, 0] / z[idx] + K[0, 2]
        v = K[1, 1] * xc[idx, 1] / z[idx] + K[1, 2]
        ins = (u >= 0.5) & (u <= W - 0.5) & (v >= 0.5) & (v <= H - 0.5)
        idx, u, v = idx[ins], u[ins], v[ins]
        cosv = np.abs(np.einsum("ij,ij->i", nrm[idx], -rel[idx])) / dist[idx]
        k2 = cosv > args.min_cos
        idx, u, v, cosv = idx[k2], u[k2], v[k2], cosv[k2]
        D = depth_image(scene, K, T, W, H, args.depth_scale)
        du = np.clip(u * args.depth_scale - 0.5, 0, D.shape[1] - 1).round().astype(int)
        dv = np.clip(v * args.depth_scale - 0.5, 0, D.shape[0] - 1).round().astype(int)
        # min depth over a 3x3 neighbourhood would hide edges; use the pixel and accept a tolerance
        vis = dist[idx] <= D[dv, du] + args.occl_tol + 0.02 * dist[idx]
        idx, u, v, cosv = idx[vis], u[vis], v[vis], cosv[vis]
        if args.exclude_dir:
            ep = os.path.join(args.exclude_dir, os.path.splitext(os.path.basename(c["image"]))[0] + ".png")
            if os.path.exists(ep):
                ex = np.asarray(Image.open(ep).convert("L")) > 127
                eu = np.clip((u / W * ex.shape[1]).astype(int), 0, ex.shape[1] - 1)
                ev = np.clip((v / H * ex.shape[0]).astype(int), 0, ex.shape[0] - 1)
                ok_ = ~ex[ev, eu]
                idx, u, v, cosv = idx[ok_], u[ok_], v[ok_], cosv[ok_]
        r2 = ((u - W / 2) / (W / 2)) ** 2 + ((v - H / 2) / (H / 2)) ** 2
        score = (cosv / dist[idx] * np.clip(1.15 - 0.15 * r2 ** 2, 0.5, 1.0)).astype(np.float32)
        col = bilinear(img, u - 0.5, v - 0.5).astype(np.float32)
        nviews[idx] += 1
        sm = is_samp[idx]
        if sm.any():
            lum = col[sm] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            good = (lum > 1e-3) & (cosv[sm] > 0.3)
            obs_c.append(np.full(good.sum(), ci, np.int32))
            obs_t.append(idx[sm][good])
            obs_l.append(np.log(lum[good]))
            cg = np.maximum(col[sm][good], 1e-4)
            obs_rg.append(np.log(cg[:, 0] / cg[:, 1]))
            obs_bg.append(np.log(cg[:, 2] / cg[:, 1]))
        # top-K insert: replace the worst slot where the new score is higher, then keep slots sorted
        worst = np.argmin(best_s[idx], axis=1)
        better = score > best_s[idx, worst]
        ii, ww = idx[better], worst[better]
        best_s[ii, ww] = score[better]
        best_c[ii, ww] = col[better]
        best_i[ii, ww] = ci
        if ci % 25 == 0:
            print(f"frame {ci}/{len(cams)}: {len(idx)} texels visible, {time.time() - t0:.0f} s", flush=True)
    # exposure gains
    gains = np.ones(len(cams))
    rep = {"frames": len(cams), "texels": int(N)}
    if not args.no_exposure and obs_c:
        oc, ot, ol = np.concatenate(obs_c), np.concatenate(obs_t), np.concatenate(obs_l)
        tid, tinv = np.unique(ot, return_inverse=True)
        g = np.zeros(len(cams))
        w = np.ones(len(ol))
        for it in range(30):
            Lt = np.bincount(tinv, w * (ol - g[oc]), len(tid)) / np.maximum(np.bincount(tinv, w, len(tid)), 1e-9)
            r = ol - Lt[tinv]
            g = np.bincount(oc, w * r, len(cams)) / np.maximum(np.bincount(oc, w, len(cams)), 1e-9)
            seen_c = np.bincount(oc, minlength=len(cams)) > 0
            g[seen_c] -= g[seen_c].mean()
            res = ol - Lt[tinv] - g[oc]
            if it >= 5:                               # robust: down-weight > 2.5 MAD
                mad = np.median(np.abs(res)) * 1.4826 + 1e-6
                w = np.where(np.abs(res) < 2.5 * mad, 1.0, 0.0)
        gains = np.exp(g)
        rep["exposure"] = {"observations": int(len(ol)), "gain_min": float(gains.min()), "gain_max": float(gains.max()),
                           "residual_mad_log": float(np.median(np.abs(res)) * 1.4826)}
    rep["gains"] = {c["name"]: float(x) for c, x in zip(cams, gains)}
    if obs_c:
        # white balance drift (reported, not applied): per-frame offsets of log(R/G), log(B/G) over shared texels
        oc, ot = np.concatenate(obs_c), np.concatenate(obs_t)
        tid, tinv = np.unique(ot, return_inverse=True)
        wb = {}
        for key, ol in (("log_r_over_g", np.concatenate(obs_rg)), ("log_b_over_g", np.concatenate(obs_bg))):
            g = np.zeros(len(cams))
            for it in range(15):
                Lt = np.bincount(tinv, ol - g[oc], len(tid)) / np.maximum(np.bincount(tinv, minlength=len(tid)), 1)
                g = np.bincount(oc, ol - Lt[tinv], len(cams)) / np.maximum(np.bincount(oc, minlength=len(cams)), 1)
                g -= g[np.bincount(oc, minlength=len(cams)) > 0].mean()
            wb[key] = {c["name"]: float(x) for c, x in zip(cams, g)}
            wb[key + "_p5_p95"] = [float(np.percentile(g, 5)), float(np.percentile(g, 95))]
        rep["white_balance"] = wb
    seen = best_i[:, 0] >= 0
    gsel = np.where(best_i >= 0, gains[np.maximum(best_i, 0)], 1.0)
    cc = best_c / gsel[..., None]
    smax = best_s.max(1, keepdims=True)
    if args.blend == "best":
        wgt = (best_s == smax).astype(np.float32)
    else:
        wgt = np.where(best_i >= 0, (best_s / np.maximum(smax, 1e-12)) ** 8, 0.0)
    rgb_lin = (cc * wgt[..., None]).sum(1) / np.maximum(wgt.sum(1, keepdims=True), 1e-12)
    rgb = linear_to_srgb(rgb_lin).astype(np.float32)
    bestf = best_i[np.arange(N), np.argmax(best_s, 1)]
    os.makedirs(os.path.join(B, args.outdir), exist_ok=True)
    rep["groups"] = {}
    for gi, gname in enumerate(groups):
        sl = slice(offs[gi], offs[gi + 1])
        res_ = int(G[gname]["res"])
        pix = G[gname]["pix"]
        img = np.zeros((res_ * res_, 3), np.float32)
        msk = np.zeros(res_ * res_, bool)
        s_ = seen[sl]
        img[pix[s_]] = rgb[sl][s_]
        msk[pix[s_]] = True
        img = img.reshape(res_, res_, 3)
        msk = msk.reshape(res_, res_)
        # fill: unseen texels with a normalised Gaussian blur of the seen ones (wider where the hole is bigger,
        # the group mean last), then atlas gaps from the nearest texel (seam / mip safety). No smeared streaks.
        if msk.any():
            isl = np.zeros(res_ * res_, bool)
            isl[pix] = True
            isl = isl.reshape(res_, res_)
            todo = isl & ~msk
            mean = img[msk].mean(0)
            for sig in (3, 12, 48):
                if not todo.any():
                    break
                wgt = ndimage.gaussian_filter(msk.astype(np.float32), sig)
                num = np.stack([ndimage.gaussian_filter(img[..., k] * msk, sig) for k in range(3)], -1)
                ok = todo & (wgt > 0.05)
                img[ok] = num[ok] / wgt[ok][:, None]
                todo &= ~ok
            img[todo] = mean
            _, (iy, ix) = ndimage.distance_transform_edt(~isl, return_indices=True)
            img = img[iy, ix]
        Image.fromarray((np.flipud(img) * 255 + 0.5).astype(np.uint8)).save(os.path.join(B, args.outdir, f"{gname}.png"))
        cov = np.zeros(res_ * res_, np.uint8)
        cov[pix] = 80
        cov[pix[s_]] = 255
        Image.fromarray(np.flipud(cov.reshape(res_, res_))).save(os.path.join(B, args.outdir, f"{gname}_coverage.png"))
        np.savez_compressed(os.path.join(B, args.outdir, f"{gname}_texels.npz"), seen=s_, rgb_srgb=rgb[sl].astype(np.float16),
                            views=nviews[sl], best_frame=bestf[sl])
        rep["groups"][gname] = {"texels": int(s_.size), "seen_frac": float(s_.mean()),
                                "seen_below_2m_frac": float(s_[G[gname]["pos"][:, 2] < 2.0].mean())
                                if (G[gname]["pos"][:, 2] < 2.0).any() else None,
                                "median_views": float(np.median(nviews[sl][s_])) if s_.any() else 0}
        print(f"{gname}: seen {s_.mean():.1%}", flush=True)
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(os.path.join(B, args.outdir, "project_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
