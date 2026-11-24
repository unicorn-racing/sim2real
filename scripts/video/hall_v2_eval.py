"""Photo vs render, region by region (LPIPS, SSIM, Lab dE2000), and the photo-vs-photo floor, for the hall video.

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/video/hall_v2_eval.py labels \
        --cameras <cameras_F.json> --mesh <hall_v2_flat_raycast.npz> --names <names.txt> --out <eval>/labels \
        [--size 360 640] [--dense <colmap>/undist] [--transient <masks>/transient_undist]
    ... score --labels <eval>/labels --render <renders dir> --names <names.txt> --out <score.json> \
        [--gains <project_report.json>] [--exposure fit|<value>] [--fit-names <names.txt>]
    ... floor --labels <eval>/labels --cameras <cameras_F.json> --names <names.txt> --out <floor.json> [--gap 15]

``labels``: per view at the render size, by open3d ray casting of the hall mesh from the frame's pose: the region
image (0 none, 1 floor, 2 walls (wall, pilaster, door, screen), 3 curtains (curtain, valance), 4 ceiling (ceiling,
fixture), 5 objects (object, object_leg, stage)), the mesh depth, and the "keep" mask: not transient
(people, chairs, desks: ``frame_masks.py`` run on the undistorted frames) and not an occluder (COLMAP dense depth
of the photo more than 10 % + 0.10 m in front of the mesh: the duct track, bags; things that are in the hall on
2026-11-23 but not in the model). Also the exposure-normalised photo at the render size (``photo_<stem>.npy``,
linear, divided by the frame's gain from the bake if ``--gains``).

``score``: render (``<stem>.npy`` linear HdrColor) x exposure k vs the photo, both to sRGB; k = ``fit`` (median of
photo/render luminance over the kept floor+wall pixels of ``--fit-names``, log domain), or a number. LPIPS
(AlexNet, spatial map), SSIM (grey, 7 px window, full map) and CIEDE2000 per pixel, averaged per region over kept
pixels, then per region mean over views (also median). ``all`` = every kept labelled pixel.

``floor``: the same metrics between two photos of the same place: frame i and the next selected frame j at
least ``--gap`` video frames later (0.5 s), j warped into i through the mesh depth of i (pixels hidden in j or
outside j are dropped), both exposure-normalised. This is the best a perfect model could score with these poses,
this mesh and view-dependent light (gloss, reflections), the "photo-vs-photo floor" of plan 5.2 B8.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

REGIONS = {1: "floor", 2: "walls", 3: "curtains", 4: "ceiling", 5: "objects"}
PART2REG = {"floor": 1, "wall": 2, "pilaster": 2, "door": 2, "screen": 2, "panel": 2, "curtain": 3, "valance": 3,
            "ceiling": 4, "fixture": 4, "object": 5, "object_leg": 5, "stage": 5}


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def read_names(p):
    return [l.strip() for l in open(p) if l.strip()]


def stem(n):
    return os.path.splitext(os.path.basename(n))[0]


def rays(K, T, W0, H0, W, H):
    sx, sy = W / W0, H / H0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u / sx - K[0, 2]) / K[0, 0], (v / sy - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    zfac = 1.0 / np.linalg.norm(d, axis=1)                  # ray length per unit depth
    d = d * zfac[:, None]
    dw = d @ T[:3, :3].T
    o = np.broadcast_to(T[:3, 3], dw.shape)
    return np.concatenate([o, dw], 1).astype(np.float32), zfac.reshape(H, W)


def cmd_labels(a):
    import open3d as o3d
    cams = {c["name"]: c for c in json.load(open(a.cameras))["cameras"]}
    m = np.load(a.mesh)
    pn = [str(s) for s in m["part_names"]]
    reg_of_part = np.array([PART2REG.get(p, 0) for p in pn], np.uint8)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(m["vertices"].astype(np.float32)), o3d.core.Tensor(m["triangles"].astype(np.uint32)))
    tri_reg = reg_of_part[m["part"]]
    W, H = a.size
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    for n in read_names(a.names):
        c = cams[n]
        K, T = np.array(c["K"]), np.array(c["T_F_cam"])
        r, zfac = rays(K, T, c["width"], c["height"], W, H)
        res = sc.cast_rays(o3d.core.Tensor(r))
        t = res["t_hit"].numpy().reshape(H, W)
        pid = res["primitive_ids"].numpy().reshape(H, W)
        ok = np.isfinite(t)
        reg = np.zeros((H, W), np.uint8)
        reg[ok] = tri_reg[pid[ok]]
        depth = np.where(ok, t * zfac, np.nan).astype(np.float32)            # z depth
        keep = np.ones((H, W), bool)
        occl_share = trans_share = 0.0
        if a.transient:
            tp = os.path.join(a.transient, os.path.splitext(n)[0] + ".png")
            if os.path.exists(tp):
                tm = np.asarray(Image.open(tp).convert("L").resize((W, H), Image.NEAREST)) > 127
                keep &= ~tm
                trans_share = float(tm.mean())
        if a.dense:
            dp = os.path.join(a.dense, "stereo", "depth_maps", n + ".photometric.bin")
            if not os.path.exists(dp):
                dp = os.path.join(a.dense, "stereo", "depth_maps", n + ".geometric.bin")
            if os.path.exists(dp):
                D = read_colmap_array(dp)
                Dr = np.asarray(Image.fromarray(D).resize((W, H), Image.NEAREST))
                occ = (Dr > 0) & ok & (Dr < depth * 0.9 - 0.10)
                from scipy import ndimage
                occ = ndimage.binary_opening(occ, iterations=1)
                occ = ndimage.binary_dilation(occ, iterations=3)
                keep &= ~occ
                occl_share = float(occ.mean())
        os.makedirs(os.path.join(a.out, "exclude"), exist_ok=True)
        Image.fromarray(np.where(keep, 0, 255).astype(np.uint8)).save(os.path.join(a.out, "exclude", stem(n) + ".png"))
        img = np.asarray(Image.open(c["image"]).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 255.0
        np.savez_compressed(os.path.join(a.out, stem(n) + ".npz"), region=reg, depth=depth, keep=keep,
                            photo_srgb=(img * 255 + 0.5).astype(np.uint8))
        rep[n] = {"transient_share": trans_share, "occluder_share": occl_share,
                  "region_share": {REGIONS[k]: float((reg == k).mean()) for k in REGIONS}}
    json.dump({"size": [W, H], "views": rep}, open(os.path.join(a.out, "labels.json"), "w"), indent=1)
    print("labels", len(rep))


def read_colmap_array(path):
    with open(path, "rb") as f:
        hdr = b""
        amp = 0
        while amp < 3:
            ch = f.read(1)
            hdr += ch
            if ch == b"&":
                amp += 1
        w, h, c = (int(x) for x in hdr.decode().strip("&").split("&"))
        arr = np.fromfile(f, np.float32)
    return arr[: c * h * w].reshape(c, h, w)[0]           # COLMAP Mat: slice-major, then row-major


class Metrics:
    def __init__(self, device=None):
        import lpips
        import torch
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(self.dev).eval()

    def maps(self, a_srgb, b_srgb):
        from skimage.color import deltaE_ciede2000, rgb2lab
        from skimage.metrics import structural_similarity
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(a_srgb.transpose(2, 0, 1)[None] * 2 - 1).float().to(self.dev)
            y = t.from_numpy(b_srgb.transpose(2, 0, 1)[None] * 2 - 1).float().to(self.dev)
            lp = self.lp(x, y)[0, 0].cpu().numpy()
        ga = a_srgb @ np.array([0.299, 0.587, 0.114])
        gb = b_srgb @ np.array([0.299, 0.587, 0.114])
        _, ss = structural_similarity(ga, gb, data_range=1.0, win_size=7, full=True)
        de = deltaE_ciede2000(rgb2lab(a_srgb), rgb2lab(b_srgb))
        return {"lpips": lp, "ssim": ss, "dE": de}


def region_stats(maps, reg, keep):
    out = {}
    for k, nm in list(REGIONS.items()) + [(None, "all")]:
        sel = keep & ((reg == k) if k is not None else (reg > 0))
        if sel.sum() < 200:
            continue
        out[nm] = {m: float(v[sel].mean()) for m, v in maps.items()}
        out[nm]["px"] = int(sel.sum())
    return out


def aggregate(per_view):
    agg = {}
    for nm in list(REGIONS.values()) + ["all"]:
        vals = [v[nm] for v in per_view.values() if nm in v]
        if not vals:
            continue
        agg[nm] = {m: float(np.mean([x[m] for x in vals])) for m in ("lpips", "ssim", "dE")}
        agg[nm].update({m + "_median": float(np.median([x[m] for x in vals])) for m in ("lpips", "ssim", "dE")})
        agg[nm]["views"] = len(vals)
    return agg


def photo_lin(lab, gain):
    return srgb_to_lin(lab["photo_srgb"].astype(np.float32) / 255.0) / gain


def cmd_score(a):
    names = read_names(a.names)
    gains = json.load(open(a.gains))["gains"] if a.gains else {}
    L = {n: np.load(os.path.join(a.labels, stem(n) + ".npz")) for n in names}
    R = {n: np.load(os.path.join(a.render, stem(n) + ".npy")).astype(np.float32) for n in names}
    if a.exposure == "fit":
        fit = read_names(a.fit_names) if a.fit_names else names
        ratios = []
        for n in fit:
            if n not in L:
                lab = np.load(os.path.join(a.labels, stem(n) + ".npz"))
                rr = np.load(os.path.join(a.render, stem(n) + ".npy")).astype(np.float32)
            else:
                lab, rr = L[n], R[n]
            ph = photo_lin(lab, gains.get(n, 1.0))
            sel = lab["keep"] & np.isin(lab["region"], [1, 2])
            yl = ph @ np.array([0.2126, 0.7152, 0.0722])
            yr = rr @ np.array([0.2126, 0.7152, 0.0722])
            s = sel & (yr > 1e-4) & (yl > 1e-3) & (yl < 0.95)
            ratios.append(np.log(yl[s] / yr[s]))
        k = float(np.exp(np.median(np.concatenate(ratios))))
    else:
        k = float(a.exposure)
    M = Metrics()
    per = {}
    for n in names:
        lab = L[n]
        ph = lin_to_srgb(photo_lin(lab, gains.get(n, 1.0)))
        rd = lin_to_srgb(R[n] * k)
        per[n] = region_stats(M.maps(ph, rd), lab["region"], lab["keep"])
    out = {"exposure_k": k, "render": os.path.abspath(a.render), "n_views": len(names), "aggregate": aggregate(per),
           "per_view": per}
    json.dump(out, open(a.out, "w"), indent=1)
    print("k", k, json.dumps({r: {m: round(v[m], 4) for m in ("lpips", "ssim", "dE")} for r, v in out["aggregate"].items()}))


def cmd_floor(a):
    cams = {c["name"]: c for c in json.load(open(a.cameras))["cameras"]}
    names = read_names(a.names)
    allnames = sorted(cams, key=lambda n: int(stem(n).split("_")[-1]))
    idx = {n: int(stem(n).split("_")[-1]) for n in allnames}
    gains = json.load(open(a.gains))["gains"] if a.gains else {}
    M = Metrics()
    per, pairs = {}, {}
    for n in names:
        js = [m for m in allnames if idx[m] >= idx[n] + a.gap]
        if not js:
            js = [m for m in allnames[::-1] if idx[m] <= idx[n] - a.gap]
        if not js:
            continue
        j = js[0]
        li = np.load(os.path.join(a.labels, stem(n) + ".npz"))
        H, W = li["region"].shape
        ci, cj = cams[n], cams[j]
        Ki, Ti = np.array(ci["K"]), np.array(ci["T_F_cam"])
        Kj, Tj = np.array(cj["K"]), np.array(cj["T_F_cam"])
        sx, sy = W / ci["width"], H / ci["height"]
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        z = li["depth"]
        X = np.stack([(u / sx - Ki[0, 2]) / Ki[0, 0] * z, (v / sy - Ki[1, 2]) / Ki[1, 1] * z, z], -1)
        Xw = X @ Ti[:3, :3].T + Ti[:3, 3]
        Xj = (Xw - Tj[:3, 3]) @ Tj[:3, :3]
        uj = Kj[0, 0] * Xj[..., 0] / Xj[..., 2] + Kj[0, 2]
        vj = Kj[1, 1] * Xj[..., 1] / Xj[..., 2] + Kj[1, 2]
        ok = np.isfinite(z) & (Xj[..., 2] > 0.1) & (uj > 1) & (uj < cj["width"] - 2) & (vj > 1) & (vj < cj["height"] - 2)
        # visibility in j: the mesh depth of j at the projected pixel must match
        lj_path = os.path.join(a.labels, stem(j) + ".npz")
        if os.path.exists(lj_path):
            lj = np.load(lj_path)
            sxj, syj = lj["depth"].shape[1] / cj["width"], lj["depth"].shape[0] / cj["height"]
            pu = np.clip((uj * sxj).astype(int), 0, lj["depth"].shape[1] - 1)
            pv = np.clip((vj * syj).astype(int), 0, lj["depth"].shape[0] - 1)
            dj = lj["depth"][pv, pu]
            ok &= np.abs(dj - Xj[..., 2]) < 0.05 + 0.03 * Xj[..., 2]
            ok &= lj["keep"][pv, pu]
        imj = np.asarray(Image.open(cj["image"]).convert("RGB"), np.float32) / 255.0
        x0 = np.clip(np.floor(uj - 0.5).astype(int), 0, cj["width"] - 2)
        y0 = np.clip(np.floor(vj - 0.5).astype(int), 0, cj["height"] - 2)
        fx = np.clip(uj - 0.5 - x0, 0, 1)[..., None]
        fy = np.clip(vj - 0.5 - y0, 0, 1)[..., None]
        wj = (imj[y0, x0] * (1 - fx) * (1 - fy) + imj[y0, x0 + 1] * fx * (1 - fy) + imj[y0 + 1, x0] * (1 - fx) * fy
              + imj[y0 + 1, x0 + 1] * fx * fy)
        pj = lin_to_srgb(srgb_to_lin(wj) / gains.get(j, 1.0))
        pi = lin_to_srgb(photo_lin(li, gains.get(n, 1.0)))
        keep = li["keep"] & ok
        pj = np.where(ok[..., None], pj, pi)
        per[n] = region_stats(M.maps(pi, pj), li["region"], keep)
        pairs[n] = {"other": j, "gap_frames": idx[j] - idx[n], "overlap": float(keep.mean()),
                    "baseline_m": float(np.linalg.norm(Ti[:3, 3] - Tj[:3, 3]))}
    out = {"gap": a.gap, "aggregate": aggregate(per), "per_view": per, "pairs": pairs}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({r: {m: round(v[m], 4) for m in ("lpips", "ssim", "dE")} for r, v in out["aggregate"].items()}))
    print("baseline median m", np.median([p["baseline_m"] for p in pairs.values()]))


def cmd_log(a):
    """Append one iteration (what changed, params, the score aggregate) to a jsonl log and print the table so far."""
    sc = json.load(open(a.score))
    rec = {"iter": a.iter, "change": a.change, "params": json.load(open(a.params)) if a.params else None,
           "usd": a.usd, "exposure_k": sc["exposure_k"], "n_views": sc["n_views"], "aggregate": sc["aggregate"]}
    with open(a.log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    rows = [json.loads(l) for l in open(a.log) if l.strip()]
    print("| iter | change | LPIPS all | SSIM all | dE all | LPIPS floor | walls | curtains | ceiling | objects |")
    for r in rows:
        g = r["aggregate"]
        print(f"| {r['iter']} | {r['change']} | {g['all']['lpips']:.4f} | {g['all']['ssim']:.4f} | {g['all']['dE']:.2f} | "
              + " | ".join(f"{g[k]['lpips']:.4f}" if k in g else "-" for k in ("floor", "walls", "curtains", "ceiling", "objects")) + " |")


def cmd_split(a):
    """Blocks of --block consecutive registered frames; every --every-th block is held out (final score only)."""
    cams = json.load(open(a.cameras))["cameras"]
    names = sorted((c["name"] for c in cams), key=lambda n: int(stem(n).split("_")[-1]))
    blocks = [names[i:i + a.block] for i in range(0, len(names), a.block)]
    hold = [n for k, b in enumerate(blocks) if k % a.every == a.every // 2 for n in b]
    train = [n for n in names if n not in set(hold)]
    tune = train[::a.tune_every]
    os.makedirs(a.out, exist_ok=True)
    for nm, lst in (("all", names), ("train", train), ("holdout", hold), ("tune", tune)):
        open(os.path.join(a.out, f"names_{nm}.txt"), "w").write("\n".join(lst) + "\n")
    print({"all": len(names), "train": len(train), "holdout": len(hold), "tune": len(tune)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("log")
    p.add_argument("--score", required=True)
    p.add_argument("--iter", required=True)
    p.add_argument("--change", required=True)
    p.add_argument("--params", default=None)
    p.add_argument("--usd", default=None)
    p.add_argument("--log", required=True)
    p = sp.add_parser("split")
    p.add_argument("--cameras", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--tune-every", type=int, default=3)
    p = sp.add_parser("labels")
    p.add_argument("--cameras", required=True)
    p.add_argument("--mesh", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, nargs=2, default=[360, 640])
    p.add_argument("--dense", default=None)
    p.add_argument("--transient", default=None)
    p = sp.add_parser("score")
    p.add_argument("--labels", required=True)
    p.add_argument("--render", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gains", default=None)
    p.add_argument("--exposure", default="fit")
    p.add_argument("--fit-names", default=None)
    p = sp.add_parser("floor")
    p.add_argument("--labels", required=True)
    p.add_argument("--cameras", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gains", default=None)
    p.add_argument("--gap", type=int, default=15)
    a = ap.parse_args()
    {"log": cmd_log, "split": cmd_split, "labels": cmd_labels, "score": cmd_score, "floor": cmd_floor}[a.cmd](a)


if __name__ == "__main__":
    main()
