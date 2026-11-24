"""Figure for the synthetic test: estimated vs true camera path (hall top view), pose error per frame, and a
baked-texture crop next to the source texture.

    rsim/bin/python scripts/video/plot_synthetic.py --synth <synth> --work <work> --eval <eval>/synthetic_eval.json \
        --out <results>/fig_synthetic.png
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_texture as stx  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4"
PCD = os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd")
SPEC = s2r_paths.results("2026-11-23-scene", "scene_spec.json")


def best_crop(seen_img, h, w):
    s = ndimage.uniform_filter(seen_img.astype(np.float32), (h, w), mode="constant")
    k = np.argmax(s)
    cy, cx = np.unravel_index(k, s.shape)
    y0, x0 = max(0, cy - h // 2), max(0, cx - w // 2)
    return y0, x0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True, help="folder with gt_paths.json")
    ap.add_argument("--work", required=True, help="folder with bake/, align_pcd/, align_mesh/")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--group", default="wall_painted")
    ap.add_argument("--crop", type=int, nargs=2, default=[90, 150], help="texels (rows, cols)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt = json.load(open(os.path.join(args.synth, "gt_paths.json")))
    ev = json.load(open(args.eval))
    T = np.array(json.load(open(SPEC))["frames"]["T_floor_from_map"])
    pc = o3d.io.read_point_cloud(PCD).voxel_down_sample(0.1)
    P = np.asarray(pc.points) @ T[:3, :3].T + T[:3, 3]
    P = P[(P[:, 2] > 0.3) & (P[:, 2] < 2.0)]

    fig = plt.figure(figsize=(13, 8.4), dpi=110)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], hspace=0.22, wspace=0.18)
    ax = fig.add_subplot(gs[0, :2])
    ax.scatter(P[:, 0], P[:, 1], s=0.15, c="#b5b4ae", lw=0, rasterized=True)
    est = {c["name"]: np.array(c["T_F_cam"]) for c in
           json.load(open(os.path.join(args.work, "align_pcd", "cameras_F.json")))["cameras"]}
    errs = {}
    for clip, col, lab in (("car", BLUE, "car height 0.25 m"), ("stand", ORANGE, "standing 1.5 m")):
        G = np.array(gt["paths"][clip])
        ax.plot(G[:, 0, 3], G[:, 1, 3], color=INK2, lw=1.0, zorder=2)
        names = sorted(n for n in est if n.startswith(clip + "/"))
        k = np.array([int(n.split("_")[-1][:-4]) for n in names])
        E = np.array([est[n] for n in names])
        ax.scatter(E[:, 0, 3], E[:, 1, 3], s=10, color=col, zorder=3, label=f"{lab}: estimated ({len(names)} frames)",
                   edgecolors="white", linewidths=0.4)
        for i in range(0, len(E), 6):        # viewing direction
            d = E[i, :3, 2]
            ax.annotate("", xy=E[i, :2, 3] + 0.9 * d[:2], xytext=E[i, :2, 3],
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        errs[clip] = (k, np.linalg.norm(E[:, :3, 3] - G[k, :3, 3], axis=1) * 100)
    ax.plot([], [], color=INK2, lw=1.0, label="true path (both clips)")
    ax.set_aspect("equal")
    ax.set_xlabel("x in F (m)", color=INK2)
    ax.set_ylabel("y in F (m)", color=INK2)
    m = ev["map_pcd"]
    fig.suptitle("Video pipeline on a synthetic phone video through hall v1 (ground truth known)", x=0.125, y=0.955,
                 ha="left", fontsize=12, color=INK)
    ax.set_title(f"top view: camera path after alignment to the lidar map\n"
                 f"median error {m['trans_cm']['median']:.1f} cm, {m['rot_deg']['median']:.2f} deg, scale "
                 f"{m['scale_error_pct']:+.2f} % (to the mesh: {ev['map_mesh']['trans_cm']['median']:.1f} cm)",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlim(P[:, 0].min() - 0.5, P[:, 0].max() + 0.5)
    ax.set_ylim(P[:, 1].min() - 0.5, P[:, 1].max() + 0.5)

    ax2 = fig.add_subplot(gs[0, 2])
    for clip, col in (("car", BLUE), ("stand", ORANGE)):
        k, e = errs[clip]
        ax2.plot(k, e, color=col, lw=2, label=clip)
    ax2.set_xlabel("frame of the clip", color=INK2)
    ax2.set_ylabel("camera position error (cm)", color=INK2)
    ax2.set_ylim(0, None)
    ax2.grid(color=GRID, lw=0.6)
    ax2.set_title("position error per frame, aligned to the pcd\n(aligned to the mesh: 0.3 cm median)", fontsize=9.5,
                  color=INK, loc="left")
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.tick_params(colors=INK2, labelsize=8)
    for s in ax2.spines.values():
        s.set_color(GRID)

    # texture crop: same atlas window, truth vs baked (mesh-aligned and pcd-aligned poses)
    B = os.path.join(args.work, "bake")
    tx = np.load(os.path.join(B, "texels", f"{args.group}.npz"))
    res, pix, pos = int(tx["res"]), tx["pix"], tx["pos"]
    bm = np.load(os.path.join(B, "baked_mesh", f"{args.group}_texels.npz"))
    seen = np.zeros(res * res, bool)
    seen[pix[bm["seen"] & (pos[:, 2] < 2.0)]] = True       # a crop the car camera sees (below 2 m)
    seen = seen.reshape(res, res)
    h, w = args.crop
    y0, x0 = best_crop(seen, h, w)
    truth = np.zeros((res * res, 3), np.float32)
    inwin = ((pix // res >= y0) & (pix // res < y0 + h) & (pix % res >= x0) & (pix % res < x0 + w))
    truth[pix[inwin]] = stx.linear_to_srgb(stx.truth_rgb(pos[inwin]))
    has = np.zeros(res * res, bool)
    has[pix[inwin]] = True
    truth = truth.reshape(res, res, 3)[y0:y0 + h, x0:x0 + w]
    has = has.reshape(res, res)[y0:y0 + h, x0:x0 + w]
    if (~has).any():                       # atlas gaps between islands: nearest texel, as in the baked PNGs
        _, (iy, ix) = ndimage.distance_transform_edt(~has, return_indices=True)
        truth = truth[iy, ix]
    tex = ev.get("texture", {})
    panels = [("source (procedural truth)", truth, None)]
    for sub, lab in (("baked_mesh", "baked, poses aligned to mesh"), ("baked_pcd", "baked, poses aligned to pcd")):
        im = np.flipud(np.asarray(Image.open(os.path.join(B, sub, f"{args.group}.png")), np.float32) / 255)
        ps = tex.get(sub, {}).get("all", {}).get("psnr_db")
        panels.append((lab + (f"\nPSNR all texels {ps:.1f} dB" if ps else ""), im[y0:y0 + h, x0:x0 + w], None))
    cz = (pix[inwin] // res - y0, pix[inwin] % res - x0)
    zmid = np.median(pos[inwin, 2])
    for i, (lab, im, _) in enumerate(panels):
        a = fig.add_subplot(gs[1, i])
        a.imshow(np.flipud(np.clip(im, 0, 1)), interpolation="nearest")
        a.set_title(lab, fontsize=9.5, color=INK, loc="left")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_color(GRID)
    fig.text(0.125, 0.06, f"Crop: {args.group} atlas, {w} x {h} texels of 2 cm ({w * 0.02:.1f} x {h * 0.02:.1f} m), "
             f"mean height {zmid:.1f} m (atlas islands meet inside the crop). Bake with the true poses: PSNR "
             f"{tex.get('baked_gt', {}).get('all', {}).get('psnr_db', float('nan')):.1f} dB (limit set by video "
             "compression,\nnoise and resampling). The pcd-aligned poses sit 4.2 cm low (the lidar floor under the path vs "
             "the flat mesh floor, which is the synthetic world): that shift costs ~6 dB.", fontsize=8.5, color=INK2)
    fig.savefig(args.out, dpi=110, bbox_inches="tight", facecolor="#fcfcfb")
    print(args.out, Image.open(args.out).size, os.path.getsize(args.out))


if __name__ == "__main__":
    main()
