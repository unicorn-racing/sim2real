"""Score the video pipeline on the synthetic hall video (ground truth known).

    rsim/bin/python scripts/video/eval_synthetic.py --gt <synth>/gt_paths.json --colmap <work>/colmap \
        --align <work>/align_pcd [--align-mesh <work>/align_mesh] [--bake <work>/bake] --out <results>/synthetic

Poses: images are ``<clip>/<clip>_<frame>.jpg``; frame k of a clip is GT pose k of ``gt_paths.json``.
- "map": the poses that ``align_to_map.py`` put into F, against the GT in F (what the bake uses).
- "oracle": the COLMAP poses after the best similarity fit to the GT camera centres (Umeyama): the
  accuracy of SfM alone; its scale is the true scale of the COLMAP model, so the map alignment's scale error is
  s_map / s_oracle - 1.
Texture (``--bake``): each baked texel is compared with the procedural truth colour at the texel's 3D
position (``synth_texture.truth_rgb``), only for texels seen by at least one frame; PSNR in sRGB 8-bit units,
per material group and for texels below 2 m.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io  # noqa: E402
import pose_metrics as pm  # noqa: E402


def gt_lookup(gt, names):
    out = []
    for n in names:
        clip, base = n.split("/")
        k = int(os.path.splitext(base)[0].split("_")[-1])
        out.append(np.array(gt["paths"][clip][k]))
    return np.array(out)


def pose_eval(gt, colmap_dir, align_dir):
    cams, ims, _ = colmap_io.read_model(os.path.join(colmap_dir, "undist", "sparse_txt"))
    names = sorted(ims)
    T_col = np.array([ims[n]["T_w_c"] for n in names])
    T_gt = gt_lookup(gt, names)
    res = {"n_images": len(names)}
    s_o, R_o, t_o = pm.umeyama(T_col[:, :3, 3], T_gt[:, :3, 3])
    T_or = pm.sim3_apply(s_o, R_o, t_o, T_col)
    res["oracle"] = pm.compare(T_or, T_gt)
    res["oracle"]["scale"] = float(s_o)
    clips = sorted({n.split("/")[0] for n in names})
    for c in clips:
        sel = [i for i, n in enumerate(names) if n.startswith(c + "/")]
        res["oracle"][c] = pm.compare(T_or[sel], T_gt[sel])
    if align_dir:
        for key, d in align_dir.items():
            A = json.load(open(os.path.join(d, "alignment.json")))
            camF = {c["name"]: np.array(c["T_F_cam"]) for c in json.load(open(os.path.join(d, "cameras_F.json")))["cameras"]}
            T_map = np.array([camF[n] for n in names])
            r = pm.compare(T_map, T_gt)
            r["scale"] = A["result"]["scale"]
            r["scale_error_pct"] = 100 * (A["result"]["scale"] / s_o - 1)
            r["cloud_to_target_m"] = A["result"]["cloud_to_target_m"]
            for c in clips:
                sel = [i for i, n in enumerate(names) if n.startswith(c + "/")]
                r[c] = pm.compare(T_map[sel], T_gt[sel])
            res[f"map_{key}"] = r
    K = {k: colmap_io.K_of(c).tolist() for k, c in cams.items()}
    res["intrinsics_undistorted"] = K
    res["true_K"] = gt["K"]
    return res, names, T_gt


def texture_eval(bake_dir, sub="baked"):
    import synth_texture as stx
    out = {}
    tot_se, tot_n, low_se, low_n = 0.0, 0, 0.0, 0
    for f in sorted(f for f in glob.glob(os.path.join(bake_dir, "texels", "*.npz")) if not f.endswith("mesh_tris.npz")):
        g = os.path.splitext(os.path.basename(f))[0]
        d = np.load(f)
        pos = d["pos"]
        b = np.load(os.path.join(bake_dir, sub, f"{g}_texels.npz"))
        seen = b["seen"]
        if seen.sum() == 0:
            out[g] = {"texels": int(len(pos)), "seen_frac": 0.0}
            continue
        est = b["rgb_srgb"][seen].astype(np.float64)               # 0..1 sRGB
        tru = stx.linear_to_srgb(stx.truth_rgb(pos[seen])).astype(np.float64)
        se = ((est - tru) * 255) ** 2
        mse = se.mean()
        low = pos[seen, 2] < 2.0
        out[g] = {"texels": int(len(pos)), "seen_frac": float(seen.mean()),
                  "psnr_db": float(10 * np.log10(255 ** 2 / mse)),
                  "mae_8bit": float(np.abs(est - tru).mean() * 255),
                  "psnr_below_2m_db": float(10 * np.log10(255 ** 2 / se[low].mean())) if low.any() else None,
                  "mean_bias_8bit": ((est - tru).mean(0) * 255).tolist()}
        tot_se += se.sum()
        tot_n += se.size
        low_se += se[low].sum()
        low_n += se[low].size
    out["all"] = {"psnr_db": float(10 * np.log10(255 ** 2 / (tot_se / max(tot_n, 1)))),
                  "psnr_below_2m_db": float(10 * np.log10(255 ** 2 / (low_se / max(low_n, 1))))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--align", nargs="*", default=[], help="key=dir of align_to_map outputs, e.g. pcd=... mesh=...")
    ap.add_argument("--bake", default=None)
    ap.add_argument("--baked", nargs="*", default=["baked"], help="sub-folders of --bake to score")
    ap.add_argument("--write-gt-cameras", default=None,
                    help="write a cameras_F.json with the GT poses and K for the extracted frames (reference bake)")
    ap.add_argument("--frames", default=None, help="extracted frames folder (for --write-gt-cameras)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gt = json.load(open(args.gt))
    al = dict(a.split("=", 1) for a in args.align)
    res, names, T_gt = pose_eval(gt, args.colmap, al)
    if args.write_gt_cameras:
        cams = [{"name": n, "image": os.path.join(args.frames, n), "K": gt["K"], "width": gt["width"],
                 "height": gt["height"], "T_F_cam": T.tolist()} for n, T in zip(names, T_gt)]
        json.dump({"frame": "F", "convention": "OpenCV camera, T_F_cam camera -> F (ground truth)", "cameras": cams},
                  open(args.write_gt_cameras, "w"), indent=1)
    if args.bake:
        res["texture"] = {sub: texture_eval(args.bake, sub) for sub in args.baked}
    json.dump(res, open(os.path.join(args.out, "synthetic_eval.json"), "w"), indent=1)
    for k in ["oracle"] + [f"map_{a}" for a in al]:
        r = res[k]
        print(f"{k}: trans median {r['trans_cm']['median']:.1f} cm p90 {r['trans_cm']['p90']:.1f} max "
              f"{r['trans_cm']['max']:.1f}; rot median {r['rot_deg']['median']:.2f} deg p90 {r['rot_deg']['p90']:.2f}"
              + (f"; scale err {r['scale_error_pct']:+.2f} %" if "scale_error_pct" in r else ""))
    for sub, tex in res.get("texture", {}).items():
        for g, v in tex.items():
            print(sub, g, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v.items() if k != "mean_bias_8bit"})


if __name__ == "__main__":
    main()
