"""Compare COLMAP poses of real iPhone frames with the phone's own ARKit poses (after a similarity fit).

    rsim/bin/python scripts/video/eval_arkit.py --frames <work>/frames --colmap <work>/colmap \
        --session ~/Dataset/iphone/2026-11-17_190215/iphone/<uuid> --out <results>/iphone

ARKit ``camera_to_world`` (frames.jsonl, row-major) uses the ARKit camera (x right, y up, looking along -z, in the
stored image orientation); OpenCV camera = ARKit camera x diag(1, -1, -1). ARKit is visual-inertial odometry,
metric and gravity-aligned but not ground truth (it drifts); the numbers are the agreement of two estimates.
Reported: Umeyama similarity (COLMAP -> ARKit) scale, camera-centre residual (cm), rotation residual (deg),
relative motion over 1 s windows (translation % and rotation deg), and COLMAP vs ARKit intrinsics.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io  # noqa: E402
import pose_metrics as pm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="text model (default: the largest model of colmap_report.json)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fr = json.load(open(os.path.join(args.frames, "frames.json")))
    src = {}
    for inp in fr["inputs"]:
        for k, v in inp["sources"].items():
            src[f"{inp['name']}/{k}"] = v
    ark = {}
    for line in open(os.path.join(args.session, "frames.jsonl")):
        j = json.loads(line)
        ark[j["frame_id"]] = j
    model = args.model or json.load(open(os.path.join(args.colmap, "colmap_report.json")))["models"][0]["txt"]
    cams, ims, (xyz, _, err, tl, _) = colmap_io.read_model(model)
    names = sorted(ims)
    fid = [os.path.basename(os.path.dirname(src[n])) for n in names]
    T_col = np.array([ims[n]["T_w_c"] for n in names])
    T_ar = []
    ts = []
    Ks = []
    for f in fid:
        T = np.array(ark[f]["camera_to_world"])
        T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        T_ar.append(T)
        ts.append(ark[f]["timestamp_s"])
        Ks.append(np.array(ark[f]["camera_intrinsics_rgb"]))
    T_ar, ts = np.array(T_ar), np.array(ts)
    s, R, t = pm.umeyama(T_col[:, :3, 3], T_ar[:, :3, 3])
    T_fit = pm.sim3_apply(s, R, t, T_col)
    res = {"n_frames_in": len(src), "n_registered": len(names), "scale_colmap_to_arkit": float(s),
           "after_sim3": pm.compare(T_fit, T_ar)}
    # relative motion over ~1 s
    tr_err, rot_err, lens = [], [], []
    for i in range(len(names)):
        j = np.searchsorted(ts, ts[i] + 1.0)
        if j >= len(names):
            break
        A = np.linalg.inv(T_ar[i]) @ T_ar[j]
        B = np.linalg.inv(T_fit[i]) @ T_fit[j]
        d = np.linalg.norm(A[:3, 3])
        if d < 0.2:
            continue
        lens.append(d)
        tr_err.append(np.linalg.norm(A[:3, 3] - B[:3, 3]) / d * 100)
        rot_err.append(pm.rot_err_deg(A[None, :3, :3], B[None, :3, :3])[0])
    res["relative_1s"] = {"n": len(lens), "mean_length_m": float(np.mean(lens)) if lens else None,
                          "trans_pct": pm.summary(tr_err) if lens else None, "rot_deg": pm.summary(rot_err) if lens else None}
    c = list(cams.values())[0]
    Kc = colmap_io.K_of(c)
    Ka = np.median(np.array(Ks), 0)
    res["intrinsics"] = {"colmap_model": c["model"], "colmap_params": c["params"].tolist(),
                         "arkit_K_median": Ka.tolist(),
                         "focal_diff_pct": float(100 * ((Kc[0, 0] + Kc[1, 1]) / (Ka[0, 0] + Ka[1, 1]) - 1)),
                         "pp_diff_px": (Kc[:2, 2] - Ka[:2, 2]).tolist()}
    res["colmap"] = json.load(open(os.path.join(args.colmap, "colmap_report.json")))["best"]
    res["path_length_arkit_m"] = float(np.linalg.norm(np.diff(T_ar[:, :3, 3], axis=0), axis=1).sum())
    json.dump(res, open(os.path.join(args.out, "arkit_compare.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out, "arkit_vs_colmap_centres.npz"), arkit=T_ar[:, :3, 3],
                        colmap_fit=T_fit[:, :3, 3], names=np.array(names), ts=ts)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110, gridspec_kw={"width_ratios": [1.1, 1]})
    A, Cf = T_ar[:, :3, 3], T_fit[:, :3, 3]
    ax[0].plot(A[:, 0], A[:, 2], color="#52514e", lw=1.2, label="ARKit (phone VIO)")
    ax[0].scatter(Cf[:, 0], Cf[:, 2], s=9, color="#2a78d6", label="COLMAP after similarity fit", zorder=3)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("ARKit x (m)")
    ax[0].set_ylabel("ARKit z (m)")
    ax[0].legend(frameon=False, fontsize=8.5)
    ax[0].set_title(f"{len(names)} iPhone frames, {res['path_length_arkit_m']:.0f} m path (top view, y is up)",
                    fontsize=10, loc="left")
    e = np.linalg.norm(A - Cf, axis=1) * 100
    ax[1].plot(ts - ts[0], e, color="#2a78d6", lw=2)
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("camera centre difference (cm)")
    ax[1].set_ylim(0, None)
    ax[1].grid(color="#d9d8d4", lw=0.6)
    ax[1].set_title(f"median {np.median(e):.1f} cm, rotation median {res['after_sim3']['rot_deg']['median']:.2f} deg, "
                    f"model {list(cams.values())[0]['model']}", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "arkit_vs_colmap.png"), facecolor="#fcfcfb")
    a = res["after_sim3"]
    print(f"registered {len(names)}/{len(src)}; scale {s:.4f}; centres median {a['trans_cm']['median']:.1f} cm "
          f"p90 {a['trans_cm']['p90']:.1f} max {a['trans_cm']['max']:.1f}; rot median {a['rot_deg']['median']:.2f} deg; "
          f"1 s relative: {res['relative_1s']['trans_pct']['median']:.2f} % / {res['relative_1s']['rot_deg']['median']:.2f} deg; "
          f"focal diff {res['intrinsics']['focal_diff_pct']:+.2f} %")


if __name__ == "__main__":
    main()
