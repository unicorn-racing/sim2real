"""Camera path of the hall video in the hall top view, and map-aligned vs mesh-aligned poses (= hall v1's error).

    ~/miniforge3/envs/rsim/bin/python scripts/video/hall_v2_align_report.py \
        --pcd-align <align_pcd> --mesh-align <align_mesh> --layout <hall_v1_layout.json> --spec <scene_spec.json> \
        --colmap <colmap_report.json> --frames <frames.json> --out <dir> [--gains <project_report.json>]

Both alignment folders are ``align_to_map.py`` outputs (``alignment.json``, ``cameras_F.json``). The pose
difference per frame (centre distance, rotation angle) between the pcd alignment (the lidar map = the real hall)
and the mesh alignment (hall v1) measures how far the hall v1 mesh is from the real hall as the photos see it
(docs/video_pipeline.md 5). Figure ``camera_path.png``: pcd slice 0.1-2 m (grey), v1 outline, camera centres
coloured by time (pcd alignment) with view directions, mesh alignment in black; right: the pose difference along
the video and the camera height; the brightness / exposure along the video when ``--gains`` is given.
Writes ``align_report.json``.
"""
import argparse
import json
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_metrics import compare, rot_err_deg, summary  # noqa: E402


def load(d):
    cams = json.load(open(os.path.join(d, "cameras_F.json")))["cameras"]
    return {c["name"]: np.array(c["T_F_cam"]) for c in cams}, json.load(open(os.path.join(d, "alignment.json")))


def idx(n):
    return int(os.path.splitext(os.path.basename(n))[0].split("_")[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pcd-align", required=True)
    ap.add_argument("--mesh-align", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--pcd", default=os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd"))
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--gains", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Tp, Ap = load(a.pcd_align)
    Tm, Am = load(a.mesh_align)
    names = sorted(set(Tp) & set(Tm), key=idx)
    P = np.stack([Tp[n] for n in names])
    M = np.stack([Tm[n] for n in names])
    cmp_ = compare(M, P)
    dpos = M[:, :3, 3] - P[:, :3, 3]
    rot = rot_err_deg(P[:, :3, :3], M[:, :3, :3])
    L = json.load(open(a.layout))
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    fr = json.load(open(a.frames))["inputs"][0]
    cr = json.load(open(a.colmap))
    fps = fr["info"]["fps"]
    t = np.array([idx(n) / fps for n in names])
    hgt = P[:, 2, 3]
    fwd = P[:, :3, 2]
    pitch = np.degrees(np.arcsin(np.clip(-fwd[:, 2], -1, 1)))          # + = looking down
    rep = {"frames_selected": fr["n_selected"], "registered_best_model": cr["best"]["registered"],
           "registration_rate": cr["best"]["ratio"], "models": [m["registered"] for m in cr["models"]],
           "mean_reproj_error_px": cr["best"]["mean_reproj_error_px"], "points": cr["best"]["points"],
           "cameras": cr["best"]["cameras"],
           "aligned_both": len(names),
           "pcd_alignment": {k: Ap[k] for k in ("result", "floor", "coarse") if k in Ap},
           "mesh_alignment": {k: Am[k] for k in ("result",) if k in Am},
           "mesh_vs_pcd_pose": cmp_,
           "mesh_minus_pcd_mean_cm": (dpos.mean(0) * 100).tolist(), "mesh_minus_pcd_std_cm": (dpos.std(0) * 100).tolist(),
           "camera_height_m": summary(hgt), "camera_pitch_deg_down": summary(pitch),
           "path_length_m": float(np.sum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))),
           "scale_ratio_mesh_over_pcd": Am["result"]["scale"] / Ap["result"]["scale"]}
    for k in ("cloud_to_target_m", "stats"):
        if k in Ap.get("result", {}):
            rep["pcd_alignment_" + k] = Ap["result"][k]
    json.dump(rep, open(os.path.join(a.out, "align_report.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = np.array(json.load(open(a.spec))["frames"]["T_floor_from_map"])
    X = np.asarray(o3d.io.read_point_cloud(a.pcd).voxel_down_sample(0.05).points) @ T[:3, :3].T + T[:3, 3]
    X = X[(X[:, 2] > 0.1) & (X[:, 2] < 2.0)]
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.03, 0.06, 0.5, 0.88])
    ax.scatter(X[:, 0], X[:, 1], s=0.15, c="0.7", rasterized=True)
    C = np.array(L["outline"]["corners_ab"])
    Cx = C[:, :1] * e1 + C[:, 1:] * e2
    ax.plot(*np.r_[Cx, Cx[:1]].T, "b-", lw=0.8, label="hall v1 outline")
    sc = ax.scatter(P[:, 0, 3], P[:, 1, 3], c=t, cmap="viridis", s=10, zorder=3, label="camera (pcd-aligned)")
    ax.plot(M[:, 0, 3], M[:, 1, 3], "k-", lw=0.5, zorder=2, label="camera (mesh-aligned)")
    for k in range(0, len(names), 6):
        f = fwd[k, :2] / max(np.linalg.norm(fwd[k, :2]), 1e-6)
        ax.arrow(P[k, 0, 3], P[k, 1, 3], 1.0 * f[0], 1.0 * f[1], width=0.02, head_width=0.18, color="tab:red",
                 alpha=0.6, zorder=4)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    plt.colorbar(sc, ax=ax, fraction=0.03, label="video time (s)")
    ax.set_title(f"IMG_0505: {len(names)} registered frames in F (pcd slice 0.1-2 m), red = view direction (every 6th)")
    ax.set_xlabel("x (m, F)")
    ax.set_ylabel("y (m, F)")
    ax2 = fig.add_axes([0.6, 0.55, 0.37, 0.38])
    ax2.plot(t, np.linalg.norm(dpos, axis=1) * 100, ".-", ms=3, label="|centre mesh - pcd| (cm)")
    ax2.plot(t, dpos[:, 2] * 100, ".", ms=3, label="dz (cm)")
    ax2.plot(t, rot * 10, ".", ms=3, label="rotation x10 (deg)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_title("mesh-aligned vs pcd-aligned pose (= hall v1 vs lidar map, as the photos see it)")
    ax3 = fig.add_axes([0.6, 0.08, 0.37, 0.36])
    ax3.plot(t, hgt, ".-", ms=3, label="camera height (m)")
    ax3.plot(t, pitch / 45.0, ".", ms=3, label="pitch down / 45 deg")
    if a.gains and os.path.exists(a.gains):
        g = json.load(open(a.gains))["gains"]
        gt = np.array([g.get(n, np.nan) for n in names])
        ax3.plot(t, np.log2(gt), ".", ms=3, label="exposure gain (EV, bake)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.set_xlabel("video time (s)")
    fig.savefig(os.path.join(a.out, "camera_path.png"), dpi=80)
    print(json.dumps({k: rep[k] for k in ("registered_best_model", "registration_rate", "mean_reproj_error_px",
                                          "mesh_vs_pcd_pose", "camera_height_m")}, indent=0))


if __name__ == "__main__":
    main()
