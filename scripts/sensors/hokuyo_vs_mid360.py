#!/usr/bin/env python3
"""Hokuyo pose relative to the Mid-360 from the two sensors' data at rest. ESTIMATE.

At every rest segment (GT speed < 0.03 m/s for >= ``--min-rest`` s, >= 2 stored Mid-360 frames) the stored
Mid-360 frames are stacked in the livox_frame (the car does not move) and the Hokuyo scans of the
same interval are put into the livox_frame with a hypothesised laser pose
(x, y fixed at the TF value (-0.03, 0); z, pitch, roll, yaw searched). The score of a hypothesis is the
mean truncated (0.10 m) distance from the Hokuyo returns (0.3-8 m) to the nearest Mid-360 point.
Grid search, then the best z with the floor height from the direct floor fit gives the Hokuyo height.

Output: ``hokuyo_vs_mid360.json`` and ``hokuyo_vs_mid360.csv`` (best per segment) in ``--out``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import gt_kinematics, load_gt, runs_list  # noqa: E402

TRUNC = 0.10


def score(tree, pts_l, xyz0, rot):
    P = pts_l @ rot.T + xyz0
    d, _ = tree.query(P, distance_upper_bound=TRUNC)
    return float(np.mean(np.minimum(d, TRUNC)))


def job(a):
    seq, run, ext, grid, args_min_rest = a
    D = np.load(os.path.join(ext, "runs", f"{run}.npz"))
    fidx, nn = D["sub_frame_idx"], D["sub_n"]
    xyz = D["sub_xyz"]; th = D["mid_t_header"]
    st, sr = D["scan_t_header"], D["scan_ranges"]
    meta = json.loads(str(D["scan_meta_json"]))
    ang = meta["angle_min"] + np.arange(meta["n_ranges"]) * meta["angle_increment"]
    offs = np.r_[0, np.cumsum(nn)]
    g = load_gt(seq, run)
    kin = gt_kinematics(g)
    rest = kin["speed"] < 0.03
    # rest intervals in GT time
    segs, i = [], 0
    while i < len(rest):
        if rest[i]:
            j = i
            while j + 1 < len(rest) and rest[j + 1]:
                j += 1
            if kin["t"][j] - kin["t"][i] >= args_min_rest:
                segs.append((kin["t"][i] + 0.2, kin["t"][j] - 0.2))
            i = j + 1
        else:
            i += 1
    out = []
    for (t0, t1) in segs:
        ks = [k for k in range(len(fidx)) if t0 <= th[fidx[k]] and th[fidx[k]] + 0.1 <= t1]
        if len(ks) < 2:
            continue
        M = np.concatenate([xyz[offs[k]:offs[k + 1]] for k in ks]).astype(np.float64)
        M = M[np.any(M != 0, axis=1)]
        tree = cKDTree(M)
        sc = np.flatnonzero((st >= t0) & (st + 0.025 <= t1))
        if len(sc) < 20:
            continue
        r = np.median(sr[sc], axis=0)          # median over the scans at rest
        ok = (r > 0.3) & (r < 8.0)
        pts = np.c_[r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok]), np.zeros(ok.sum())]
        best = None
        for z in grid["z"]:
            for p in grid["pitch"]:
                for rl in grid["roll"]:
                    for yw in grid["yaw"]:
                        R = Rot.from_euler("ZYX", [yw, p, rl], degrees=True).as_matrix()
                        s = score(tree, pts, np.array([-0.03, 0.0, z]), R)
                        if best is None or s < best[0]:
                            best = (s, z, p, rl, yw)
        # profile over z at the best angles
        prof = []
        for z in grid["z"]:
            R = Rot.from_euler("ZYX", [best[4], best[2], best[3]], degrees=True).as_matrix()
            prof.append(score(tree, pts, np.array([-0.03, 0.0, z]), R))
        out.append({"run": run, "t0": t0, "t1": t1, "n_mid_frames": len(ks), "n_scans": len(sc),
                    "n_beams": int(ok.sum()), "score": best[0], "z": best[1], "pitch_deg": best[2],
                    "roll_deg": best[3], "yaw_deg": best[4], "z_profile": prof})
    print(run, [(round(o["z"], 3), o["pitch_deg"], o["roll_deg"], o["yaw_deg"], round(o["score"], 4)) for o in out],
          flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--min-rest", type=float, default=1.4, help="shortest rest interval [s]")
    args = ap.parse_args()
    grid = {"z": np.round(np.arange(-0.20, 0.001, 0.01), 3), "pitch": np.arange(-3.0, 3.01, 1.0),
            "roll": np.arange(-2.0, 2.01, 1.0), "yaw": np.arange(-2.0, 2.01, 1.0)}
    runs = [r for r in runs_list() if not args.runs or r[1] in args.runs]
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for o in ex.map(job, [(s, r, args.extract, grid, args.min_rest) for s, r in runs]):
            rows += o
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "z_profile"} for r in rows])
    df.to_csv(os.path.join(args.out, "hokuyo_vs_mid360.csv"), index=False, float_format="%.4f")
    prof = np.array([r["z_profile"] for r in rows])
    summ = {"grid": {k: v.tolist() for k, v in grid.items()}, "segments": len(rows),
            "z_best_median": float(df.z.median()), "z_best_p25_p75": np.percentile(df.z, [25, 75]).tolist(),
            "pitch_best_median": float(df.pitch_deg.median()), "roll_best_median": float(df.roll_deg.median()),
            "yaw_best_median": float(df.yaw_deg.median()),
            "z_profile_mean_over_segments": prof.mean(0).tolist() if len(prof) else [],
            "z_of_min_mean_profile": float(grid["z"][np.argmin(prof.mean(0))]) if len(prof) else None,
            "note": "z = Hokuyo origin height in the livox_frame [m] (TF chain: -0.098)"}
    with open(os.path.join(args.out, "hokuyo_vs_mid360.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
