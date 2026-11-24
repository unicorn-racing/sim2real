"""Distance of the pcd points to hall meshes (start of B5: cloud -> mesh), by height band and by what the point is.

    ~/miniforge3/envs/rsim/bin/python scripts/scene/hall_cloud_distance.py --spec <scene_spec.json> \
        --mesh flat=<hall_v1_flat_raycast.npz> --mesh as-mapped=<hall_v1_mapped_raycast.npz> --out <cloud_distance.json>

Points: the kd_1111_v1 pcd in the floor frame F, without the floor reflections (z < -0.15 m). Distance = unsigned
distance to the nearest triangle (open3d RaycastingScene.compute_distance). Bands: floor (|z| < 0.12 m), 0.12-2 m,
2-6.3 m, above 6.3 m (ceiling). Only one direction (cloud -> mesh): parts the mesh has and the cloud has not
(the hidden wall behind the curtains, the closed doors) are not penalised.
"""
import argparse
import json
import os

import numpy as np
import open3d as o3d

PCD = os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd")
ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--mesh", action="append", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
T = np.array(json.load(open(args.spec))["frames"]["T_floor_from_map"])
P = np.asarray(o3d.io.read_point_cloud(PCD).points)
P = P @ T[:3, :3].T + T[:3, 3]
P = P[P[:, 2] > -0.15]
bands = {"floor_|z|<0.12": np.abs(P[:, 2]) < 0.12, "0.12-2m": (P[:, 2] >= 0.12) & (P[:, 2] < 2.0),
         "2-6.3m": (P[:, 2] >= 2.0) & (P[:, 2] < 6.3), "ceiling_>6.3m": P[:, 2] >= 6.3, "all": np.ones(len(P), bool)}
out = {"n_points": int(len(P)), "note": __doc__.split("\n\n")[1].strip(), "meshes": {}}
for m in args.mesh:
    name, path = m.split("=", 1)
    d = np.load(path)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(d["vertices"].astype(np.float32)), o3d.core.Tensor(d["triangles"].astype(np.uint32)))
    dist = sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    q = {}
    for b, msk in bands.items():
        x = dist[msk]
        q[b] = {"n": int(msk.sum()), "median_cm": float(np.median(x) * 100), "p95_cm": float(np.percentile(x, 95) * 100),
                "within_2cm": float((x < 0.02).mean()), "within_5cm": float((x < 0.05).mean()), "within_10cm": float((x < 0.10).mean())}
    out["meshes"][name] = {"path": path, "bands": q}
    print(name, json.dumps({b: (round(v["median_cm"], 1), round(v["p95_cm"], 1), round(v["within_5cm"], 3)) for b, v in q.items()}))
json.dump(out, open(args.out, "w"), indent=1)
