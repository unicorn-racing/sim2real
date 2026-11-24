"""Hall v2 layout: hall v1 layout + parts fixed with the 2026-11-23 phone video and the lidar map.

    ~/miniforge3/envs/rsim/bin/python scripts/scene/hall_v2_layout.py --v1 <hall_v1_layout.json> \
        --spec <scene_spec.json> --out <hall_v2_layout.json> [--photo <photo_geometry.json>] [--fig <png>]

Everything of hall v1 is kept (outline, walls, curtains, pilasters, ceiling, floor) and a ``v2`` section is added;
``blender/b2_hall_v2.py`` reads both. The lidar map (``kd_1111_v1.pcd`` in F) stays the metric reference; the
photos decide *what* a thing is (stairs, cabinet, door, light) and give what the lidar cannot (positions of
lights, hem lines, door leaves, the screen state).

``v2.stage``: the low stage in front of the north wall. The photos show four risers (three steps + the stage edge)
along the front and the steps turning round its west end; the lidar gives the riser lines along b (density modes
of the points between tread levels) and the heights (tread levels). Replaces the four 0.8 m deep B1 boxes
(O293-O296) that stood for it in v1.

``v2.objects``: every other v1 object rebuilt from the lidar points inside its box (+ ``--margin``) as a stack of
prisms: height slices ``SLICES`` (one slice 0.10-0.30 m holds the 2D lidar height, ~0.2 m), in each slice the
occupied 4 cm cells, joined over one empty cell, one convex hull per connected component (from the points, not
the dilated cells, so nothing grows). Legs and gaps stay open where the lidar saw them open. The v1 box (3-97 %
extents of all heights) closed them, which put the v1 box face in front of the real surface at the 2D lidar
height (v1 object hits: median 26.8 cm, sim 18.8 cm short).

``--photo``: positions measured on the aligned video (``scripts/video/hall_v2_photo_geometry.py``): ceiling lights,
door leaves, curtain hems and valances, screen; copied into ``v2`` as they are.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import ConvexHull

SLICES = [0.0, 0.10, 0.30, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.30]
CELL = 0.04


def git_state(path):
    d = os.path.dirname(os.path.abspath(path))
    try:
        c = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", d, "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return c, dirty
    except Exception:
        return None, None


def load_pcd(spec, pcd):
    T = np.array(json.load(open(spec))["frames"]["T_floor_from_map"])
    P = np.asarray(o3d.io.read_point_cloud(pcd).points)
    return P @ T[:3, :3].T + T[:3, 3]


def stage_fit(a, b, z, a_range=(3.0, 12.6), b_win=(15.5, 17.4), n_risers=4):
    """Riser lines (b) and tread heights of the stairs in front of the stage from the pcd."""
    s = (a > a_range[0] + 0.8) & (a < a_range[1] - 0.8) & (b > b_win[0]) & (b < b_win[1]) & (z > -0.15) & (z < 0.8)
    aa, bb, zz = a[s], b[s], z[s]
    floor = float(np.median(zz[(bb < 15.7) & (zz < 0.05)])) if np.any((bb < 15.7) & (zz < 0.05)) else 0.0
    top_pts = zz[(bb > 16.95) & (bb < 17.4) & (zz > 0.35)]
    top = float(np.median(top_pts)) if len(top_pts) > 20 else 0.5
    rise = (top - floor) / n_risers
    risers = []
    for k in range(n_risers):
        z0, z1 = floor + k * rise, floor + (k + 1) * rise
        sel = (zz > z0 + 0.25 * rise) & (zz < z1 - 0.25 * rise)
        h, e = np.histogram(bb[sel], bins=np.arange(b_win[0], b_win[1], 0.02))
        hs = np.convolve(h, [1, 2, 3, 2, 1], "same")
        # the riser is the first strong density ridge (front-most) of this height band
        thr = 0.5 * hs.max()
        i = int(np.argmax(hs >= thr))
        j = i
        while j + 1 < len(hs) and hs[j + 1] >= hs[j]:
            j += 1
        risers.append(float(e[j] + 0.01))
    risers = np.maximum.accumulate(np.array(risers))
    return {"a_range": list(a_range), "floor_z_abs": floor, "top_z_abs": top, "rise_m": rise,
            "riser_b": [round(x, 3) for x in risers], "tread_depth_m": float(np.median(np.diff(risers))),
            "n_points": int(s.sum())}


def prism_slices(xy, z, zfl, slices=SLICES, cell=CELL, min_pts=3):
    """Prisms (polygon xy, z0, z1 above the local floor) for one object's points."""
    out = []
    zr = z - zfl
    for z0, z1 in zip(slices[:-1], slices[1:]):
        s = (zr >= max(z0, 0.03)) & (zr < z1)
        if s.sum() < min_pts:
            continue
        p = xy[s]
        lo = p.min(0) - cell
        ij = np.floor((p - lo) / cell).astype(int)
        occ = np.zeros(ij.max(0) + 2, bool)
        occ[ij[:, 0], ij[:, 1]] = True
        lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1), structure=np.ones((3, 3)))
        pl = lab[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            q = p[pl == k]
            if len(q) < min_pts:
                continue
            q2 = np.unique(np.round(q, 3), axis=0)
            poly = None
            if len(q2) >= 3:
                try:
                    h = ConvexHull(q2)
                    poly = q2[h.vertices]
                    if h.volume < 0.02 * 0.02:        # area (2D): degenerate sliver
                        poly = None
                except Exception:
                    poly = None
            if poly is None:                          # a thin line or a few points: a 3 cm thick strip around them
                c = q2.mean(0)
                d = q2 - c
                u = np.linalg.svd(d, full_matrices=False)[2][0] if len(q2) > 1 else np.array([1.0, 0.0])
                t = d @ u
                v = np.array([-u[1], u[0]])
                t0, t1 = min(t.min(), -0.015), max(t.max(), 0.015)
                poly = np.array([c + t0 * u - 0.015 * v, c + t1 * u - 0.015 * v, c + t1 * u + 0.015 * v,
                                 c + t0 * u + 0.015 * v])
            out.append({"z0": z0, "z1": min(z1, float(zr[s].max()) + 0.02) if z1 == slices[-1] else z1,
                        "poly": np.round(poly, 4).tolist(), "n": int(len(q))})
    return out


def room_yaw(L, da, db):
    """F yaw (deg) of the room-frame direction (da, db)."""
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    d = da * e1 + db * e2
    return float(np.degrees(np.arctan2(d[1], d[0])))


def facing_yaw(L, a, b):
    """Yaw of an asset whose local -y must point into the room from the nearest wall (local +x along the wall)."""
    C = np.array(L["outline"]["corners_ab"])
    d = {"west": a - C[:, 0].min(), "east": C[:, 0].max() - a, "south": b - C[:, 1].min(), "north": C[:, 1].max() - b}
    w = min(d, key=d.get)
    into = {"west": (1, 0), "east": (-1, 0), "south": (0, 1), "north": (0, -1)}[w]
    xdir = (-into[1], into[0])            # local +x such that local -y = into (x = y cross z, y = -into)
    return room_yaw(L, *xdir), w


def placements(L, O, objs_by_id, st):
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    out = []
    # stage: origin at (a0, first riser) on the floor, local x = +a, local -y = -b (into the room)
    out.append({"inst": "stage", "asset": "stage_steps", "params": {k: st[k] for k in ("a_range", "riser_b", "rise_m", "tread_depth_m",
                                                                                       "b_back", "west_steps")},
                "pos": (st["a_range"][0] * e1 + st["riser_b"][0] * e2).tolist() + [0.0], "yaw_deg": room_yaw(L, 1, 0),
                "lidar_ids": [k for k, v in O["objects"].items() if v == "stage"]})
    for g, spec in O["groups"].items():
        corners = []
        for i in spec["ids"]:
            o = objs_by_id[i]
            for pr in o["prisms"]:
                corners += pr["poly"]
        P = np.array(corners)
        a, b = P @ e1, P @ e2
        ca, cb = 0.5 * (a.min() + a.max()), 0.5 * (b.min() + b.max())
        yaw, wall = facing_yaw(L, ca, cb)
        c = ca * e1 + cb * e2
        out.append({"inst": g, "asset": g, "params": spec["params"], "pos": [float(c[0]), float(c[1]), 0.0], "yaw_deg": yaw,
                    "lidar_ids": spec["ids"], "lidar_extent_ab": [float(a.max() - a.min()), float(b.max() - b.min())], "wall": wall})
    k = 0
    for i, cls in O["objects"].items():
        if cls == "fire_extinguisher":
            o = objs_by_id[i]
            c = np.array(o["v1_box"]["center_xy"])
            yaw, wall = facing_yaw(L, c @ e1, c @ e2)
            out.append({"inst": f"extinguisher_{k}", "asset": "fire_extinguisher", "params": {}, "pos": [float(c[0]), float(c[1]), 0.0],
                        "yaw_deg": yaw, "lidar_ids": [i], "wall": wall})
            k += 1
    E = L["outline"]["edges"]
    for d in O["doors"]:
        e = E[d["edge"]]
        u0, u1 = d["u_range"]
        um = 0.5 * (u0 + u1)
        if e["axis"] == "b":
            a_, b_ = um, e["fitted"]
        else:
            a_, b_ = e["fitted"], um
        yaw, wall = facing_yaw(L, a_ + (0.3 if e["side"] == "west" else -0.3 if e["side"] == "east" else 0),
                               b_ + (0.3 if e["side"] == "south" else -0.3 if e["side"] == "north" else 0))
        c = a_ * e1 + b_ * e2
        out.append({"inst": d["id"], "asset": d["asset"], "params": {"width": round(abs(u1 - u0), 2), "height": O["door_height"]},
                    "pos": [float(c[0]), float(c[1]), 0.0], "yaw_deg": yaw, "lidar": d["lidar"], "wall": wall})
    cz = O["ceiling"]
    for j, r in enumerate(cz["rings"]):
        c = r["ab"][0] * e1 + r["ab"][1] * e2
        out.append({"inst": f"ring_{j}", "asset": "ring_fixture", "params": {"diameter": r["diameter"]},
                    "pos": [float(c[0]), float(c[1]), r["z"]], "yaw_deg": 0.0})
    for j, bt in enumerate(cz["battens"]):
        a0, a1 = bt["a"]
        c = 0.5 * (a0 + a1) * e1 + bt["b"] * e2
        out.append({"inst": f"batten_{j}", "asset": "light_batten", "params": {"length": round(a1 - a0, 2), "spots": bt["spots"]},
                    "pos": [float(c[0]), float(c[1]), bt["z"]], "yaw_deg": room_yaw(L, 1, 0)})
    pn = L.get("panel")
    if pn:
        a0, a1 = pn["a_range"]
        c = 0.5 * (a0 + a1) * e1 + (pn["b_face"]) * e2
        out.append({"inst": "screen_case", "asset": "screen_case", "params": {"length": round(a1 - a0 + 0.3, 2)},
                    "pos": [float(c[0]), float(c[1]), float(pn["z_range"][1])], "yaw_deg": room_yaw(L, 1, 0),
                    "note": "screen rolled up as in the video; the 11-11 lidar saw it down (1.92-4.30 m)"})
    return out


def blackbody_rgb(T):
    """Linear sRGB of a black body at T kelvin (CIE 1931 2-deg CMF, Wyman et al. 2013 fit), unnormalised."""
    lam = np.arange(380.0, 781.0, 5.0)
    def g(x, mu, s1, s2):
        return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)
    xb = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    yb = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    l = lam * 1e-9
    B = 1.0 / (l ** 5 * (np.exp(1.4388e-2 / (l * T)) - 1.0))
    XYZ = np.array([np.sum(B * xb), np.sum(B * yb), np.sum(B * zb)])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    return np.clip(M @ XYZ, 1e-9, None)


def lights(L, O):
    """Downlights and cove strips from the coffers of the v1 ceiling height field + the photo counts."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "video"))
    from hall_v2_photo_geometry import coffers
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    cof, lev = coffers(L)
    zl, zh = lev["low"], lev["high"]
    cz = O["ceiling"]
    dl, cv_side, cv_cen = [], [], []
    F = lambda a, b: (a * e1 + b * e2).tolist()   # noqa: E731
    side = [c for c in cof if c["cells"] < 100]
    cen = [c for c in cof if c["cells"] >= 100]
    for c in side:
        (a0, a1), (b0, b1) = c["a"], c["b"]
        bm = 0.5 * (b0 + b1)
        for t in (0.25, 0.75):
            dl.append(F(a0 + t * (a1 - a0), bm) + [zh])
    for c in cen:
        (a0, a1), (b0, b1) = c["a"], c["b"]
        for bb in np.linspace(b0 + 1.5, b1 - 1.5, 6):
            for aa in (a0 + 0.6, a1 - 0.6):
                dl.append(F(aa, bb) + [zh])
    sa = sorted(side, key=lambda c: (round(c["a"][0]), c["b"][0]))
    for c1, c2 in zip(sa[:-1], sa[1:]):
        if abs(c1["a"][0] - c2["a"][0]) < 0.1:
            dl.append(F(0.5 * (c1["a"][0] + c1["a"][1]), 0.5 * (c1["b"][1] + c2["b"][0])) + [zl])

    def edges(c, z):
        (a0, a1), (b0, b1) = c["a"], c["b"]
        P = [F(a0, b0), F(a1, b0), F(a1, b1), F(a0, b1)]
        return [[P[k][0], P[k][1], P[(k + 1) % 4][0], P[(k + 1) % 4][1], z] for k in range(4)]
    for c in side:
        cv_side += edges(c, zl)
    for c in cen:
        cv_cen += edges(c, zl)
    k = cz["cct_K"]
    wb = blackbody_rgb(k["downlight"])           # the camera is white-balanced to the lamps (phone auto WB)

    rel = cz.get("color_rel", {})

    def col(K, key=None):
        if key in rel:                           # measured on the frames (relative to the lamp-lit ceiling)
            return rel[key]
        c = blackbody_rgb(K) / wb
        return (c / c.max()).round(4).tolist()
    return {"downlights": {"points": dl, "radius": 0.06, "intensity": 30000.0, "cct_K_record": k["downlight"], "color": col(k["downlight"], "downlight")},
            "coves": {"segments": cv_side, "height": 0.12, "intensity": 1500.0, "cct_K_record": k["cove_side"], "color": col(k["cove_side"], "cove_side")},
            "coves_central": {"segments": cv_cen, "height": 0.12, "intensity": 1500.0, "cct_K_record": k["cove_central"],
                              "color": col(k["cove_central"], "cove_central")},
            "bounce": {"intensity": 20.0, "color": [1.0, 0.82, 0.62], "z": 0.05,
                       "note": "floor-bounce fill: one upward rect light over the floor (RTX real-time gives little indirect "
                               "light; without it the ceiling renders far darker than in the frames). Intensity from the "
                               "render loop (iterations.md)"},
            "white_balance_note": f"light colours are relative to a camera white-balanced at {k['downlight']} K (as the phone frames)",
            "counts": {"downlights": len(dl), "side_coffers": len(side), "central_coffers": len(cen),
                       "cove_segments": len(cv_side) + len(cv_cen)},
            "note": cz["downlights_note"] + " | " + cz["cct_note"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--pcd", default=os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd"))
    ap.add_argument("--photo", default=None)
    ap.add_argument("--objects", default=None, help="hall_v2_objects.json (video review: what every lidar object is)")
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="")
    args = ap.parse_args()
    L = json.load(open(args.v1))
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    P = load_pcd(args.spec, args.pcd)
    a, b, z = P[:, :2] @ e1, P[:, :2] @ e2, P[:, 2]
    fh = L["floor_heightfield"]
    FZ = np.array(fh["z"])

    def floor_raw(aa, bb):
        i = int(np.clip((aa - fh["a0"]) / fh["cell"], 0, FZ.shape[0] - 1))
        j = int(np.clip((bb - fh["b0"]) / fh["cell"], 0, FZ.shape[1] - 1))
        return float(FZ[i, j])

    v2 = {"notes": []}
    st = stage_fit(a, b, z)
    st["b_back"] = float(next(e["fitted"] for e in L["outline"]["edges"] if e["side"] == "north"))
    st["west_steps"] = True        # photos: the steps turn round the west end of the stage (assumed same rise/run)
    st["source"] = "risers/treads: pcd; step count, west-end steps, extent: photos"
    v2["stage"] = st
    sa0, sa1 = st["a_range"]
    sb0 = st["riser_b"][0] - 0.05
    objs, dropped = [], []
    for o in L["objects"]:
        bx = o.get("box_refit", o.get("box"))
        if bx is None:
            continue
        cxy = np.array(bx["center_xy"])
        ca, cb = cxy @ e1, cxy @ e2
        if sa0 - 0.3 < ca < sa1 + 0.3 and cb > sb0 and o["z_range_abs"][0] < 0.4:
            dropped.append(o["id"])
            continue
        yaw = np.radians(bx["yaw_deg"])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        half = np.array(bx["size_xy"]) / 2 + args.margin
        loc = (P[:, :2] - cxy) @ R
        inb = (np.abs(loc[:, 0]) <= half[0]) & (np.abs(loc[:, 1]) <= half[1]) & \
              (z > o["z_range_abs"][0] - 0.15) & (z < o["z_range_abs"][1] + 0.05)
        zfl = o["floor_z_at_centre"]
        pr = prism_slices(P[inb, :2], z[inb], zfl)
        objs.append({"id": o["id"], "class": o["class"], "v1_box": bx, "floor_z_at_centre": zfl,
                     "z_range_abs": o["z_range_abs"], "n_points": int(inb.sum()), "prisms": pr})
    v2["objects"] = objs
    v2["objects_replaced_by_stage"] = dropped
    if args.objects:
        O = json.load(open(args.objects))
        byid = {o["id"]: o for o in objs}
        cls = O["objects"]
        for o in objs:
            o["video_class"] = cls.get(o["id"], "unidentified")
        missing = [o["id"] for o in objs if o["id"] not in cls]
        v2["objects_not_reviewed"] = missing
        v2["placements"] = placements(L, O, byid, st)
        v2["lights"] = lights(L, O)
        v2["objects_review"] = os.path.abspath(args.objects)
        v2["ghosts_removed"] = [i for i, c in cls.items() if c == "ghost"]
    v2["object_slices_m"] = SLICES
    if args.photo:
        ph = json.load(open(args.photo))
        for k in ("lights", "doors", "curtains", "screen", "stage_photo", "windows", "notes"):
            if k in ph:
                if k == "notes":
                    v2["notes"] += ph[k]
                else:
                    v2[k] = ph[k]
        v2["photo_source"] = os.path.abspath(args.photo)
    L["schema"] = "racing-isaac-sim/hall_v2_layout v0.1"
    L["v2"] = v2
    c, dirty = git_state(__file__)
    L["source_v2"] = {"v1_layout": os.path.abspath(args.v1), "spec": os.path.abspath(args.spec), "pcd": args.pcd,
                      "code": "scripts/scene/hall_v2_layout.py", "git_commit": c, "git_dirty": dirty}
    json.dump(L, open(args.out, "w"), indent=1)
    print("stage", json.dumps(st))
    print("objects", len(objs), "prisms", sum(len(o["prisms"]) for o in objs), "replaced by stage", dropped)
    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(18, 9))
        for k, (lo, hi) in enumerate(((0.10, 0.30), (0.30, 2.0))):
            m = (z > lo) & (z < hi)
            ax[k].scatter(a[m], b[m], s=0.2, c="0.6")
            C = np.array(L["outline"]["corners_ab"])
            ax[k].plot(*np.r_[C, C[:1]].T, "b-", lw=0.8)
            for o in objs:
                for p in o["prisms"]:
                    if p["z0"] < hi and p["z1"] > lo:
                        q = np.array(p["poly"])
                        qa = np.c_[q @ e1, q @ e2]
                        ax[k].fill(*qa.T, ec="m", fc="none", lw=0.6)
            for rb in st["riser_b"]:
                ax[k].plot([sa0, sa1], [rb, rb], "r-", lw=0.8)
            ax[k].set_aspect("equal")
            ax[k].set_title(f"pcd {lo}-{hi} m (grey), v2 object prisms (magenta), stage risers (red)")
        plt.tight_layout()
        plt.savefig(args.fig, dpi=80)


if __name__ == "__main__":
    main()
