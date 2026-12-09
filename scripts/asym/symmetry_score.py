"""How self-similar is a duct track? Two numbers per layout (truth geometry, no Isaac), lower = fewer look-alikes.

    python scripts/asym/symmetry_score.py hall_oval_v1 hall_asym_v1 --out OUT/symmetry.json --fig OUT/symmetry.png

What a 2D lidar at 0.19 m sees of a duct track is the lane-facing surface of both ducts (the Ø0.4 m ducts hide
everything behind them). The "map" here is that outline: the centre line offset by +-lane/2 (the duct surfaces facing the lane).

1. Global self-match (the map against itself, transformed): the best likelihood-field score
   mean(exp(-d^2 / 2 sigma^2)), sigma 0.10 m, of the map rotated by theta (about its centroid), translated, and optionally
   mirrored, against the unmoved map. Identity scores 1.0. Exhaustive search (1 deg, 0.1 m over +-4 m) then a local
   Nelder-Mead refinement. Reported per class: rot90 (theta 45-135 deg), rot180 (135-225), rot270 (225-315),
   shift (|theta| < 45 deg but |t| > 1.5 m: an along-track look-alike), mirror (any theta, reflected map).
2. Scan-level look-alikes (what a global relocalization faces): a 2D scan (270 deg, 1 deg beams, 15 m) ray-cast from
   poses every 1 m along the centre line against the duct footprint; for each scan the best score over poses in the lane
   that are > 3 m from the true pose (heading = the local track direction +-30 deg, or reversed), divided by the score at
   the true pose (both refined locally, sigma 0.07 m; a look-alike whose refinement walks out of its class keeps its
   unrefined score). Ratio near 1 = a look-alike place that matches as well as the
   truth. Reported: median, p90, max, fraction of scan poses with ratio > 0.8 / 0.9, and where the best look-alike is.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize


def load(name: str):
    from unicorn_sim.worlds.duct.layout import closed_polyline, load_layout

    lay = load_layout(name)
    cl = lay.track["centerline"]
    c = closed_polyline(cl)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    st = np.arange(0, s[-1], 0.02)
    c = np.column_stack([np.interp(st, s, c[:, 0]), np.interp(st, s, c[:, 1])])   # track frame, 2 cm
    lane = float(lay.track.get("lane_width", 1.8))
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    axes = [closed_polyline(r["points"]) for r in lay.track["runs"]]
    # the lane-facing duct surfaces: each duct axis (2 cm stations) moved D/2 towards the nearest centre-line point
    from scipy.spatial import cKDTree

    tree, out = cKDTree(c), []
    for p in axes:
        q = np.vstack([np.linspace(p[i], p[i + 1], max(2, int(np.hypot(*(p[i + 1] - p[i])) / 0.02)), endpoint=False)
                       for i in range(len(p) - 1)])
        v = c[tree.query(q)[1]] - q
        out.append(q + 0.5 * lay.diameter * v / np.linalg.norm(v, axis=1, keepdims=True))
    outline = np.vstack(out)
    return lay, c, t, outline, axes, lane


class Field:
    """Likelihood field exp(-d^2/2s^2) of a point set on a grid (bilinear-free: nearest cell)."""

    def __init__(self, pts: np.ndarray, res: float = 0.025, margin: float = 6.0):
        self.res = res
        self.lo = pts.min(0) - margin
        shape = np.ceil((pts.max(0) + margin - self.lo) / res).astype(int) + 1
        occ = np.ones(shape, bool)
        ij = np.round((pts - self.lo) / res).astype(int)
        occ[ij[:, 0], ij[:, 1]] = False
        self.d = ndimage.distance_transform_edt(occ).astype(np.float32) * res
        self.shape = shape

    def score(self, p: np.ndarray, sigma: float) -> np.ndarray:
        """p (..., 2) -> mean over the second-to-last... caller averages."""
        ij = np.round((p - self.lo) / self.res).astype(np.int32)
        ok = (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])
        d = np.where(ok, self.d[np.clip(ij[..., 0], 0, self.shape[0] - 1), np.clip(ij[..., 1], 0, self.shape[1] - 1)], 9.0)
        return np.exp(-0.5 * (d / sigma) ** 2)


def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def self_match(outline: np.ndarray, sigma: float = 0.10) -> dict:
    F = Field(outline)
    cen = outline.mean(0)
    P0 = outline[:: max(1, len(outline) // 500)] - cen
    tr = np.arange(-4.0, 4.0001, 0.1)
    TX, TY = np.meshgrid(tr, tr, indexing="ij")
    T = np.column_stack([TX.ravel(), TY.ravel()])
    out = {}
    for mirror in (False, True):
        P = P0 * ([-1.0, 1.0] if mirror else [1.0, 1.0])
        best = {}
        for deg in range(0, 360):
            Q = P @ rot(math.radians(deg)).T + cen
            sc = F.score(Q[None, :, :] + T[:, None, :], sigma).mean(1)
            for k in np.argsort(sc)[::-1][:40]:
                th, t = deg, T[k]
                if mirror:
                    cls = "mirror"
                else:
                    a = th % 360
                    if a < 45 or a >= 315:
                        if np.hypot(*t) < 1.5:
                            continue
                        cls = "shift"
                    else:
                        cls = "rot90" if a < 135 else "rot180" if a < 225 else "rot270"
                if sc[k] > best.get(cls, (-1,))[0]:
                    best[cls] = (float(sc[k]), th, t.copy())
        for cls, (s0, th, t) in best.items():
            Pm = P

            def f(x):
                Q = Pm @ rot(math.radians(x[0])).T + cen + x[1:]
                return -F.score(Q, sigma).mean()

            r = minimize(f, [th, t[0], t[1]], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, initial_simplex=
                         [[th, t[0], t[1]], [th + 0.7, t[0], t[1]], [th, t[0] + 0.07, t[1]], [th, t[0], t[1] + 0.07]]))
            out[cls] = {"score": round(float(-r.fun), 4), "theta_deg": round(float(r.x[0]) % 360, 2),
                        "t_m": [round(float(r.x[1]), 3), round(float(r.x[2]), 3)]}
    return out


def raycast_scan(occ_lo, occ, res, pose, fov=math.radians(270), nb=271, rmax=15.0):
    x, y, th = pose
    a = th + np.linspace(-fov / 2, fov / 2, nb)
    r = np.arange(0.05, rmax, res * 0.8)
    P = np.stack([x + np.cos(a)[:, None] * r[None, :], y + np.sin(a)[:, None] * r[None, :]], -1)
    ij = np.round((P - occ_lo) / res).astype(int)
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < occ.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < occ.shape[1])
    hit = np.zeros(ij.shape[:2], bool)
    hit[ok] = occ[ij[..., 0][ok], ij[..., 1][ok]]
    first = np.where(hit.any(1), hit.argmax(1), -1)
    m = first >= 0
    rr = r[first[m]]
    am = a[m] - th
    return np.column_stack([rr * np.cos(am), rr * np.sin(am)])        # sensor frame


def scan_lookalikes(c, t, axes, D, outline, step_m=1.0, far_m=3.0, seed=0):
    res = 0.025
    # duct footprint occupancy (discs of D/2 around the duct axes)
    ax = np.vstack([np.vstack([np.linspace(p[i], p[i + 1], 30) for i in range(len(p) - 1)]) for p in axes])
    lo = ax.min(0) - 3.0
    shape = np.ceil((ax.max(0) + 3.0 - lo) / res).astype(int) + 1
    free = np.ones(shape, bool)
    ij = np.round((ax - lo) / res).astype(int)
    free[ij[:, 0], ij[:, 1]] = False
    occ = ndimage.distance_transform_edt(free) * res <= D / 2
    F = Field(outline)
    yaw_c = np.arctan2(t[:, 1], t[:, 0])
    # candidate positions: lane points within 0.6 m of the centre line, 0.1 m grid
    g = np.arange(-0.6, 0.61, 0.1)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    k = np.arange(0, len(c), 5)          # every 0.1 m along
    cand = (c[k][:, None, :] + g[None, :, None] * n[k][:, None, :]).reshape(-1, 2)
    cand_yaw = np.repeat(yaw_c[k], len(g))
    dth = np.radians(np.arange(-30, 31, 3))
    s_cl = np.arange(len(c)) * 0.02
    res_list = []
    for i in np.arange(0, len(c), int(round(step_m / 0.02))):
        pose = (c[i, 0], c[i, 1], yaw_c[i])
        S = raycast_scan(lo, occ, res, pose)
        S = S[:: max(1, len(S) // 135)]

        def sc(x, sigma):
            Q = S @ rot(x[2]).T + x[:2]
            return F.score(Q, sigma).mean()

        def refine(x0, sigma=0.07):
            r = minimize(lambda x: -sc(x, sigma), x0, method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-6, initial_simplex=[x0, x0 + [0.05, 0, 0], x0 + [0, 0.05, 0], x0 + [0, 0, 0.02]]))
            return float(-r.fun), r.x

        s_true, x_true = refine(np.array(pose))
        far = np.hypot(*(cand - [pose[0], pose[1]]).T) > far_m
        best = {"rot": [], "along": []}
        for flip in (0.0, math.pi):
            TH = cand_yaw[far][:, None] + flip + dth[None, :]
            Rc, Rs = np.cos(TH), np.sin(TH)
            px = cand[far][:, 0][:, None, None] + Rc[..., None] * S[None, None, :, 0] - Rs[..., None] * S[None, None, :, 1]
            py = cand[far][:, 1][:, None, None] + Rs[..., None] * S[None, None, :, 0] + Rc[..., None] * S[None, None, :, 1]
            v = F.score(np.stack([px, py], -1), 0.15).mean(-1)
            rotated = np.abs((TH - pose[2] + np.pi) % (2 * np.pi) - np.pi) > math.radians(45)
            for cls, m in (("rot", rotated), ("along", ~rotated)):
                vv = np.where(m, v, -1.0).ravel()
                for j in np.argsort(vv)[::-1][:6]:
                    if vv[j] < 0:
                        break
                    a, b = np.unravel_index(j, v.shape)
                    best[cls].append(np.array([cand[far][a, 0], cand[far][a, 1], TH[a, b]]))
        row = {"s_m": round(float(s_cl[i]), 2), "pose": [round(float(v), 3) for v in pose], "true_score": round(s_true, 4)}
        def in_class(x, cls):
            d_yaw = (math.degrees(x[2] - pose[2]) + 180) % 360 - 180
            return np.hypot(*(x[:2] - pose[:2])) >= far_m and (cls == "rot") == (abs(d_yaw) > 45)

        for cls in ("rot", "along"):
            cands = []
            for x0 in best[cls]:
                sr, xr = refine(x0)
                # a refinement that walks out of the class (back to the truth, or rotated <-> along) keeps the start pose
                cands.append((sr, xr) if in_class(xr, cls) else (float(sc(x0, 0.07)), x0))
            s_far, x_far = max(cands, key=lambda z: z[0]) if cands else (0.0, np.array(pose))
            d_yaw = (math.degrees(x_far[2] - pose[2]) + 180) % 360 - 180
            off = float(np.hypot(*(x_far[:2] - pose[:2])))
            row[cls] = {"score": round(s_far, 4), "ratio": round(s_far / max(s_true, 1e-6), 4),
                        "far_pose": [round(float(v), 3) for v in x_far[:2]] + [round(d_yaw, 1)], "offset_m": round(off, 2)}
        row["ratio"] = max(row["rot"]["ratio"], row["along"]["ratio"])
        res_list.append(row)
    out = {"n_scan_poses": len(res_list)}
    for cls in ("rot", "along"):
        r = np.array([q[cls]["ratio"] for q in res_list])
        out[cls] = {"ratio_median": round(float(np.median(r)), 4), "ratio_p90": round(float(np.percentile(r, 90)), 4),
                    "ratio_max": round(float(r.max()), 4), "frac_ratio_gt_0.8": round(float((r > 0.8).mean()), 3),
                    "frac_ratio_gt_0.9": round(float((r > 0.9).mean()), 3)}
    out["per_pose"] = res_list
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="")
    a = ap.parse_args()
    res = {}
    for name in a.layouts:
        lay, c, t, outline, axes, lane = load(name)
        print(f"[{name}] self-match ...", flush=True)
        sm = self_match(outline)
        print(json.dumps(sm), flush=True)
        print(f"[{name}] scan look-alikes ...", flush=True)
        sl = scan_lookalikes(c, t, axes, lay.diameter, outline)
        print({k: v for k, v in sl.items() if k != "per_pose"}, flush=True)
        res[name] = {"self_match": sm, "scan_lookalike": sl, "centerline_m": round(len(c) * 0.02, 2), "lane_m": lane,
                     "outline_track_frame": outline[::10].round(3).tolist()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, len(res), figsize=(5.2 * len(res), 6.2))
        axs = np.atleast_1d(axs)
        for ax, (name, r) in zip(axs, res.items()):
            o = np.array(r["outline_track_frame"])
            ax.plot(o[:, 0], o[:, 1], ".", ms=1, color="0.4")
            pp = r["scan_lookalike"]["per_pose"]
            P = np.array([q["pose"][:2] for q in pp])
            R = np.array([q["rot"]["ratio"] for q in pp])
            sc = ax.scatter(P[:, 0], P[:, 1], c=R, cmap="inferno_r", vmin=0.4, vmax=1.0, s=40, zorder=3)
            j = int(np.argmax(R))
            ax.annotate("", xy=pp[j]["rot"]["far_pose"][:2], xytext=pp[j]["pose"][:2], arrowprops=dict(arrowstyle="->", color="tab:blue"))
            sm = r["self_match"]
            ax.set_title(f"{name}\nself-match rot180 {sm['rot180']['score']:.2f}, rot90 {max(sm['rot90']['score'], sm['rot270']['score']):.2f}, "
                         f"mirror {sm['mirror']['score']:.2f}, shift {sm['shift']['score']:.2f}\nrotated scan look-alike ratio median "
                         f"{r['scan_lookalike']['rot']['ratio_median']:.2f}, max {r['scan_lookalike']['rot']['ratio_max']:.2f}", fontsize=8)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
        fig.colorbar(sc, ax=list(axs), shrink=0.6, label="best rotated (>45 deg, >3 m) look-alike score / true-pose score")
        fig.savefig(a.fig, dpi=120)


if __name__ == "__main__":
    main()
