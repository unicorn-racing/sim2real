"""Walls, floor and ceiling of a rectilinear room from its levelled cloud (room_frame.py) and a list of its walls.

    python scripts/room/room_shell.py --frame <room_frame.py dir> --walls <walls.json> --out <dir>

walls.json: the walls in order around the room (counter-clockwise), each {"name", "axis": "x"|"y" (the coordinate that is
constant along the wall), "side": "min"|"max" (which way the room's outside is), "range": [t0, t1] (extent along the
wall, nominal), "band": [lo, hi] (where to look for it, the constant coordinate)}.
1. Per 0.25 m along each wall, the outermost strong histogram bin of the 1.0-2.8 m points (the wall face; furniture is
   inside it, what is seen through doors is weak); robust straight line per wall (rms, outlier spans = columns, doors).
2. Yaw: the mean of the walls' angles (they agree within 0.3 deg in I104); the cloud and walk are turned by it
   (room_cloud_aligned.npz, traj_aligned.npy; the yaw refines room_frame.py's), and the walls refitted as axis lines.
3. Polygon: corner i = wall i-1 meets wall i. Ceiling slab: the strongest height peak above 2.6 m. Beams: in the band
   [--beam-band], rows (and columns) of the 5 cm occupancy that are occupied over > --beam-fill of the room's width form
   beams running along x (and y); each beam's underside = 5th percentile height of its points.
Writes room_shell.json, shell_plan.png.
"""
import argparse
import json
import os

import numpy as np


def wall_samples(W, w, step=0.25):
    ax = 0 if w["axis"] == "x" else 1
    o = 1 - ax
    lo, hi = w["band"]
    T, V = [], []
    for t in np.arange(w["range"][0], w["range"][1], step):
        s = (W[:, o] > t) & (W[:, o] < t + step) & (W[:, ax] > lo) & (W[:, ax] < hi)
        v = W[s, ax]
        if len(v) < 40:
            continue
        h, e = np.histogram(v, bins=np.arange(lo, hi + 0.02, 0.02))
        strong = np.flatnonzero(h > max(10, 0.15 * h.max()))
        k = strong.min() if w["side"] == "min" else strong.max()
        T.append(t + step / 2); V.append(e[k] + 0.01)
    return np.array(T), np.array(V)


def robust_line(T, V, deg=1):
    keep = np.ones(len(T), bool)
    for _ in range(5):
        c = np.polyfit(T[keep], V[keep], deg)
        r = V - np.polyval(c, T)
        keep = np.abs(r) < max(0.04, 2.5 * np.median(np.abs(r[keep])))
    r = V[keep] - np.polyval(c, T[keep])
    return c, keep, float(np.sqrt((r ** 2).mean()))


def spans(T, keep, step=0.25):
    out, cur = [], None
    for t, k in zip(T, keep):
        if not k:
            cur = [t - step / 2, t + step / 2] if cur is None or t - step / 2 > cur[1] + 1e-6 else [cur[0], t + step / 2]
            if out and out[-1] is cur:
                pass
            if not out or out[-1][0] != cur[0]:
                out.append(cur)
            else:
                out[-1] = cur
        else:
            cur = None
    return [[round(a, 2), round(b, 2)] for a, b in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True); ap.add_argument("--walls", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--beam-band", type=float, nargs=2, default=[3.1, 4.45]); ap.add_argument("--beam-fill", type=float, default=0.55)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Q = np.load(os.path.join(a.frame, "room_cloud.npz"))["xyz"]
    Tr = np.load(os.path.join(a.frame, "traj_room.npy"))
    walls = json.load(open(a.walls))["walls"]
    W = Q[(Q[:, 2] > 1.0) & (Q[:, 2] < 2.8)]
    angs = []
    for w in walls:
        T, V = wall_samples(W, w)
        c, keep, rms = robust_line(T, V)
        # angle of the wall line w.r.t. its nominal axis direction, as a rotation about z (CCW +)
        angs.append(np.degrees(np.arctan(c[0])) * (-1 if w["axis"] == "x" else 1))
    yaw = -float(np.mean(angs))          # turn the cloud by this to bring the walls onto the axes
    cz, sz = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    Q = Q @ R.T; Tr = Tr @ R.T
    W = Q[(Q[:, 2] > 1.0) & (Q[:, 2] < 2.8)]
    rec = []
    for w, ang in zip(walls, angs):
        T, V = wall_samples(W, w)
        c, keep, rms = robust_line(T, V, deg=0)
        rec.append({"name": w["name"], "axis": w["axis"], "side": w["side"], "pos": round(float(c[0]), 3), "rms_cm": round(rms * 100, 2),
                    "angle_before_deg": round(float(ang), 3), "samples": int(keep.sum()), "of": len(T),
                    "off_wall_spans": spans(T, keep)})
    corners = []
    for i in range(len(rec)):
        p, q = rec[i - 1], rec[i]
        if p["axis"] == q["axis"]:
            raise ValueError(f"walls {p['name']} and {q['name']} are parallel and consecutive")
        x = p["pos"] if p["axis"] == "x" else q["pos"]
        y = p["pos"] if p["axis"] == "y" else q["pos"]
        corners.append([x, y])
    C = np.array(corners)
    area = 0.5 * abs(np.dot(C[:, 0], np.roll(C[:, 1], 1)) - np.dot(C[:, 1], np.roll(C[:, 0], 1)))
    zs = Q[:, 2]
    hist, ed = np.histogram(zs[zs > 2.6], bins=np.arange(2.6, zs.max() + 0.05, 0.025))
    ceil_z = float(ed[np.argmax(hist)] + 0.0125)
    # beams from row/column fill of the occupancy in the beam band, inside the polygon's bounding box
    from matplotlib.path import Path
    poly = Path(C)
    g = 0.05
    x0, y0 = C.min(0); x1, y1 = C.max(0)
    S = Q[(Q[:, 2] > a.beam_band[0]) & (Q[:, 2] < a.beam_band[1])]
    S = S[poly.contains_points(S[:, :2])]
    nx, ny = int((x1 - x0) / g) + 1, int((y1 - y0) / g) + 1
    occ = np.zeros((ny, nx), bool)
    ij = np.floor((S[:, :2] - [x0, y0]) / g).astype(int)
    occ[np.clip(ij[:, 1], 0, ny - 1), np.clip(ij[:, 0], 0, nx - 1)] = True
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * g, y0 + (np.arange(ny) + 0.5) * g)
    inside = poly.contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(ny, nx)
    beams = []
    for along, axis_fill in (("x", (occ & inside).sum(1) / np.maximum(inside.sum(1), 1)),
                             ("y", (occ & inside).sum(0) / np.maximum(inside.sum(0), 1))):
        on = axis_fill > a.beam_fill
        k = 0
        while k < len(on):
            if not on[k]:
                k += 1; continue
            j = k
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if (j - k + 1) * g >= 0.15:
                if along == "x":
                    c0, c1 = y0 + k * g, y0 + (j + 1) * g
                    pts = S[(S[:, 1] > c0) & (S[:, 1] < c1)]
                    rows = inside[k:j + 1].any(0); xs = gx[0][rows]
                    span = [float(xs.min()), float(xs.max())]
                else:
                    c0, c1 = x0 + k * g, x0 + (j + 1) * g
                    pts = S[(S[:, 0] > c0) & (S[:, 0] < c1)]
                    cols = inside[:, k:j + 1].any(1); ys = gy[:, 0][cols]
                    span = [float(ys.min()), float(ys.max())]
                if len(pts) > 200:
                    beams.append({"along": along, "across": [round(c0, 3), round(c1, 3)], "span": [round(v, 3) for v in span],
                                  "underside_z": round(float(np.percentile(pts[:, 2], 5)), 3), "fill": round(float(axis_fill[k:j + 1].mean()), 2)})
            k = j + 1
    out = {"yaw_refine_deg": round(yaw, 3), "wall_angles_before_deg": [round(float(v), 3) for v in angs], "walls": rec,
           "polygon": C.round(3).tolist(), "area_m2": round(float(area), 2), "ceiling_z": round(ceil_z, 3), "beams": beams,
           "params": vars(a)}
    json.dump(out, open(os.path.join(a.out, "room_shell.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "room_cloud_aligned.npz"), xyz=Q.astype(np.float32))
    np.save(os.path.join(a.out, "traj_aligned.npy"), Tr.astype(np.float32))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 11))
    P = Q[(Q[:, 2] > 0.3) & (Q[:, 2] < 2.5)]
    ax[0].scatter(P[::3, 0], P[::3, 1], s=0.02, c="0.45")
    cc = np.vstack([C, C[:1]]); ax[0].plot(cc[:, 0], cc[:, 1], "r-", lw=1.5)
    for r_, (x_, y_) in zip(rec, C):
        ax[0].text(x_, y_, f"({x_:.2f}, {y_:.2f})", color="r", fontsize=7)
    ax[0].plot(Tr[:, 0], Tr[:, 1], "b-", lw=0.5); ax[0].set_aspect("equal"); ax[0].grid(True)
    ax[0].set_title(f"walls (red, {area:.1f} m^2), yaw refined by {yaw:+.2f} deg; points 0.3-2.5 m; walk blue")
    ax[1].scatter(S[::3, 0], S[::3, 1], s=0.02, c="0.45"); ax[1].plot(cc[:, 0], cc[:, 1], "r-", lw=1)
    for b in beams:
        if b["along"] == "x":
            xs_, ys_ = [b["span"][0], b["span"][1], b["span"][1], b["span"][0], b["span"][0]], [b["across"][0]] * 2 + [b["across"][1]] * 2 + [b["across"][0]]
        else:
            ys_, xs_ = [b["span"][0], b["span"][1], b["span"][1], b["span"][0], b["span"][0]], [b["across"][0]] * 2 + [b["across"][1]] * 2 + [b["across"][0]]
        ax[1].plot(xs_, ys_, "g-", lw=1)
    ax[1].set_aspect("equal"); ax[1].grid(True); ax[1].set_title(f"ceiling slab {ceil_z:.2f} m; {len(beams)} beams (green) in {a.beam_band}")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "shell_plan.png"), dpi=85)
    print(json.dumps({"yaw": out["yaw_refine_deg"], "area": out["area_m2"], "ceil": ceil_z, "beams": len(beams),
                      "walls": [(r_["name"], r_["pos"], r_["rms_cm"], r_["off_wall_spans"]) for r_ in rec]}, indent=0))


if __name__ == "__main__":
    main()
