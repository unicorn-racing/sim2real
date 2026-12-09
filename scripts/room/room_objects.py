"""Objects standing in a room and the flexible ducts lying on its floor, from the levelled, aligned cloud (room_shell.py).

    python scripts/room/room_objects.py --shell <room_shell.py dir> --spec <room_spec.json> --out <dir>

Points 0.03-2.7 m inside the room polygon, minus a --wall-margin band along the walls and the pillars, on 5 cm cells.
Two layers split at --split-z (0.42 m: above the ducts, below desk tops):
- objects: cells with >= --min-pts points above the split, closed by one cell, connected components (8-neighbour). Each
  object takes all its points (also the low ones) in its footprint grown by one cell: min-area rectangle (centre, size,
  yaw), heights p50/p97, fill (cells / rectangle), the vertical profile (share of points per 10 cm).
  Kinds: small (footprint < --min-area m^2 and p97 < 1.0 m: not modelled), sparse (< --min-density points per cell and
  p97 < 2.0 m: a person walking through), object.
- ducts: cells of the low layer away (3 cells) from the objects, closed by 2 cells; components whose skeleton is longer
  than 0.8 m. Skeleton = Zhang-Suen thinning; graph of skeleton cells (networkx), branches shorter than 0.3 m pruned,
  cut into polylines between junctions and ends, simplified to 3 cm. Diameter = 2 x the median distance to the edge of
  the mask along the skeleton (cells), and the height p97 of its points (a lying duct: both about the same). Low clusters
  that are not ducts and are big enough are kept as low objects (kind "low").
Writes objects_raw.json, plan_objects.png (ids on the plan) and cards/<id>.png (top + two side views of each object).
"""
import argparse
import json
import os

import cv2
import networkx as nx
import numpy as np
from matplotlib.path import Path
from scipy import ndimage
from shapely.geometry import LineString

G = 0.05


def thin(mask):
    """Zhang-Suen thinning of a boolean image -> boolean skeleton."""
    im = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P2, P3, P4 = im[:-2, 1:-1], im[:-2, 2:], im[1:-1, 2:]
            P5, P6, P7 = im[2:, 2:], im[2:, 1:-1], im[2:, :-2]
            P8, P9 = im[1:-1, :-2], im[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(int) for n in nb)
            seq = nb + [P2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(int) for i in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (im[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                im[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1].astype(bool)


def skeleton_paths(skel, prune_m=0.3):
    """Skeleton image -> list of polylines (cell coords), short end branches pruned."""
    ys, xs = np.nonzero(skel)
    g = nx.Graph()
    S = set(zip(ys.tolist(), xs.tolist()))
    for y, x in S:
        g.add_node((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in S:
                    g.add_edge((y, x), (y + dy, x + dx), w=float(np.hypot(dy, dx)))
    # drop the diagonal shortcuts of 4-connected corners (triangles)
    for u, v in list(g.edges()):
        if g[u][v]["w"] > 1.2 and set(g[u]) & set(g[v]):
            g.remove_edge(u, v)
    for _ in range(3):
        removed = False
        for path in _branches(g):
            ends = [path[0], path[-1]]
            if any(g.degree(e) == 1 for e in ends) and any(g.degree(e) > 2 for e in ends) and _length(path) * G < prune_m:
                g.remove_nodes_from([n for n in path if g.degree(n) <= 2])
                removed = True
        if not removed:
            break
    return [p for p in _branches(g) if _length(p) * G >= prune_m]


def _length(p):
    a = np.array(p, float)
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum()) if len(a) > 1 else 0.0


def _branches(g):
    out, seen = [], set()
    junc = {n for n in g.nodes if g.degree(n) != 2}
    for s in junc:
        for nb in g[s]:
            e = frozenset((s, nb))
            if e in seen:
                continue
            path, prev, cur = [s], s, nb
            seen.add(e)
            while cur not in junc:
                path.append(cur)
                nxt = [n for n in g[cur] if n != prev]
                if not nxt:
                    break
                seen.add(frozenset((cur, nxt[0])))
                prev, cur = cur, nxt[0]
                if cur == s:
                    break
            path.append(cur)
            out.append(path)
    for comp in nx.connected_components(g):         # pure loops (no junction, no end)
        if not (set(comp) & junc):
            cyc = [u for u, _ in nx.find_cycle(g.subgraph(comp))]
            out.append(cyc + cyc[:1])
    return out


def card(path, pts, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    q = pts[np.random.default_rng(0).permutation(len(pts))[:40000]]
    for k, (i, j, t) in enumerate(((0, 1, "top"), (0, 2, "side x-z"), (1, 2, "side y-z"))):
        ax[k].scatter(q[:, i], q[:, j], c=q[:, 2], s=0.3, cmap="viridis", vmin=0, vmax=2.5); ax[k].set_aspect("equal"); ax[k].set_title(t)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


def rect(mask_img, org):
    cnts, _ = cv2.findContours(mask_img.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.vstack(cnts))
    cx, cy = cx * G + org[0] + G / 2, cy * G + org[1] + G / 2
    w, h = w * G, h * G
    if w < h:
        w, h, ang = h, w, ang + 90
    return cx, cy, max(w, G), max(h, G), ((ang + 90) % 180) - 90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shell", required=True); ap.add_argument("--spec", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--wall-margin", type=float, default=0.12); ap.add_argument("--min-pts", type=int, default=8)
    ap.add_argument("--split-z", type=float, default=0.42)
    ap.add_argument("--min-area", type=float, default=0.15); ap.add_argument("--min-density", type=float, default=25.0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cards"), exist_ok=True)
    Q = np.load(os.path.join(a.shell, "room_cloud_aligned.npz"))["xyz"]
    spec = json.load(open(a.spec))
    poly = np.array(spec["polygon"])
    P = Q[(Q[:, 2] > 0.03) & (Q[:, 2] < 2.7)]
    P = P[Path(poly).contains_points(P[:, :2], radius=-2 * a.wall_margin)]   # negative radius shrinks a CCW polygon
    m = a.wall_margin
    for pl in spec["pillars"]:
        x0, x1, y0, y1 = pl["box"]
        P = P[~((P[:, 0] > x0 - m) & (P[:, 0] < x1 + m) & (P[:, 1] > y0 - m) & (P[:, 1] < y1 + m))]
    org = poly.min(0) - 0.5
    ij = np.floor((P[:, :2] - org) / G).astype(int)
    ny, nx_ = ij[:, 1].max() + 2, ij[:, 0].max() + 2
    hi = P[:, 2] > a.split_z

    def occ(sel):
        c = np.zeros((ny, nx_), np.int32); np.add.at(c, (ij[sel, 1], ij[sel, 0]), 1)
        return c, c >= a.min_pts

    cntH, occH = occ(hi)
    occH = ndimage.binary_closing(occH, np.ones((3, 3)))
    labH, nH = ndimage.label(occH, np.ones((3, 3)))
    cell_of = (ij[:, 1], ij[:, 0])
    objs, ducts = [], []
    for k in range(1, nH + 1):
        comp = labH == k
        cells = int(comp.sum())
        if cells < 4:
            continue
        foot = ndimage.binary_dilation(comp, np.ones((3, 3)))
        pts = P[foot[cell_of]]
        if (hi & foot[cell_of]).sum() < 50:
            continue
        dens = len(pts) / max(int(foot.sum()), 1)
        cx, cy, w, h, ang = rect(comp, org)
        z50, z97 = np.percentile(pts[:, 2], [50, 97])
        area = cells * G * G
        fill = area / max(w * h, 1e-6)
        if area < a.min_area and z97 < 1.0:
            kind = "small"
        elif dens < a.min_density and z97 < 2.0:
            kind = "sparse"
        else:
            kind = "object"
        oid = f"O{len(objs) + 1:03d}"
        objs.append({"id": oid, "kind": kind, "center": [round(cx, 3), round(cy, 3)], "size": [round(w, 3), round(h, 3), round(float(z97), 3)],
                     "yaw_deg": round(float(ang), 1), "area_m2": round(area, 3), "fill": round(float(fill), 2), "points": int(len(pts)),
                     "density": round(dens, 1), "z50": round(float(z50), 3),
                     "profile_10cm": [round(float(v), 3) for v in np.histogram(pts[:, 2], bins=np.arange(0, 2.8, 0.1))[0] / len(pts)]})
        if kind == "object":
            card(os.path.join(a.out, "cards", f"{oid}.png"), pts, f"{oid}: {w:.2f} x {h:.2f} x {z97:.2f} m at ({cx:.2f}, {cy:.2f}), yaw {ang:.0f}, fill {fill:.2f}")
    # ducts: the low layer away from the objects
    cntL, occL = occ(~hi)
    occL &= ~ndimage.binary_dilation(occH, np.ones((7, 7)))
    occL = ndimage.binary_closing(occL, np.ones((5, 5)))
    labL, nL = ndimage.label(occL, np.ones((3, 3)))
    dist = ndimage.distance_transform_edt(occL)
    for k in range(1, nL + 1):
        comp = labL == k
        cells = int(comp.sum())
        if cells * G * G < 0.06:
            continue
        pts = P[comp[cell_of] & ~hi]
        if len(pts) < 50:
            continue
        z97 = float(np.percentile(pts[:, 2], 97))
        sk = thin(comp)
        paths = skeleton_paths(sk)
        L = sum(_length(p) for p in paths) * G
        cx, cy, w, h, ang = rect(comp, org)
        if L > 0.8 and h > 0.15:
            yy, xx = np.nonzero(sk)
            diam = float(2 * np.median(dist[yy, xx]) * G)
            lines = []
            for p in paths:
                xy = np.array([[org[0] + (c + 0.5) * G, org[1] + (r + 0.5) * G] for r, c in p])
                ls = LineString(xy).simplify(0.03)
                lines.append(np.round(np.array(ls.coords), 3).tolist())
            did = f"D{len(ducts) + 1:03d}"
            ducts.append({"id": did, "kind": "duct", "length_m": round(L, 2), "diameter_mask_m": round(diam, 3), "height_p97_m": round(z97, 3),
                          "area_m2": round(cells * G * G, 3), "points": int(len(pts)), "polylines": lines})
        elif cells * G * G >= a.min_area:
            oid = f"O{len(objs) + 1:03d}"
            objs.append({"id": oid, "kind": "low", "center": [round(cx, 3), round(cy, 3)], "size": [round(w, 3), round(h, 3), round(z97, 3)],
                         "yaw_deg": round(float(ang), 1), "area_m2": round(cells * G * G, 3), "points": int(len(pts))})
            card(os.path.join(a.out, "cards", f"{oid}.png"), pts, f"{oid} (low): {w:.2f} x {h:.2f} x {z97:.2f} m at ({cx:.2f}, {cy:.2f})")
    json.dump({"params": vars(a), "objects": objs, "ducts": ducts}, open(os.path.join(a.out, "objects_raw.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 20))
    S = P[np.random.default_rng(1).permutation(len(P))[:600000]]
    ax.scatter(S[:, 0], S[:, 1], c=S[:, 2], s=0.03, cmap="viridis", vmin=0, vmax=2.5)
    pp = np.vstack([poly, poly[:1]]); ax.plot(pp[:, 0], pp[:, 1], "k-", lw=1)
    col = {"object": "r", "low": "orange", "small": "0.6", "sparse": "m"}
    for o in objs:
        b = cv2.boxPoints(((o["center"][0], o["center"][1]), (o["size"][0], o["size"][1]), o["yaw_deg"])); b = np.vstack([b, b[:1]])
        ax.plot(b[:, 0], b[:, 1], "-", color=col[o["kind"]], lw=1.0 if o["kind"] in ("object", "low") else 0.5)
        if o["kind"] in ("object", "low"):
            ax.text(o["center"][0], o["center"][1], o["id"], color=col[o["kind"]], fontsize=8, ha="center", va="center", weight="bold")
    for d in ducts:
        for ln in d["polylines"]:
            ln = np.array(ln); ax.plot(ln[:, 0], ln[:, 1], "c-", lw=1.5)
        ax.text(*d["polylines"][0][0], d["id"], color="c", fontsize=7)
    ax.set_aspect("equal"); ax.grid(True)
    k_ = {k: sum(o["kind"] == k for o in objs) for k in col}
    ax.set_title(f"objects (red) {k_['object']}, low (orange) {k_['low']}, ducts (cyan) {len(ducts)}, small {k_['small']}, sparse {k_['sparse']}")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "plan_objects.png"), dpi=70)
    print(k_, "ducts", len(ducts), "duct length", round(sum(d["length_m"] for d in ducts), 1))


if __name__ == "__main__":
    main()
