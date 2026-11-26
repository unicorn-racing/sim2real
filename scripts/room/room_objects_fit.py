"""Fit a room's listed objects (rough boxes + kinds, rooms/<room>_objects.json) to its cloud -> objects.json for the builders.

    python scripts/room/room_objects_fit.py --shell <room_shell.py dir> --spec <room_spec.json> \
        --list scripts/room/rooms/i104_objects.json --ducts <room_objects.py dir>/objects_raw.json --out <dir>

Points 0.03-2.7 m inside the room (6 cm off the walls), not in a pillar or an excluded polygon; per 5 cm cell the p90
height (cells with >= 6 points). Each listed object: the cells in its rough box higher than its kind's threshold
(0.42 m, duct rolls 0.35 m, boxes 0.15 m), opened by one cell. Axis-aligned extent = 1st-99th percentile of those cells (+- half a
cell); a side within 0.15 m of a wall is snapped to the wall; height = p95 over the extent's cells (above the threshold) of
the cells' p90 heights (p60 for boxes: a pile of different heights; a pole or a wall-mounted thing does not raise it). Per kind:
desk_block: desk-top height = the histogram peak of the 0.6-0.95 m points; rows = 2 when the short side > 1.1 m.
shelf: levels = peaks of the height histogram (5 cm bins); when < 5 % of the points are below 1 m the lower part was not
seen (hidden) and levels every 0.4 m are used. duct_roll: centre = mean of the cells, radius = median distance + one cell.
front (cabinets, units, shelves) = away from a snapped wall side, else towards the room's centre.
Clutter: what is left above --clutter-z (not within 0.1 m of a fitted object, 0.2 m off the walls), opened by one cell, components between
min_area and max_area (1.5 m^2; larger ones are listed in clutter_too_large and drawn magenta, to be listed by hand),
>= 25 points per cell (a person walking leaves fewer), as yawed boxes (min-area rectangle), height p90.
boxes and clutter also get a pile: heights on a 0.25 m grid in the object's frame (subgrid), so a pile of different
boxes keeps its outline. Ducts: room_objects.py's duct polylines; diameter = their p97 height (a lying round duct; the mask width includes the
corrugation and the closing).
Writes objects.json and plan_fit.png.
"""
import argparse
import json
import os

import cv2
import numpy as np
from matplotlib.path import Path
from scipy import ndimage

G = 0.05
THR = {"duct_roll": 0.35, "boxes": 0.15}   # low boxes matter: the 2D lidar is at 0.2 m


def peaks(z, lo, hi, bw, min_sep, rel=1.5):
    h, e = np.histogram(z, bins=np.arange(lo, hi + bw, bw))
    if h.sum() == 0:
        return []
    med = np.median(h[h > 0])
    cand = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > rel * med]
    cand.sort(key=lambda i: -h[i])
    out = []
    for i in cand:
        c = e[i] + bw / 2
        if all(abs(c - o) >= min_sep for o in out):
            out.append(c)
    return sorted(round(float(v), 3) for v in out)


def subgrid(top, xc, yc, center, size, yaw_deg, thr, cell=0.25):
    """Heights of a pile on a coarse grid in the object's frame (u along size[0]): per cell the p90 of the map cells' p90
    heights above thr, 0 where < 30 % of the map cells are above thr."""
    nu, nv = max(1, int(round(size[0] / cell))), max(1, int(round(size[1] / cell)))
    gx, gy = np.meshgrid(xc, yc)
    c, s_ = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    dx, dy = gx - center[0], gy - center[1]
    u, v = c * dx + s_ * dy, -s_ * dx + c * dy
    iu = np.floor((u + size[0] / 2) / size[0] * nu).astype(int); iv = np.floor((v + size[1] / 2) / size[1] * nv).astype(int)
    inside = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    H = np.zeros((nv, nu))
    t = np.nan_to_num(top, nan=0)
    for a in range(nv):
        for b in range(nu):
            m = inside & (iu == b) & (iv == a)
            if m.sum() == 0:
                continue
            hi = t[m][t[m] > thr]
            if len(hi) >= 0.3 * m.sum():
                H[a, b] = float(np.percentile(hi, 90))
    return {"cell_u": round(size[0] / nu, 3), "cell_v": round(size[1] / nv, 3), "h": np.round(H, 3).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shell", required=True); ap.add_argument("--spec", required=True); ap.add_argument("--list", required=True)
    ap.add_argument("--ducts", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--clutter-z", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = json.load(open(a.spec)); L = json.load(open(a.list))
    clutter_z = a.clutter_z if a.clutter_z is not None else L.get("clutter", {}).get("min_height_m", 0.42)
    clutter_area = L.get("clutter", {}).get("min_area_m2", 0.2)
    clutter_max = L.get("clutter", {}).get("max_area_m2", 1.5)
    poly = np.array(spec["polygon"])
    Q = np.load(os.path.join(a.shell, "room_cloud_aligned.npz"))["xyz"]
    P = Q[(Q[:, 2] > 0.03) & (Q[:, 2] < 2.7)]
    P = P[Path(poly).contains_points(P[:, :2], radius=-0.12)]
    for pl in spec["pillars"]:
        x0, x1, y0, y1 = pl["box"]
        P = P[~((P[:, 0] > x0 - 0.05) & (P[:, 0] < x1 + 0.05) & (P[:, 1] > y0 - 0.05) & (P[:, 1] < y1 + 0.05))]
    for ex in L.get("exclude", []):
        P = P[~Path(np.array(ex["poly"])).contains_points(P[:, :2])]
    org = poly.min(0) - 0.5
    ij = np.floor((P[:, :2] - org) / G).astype(int)
    nx, ny = ij[:, 0].max() + 2, ij[:, 1].max() + 2
    key = ij[:, 1] * nx + ij[:, 0]
    o = np.lexsort((P[:, 2], key))
    u, st, c = np.unique(key[o], return_index=True, return_counts=True)
    top = np.full(ny * nx, np.nan); cnt = np.zeros(ny * nx, int)
    ok = c >= 6
    top[u[ok]] = P[o, 2][st[ok] + np.floor(0.9 * (c[ok] - 1)).astype(int)]
    cnt[u] = c
    top = top.reshape(ny, nx); cnt = cnt.reshape(ny, nx)
    xc = org[0] + (np.arange(nx) + 0.5) * G; yc = org[1] + (np.arange(ny) + 0.5) * G
    walls_x = [w["pos"] for w in spec["walls"] if w["axis"] == "x"]
    walls_y = [w["pos"] for w in spec["walls"] if w["axis"] == "y"]
    centroid = poly.mean(0)
    claimed = np.zeros((ny, nx), bool)
    out = []
    for ob in L["objects"]:
        x0, x1, y0, y1 = ob["box"]
        thr = THR.get(ob["kind"], 0.42)
        ci = (xc >= x0) & (xc <= x1); ri = (yc >= y0) & (yc <= y1)
        m = np.zeros((ny, nx), bool)
        m[np.ix_(ri, ci)] = np.nan_to_num(top[np.ix_(ri, ci)], nan=0) > thr
        m = ndimage.binary_opening(m, np.ones((2, 2)))
        rr, cc = np.nonzero(m)
        if len(rr) < 4:
            print("[fit] nothing for", ob["name"]); continue
        fx0, fx1 = np.percentile(xc[cc], [1, 99]) + [-G / 2, G / 2]
        fy0, fy1 = np.percentile(yc[rr], [1, 99]) + [-G / 2, G / 2]
        snapped = []
        for wx in walls_x:
            if abs(fx1 - wx) < 0.15 + 0.12: fx1 = wx; snapped.append("+x")
            if abs(fx0 - wx) < 0.15 + 0.12: fx0 = wx; snapped.append("-x")
        for wy in walls_y:
            if abs(fy1 - wy) < 0.15 + 0.12: fy1 = wy; snapped.append("+y")
            if abs(fy0 - wy) < 0.15 + 0.12: fy0 = wy; snapped.append("-y")
        inr = (P[:, 0] > fx0) & (P[:, 0] < fx1) & (P[:, 1] > fy0) & (P[:, 1] < fy1)
        pz = P[inr, 2]
        ci3 = (xc > fx0) & (xc < fx1); ri3 = (yc > fy0) & (yc < fy1)
        tz = top[np.ix_(ri3, ci3)]
        h = float(np.nanpercentile(tz[np.nan_to_num(tz, nan=0) > thr], 60 if ob["kind"] == "boxes" else 95))
        rec = {"name": ob["name"], "kind": ob["kind"], "center": [round((fx0 + fx1) / 2, 3), round((fy0 + fy1) / 2, 3)],
               "size": [round(fx1 - fx0, 3), round(fy1 - fy0, 3), round(h, 3)], "yaw_deg": 0.0, "snapped": snapped,
               "points": int(inr.sum()), "rough_box": ob["box"], "frames": ob.get("frames", []), "note": ob.get("note", "")}
        hidden = float((pz < 1.0).mean()) < 0.05
        rec["lower_part_seen"] = not hidden
        if ob["kind"] == "desk_block":
            dz = pz[(pz > 0.6) & (pz < 0.95)]
            pk = peaks(dz, 0.6, 0.95, 0.02, 0.1, rel=1.0)
            hh, ee = np.histogram(dz, bins=np.arange(0.6, 0.97, 0.02))
            rec["desk_top_z"] = round(float(ee[np.argmax(hh)] + 0.01), 3) if len(dz) else 0.73
            rec["rows"] = 2 if min(fx1 - fx0, fy1 - fy0) > 1.1 else 1
        if ob["kind"] == "shelf":
            rec["levels"] = [round(v, 2) for v in np.arange(0.08, h - 0.2, 0.4)] if hidden else \
                [v for v in peaks(pz, 0.05, h, 0.05, 0.25) if v < h - 0.1]
        if ob["kind"] == "duct_roll":
            cx, cy = xc[cc].mean(), yc[rr].mean()
            r = float(np.median(np.hypot(xc[cc] - cx, yc[rr] - cy)) + G)   # ring of cells: the median distance is the radius
            rec["center"] = [round(float(cx), 3), round(float(cy), 3)]; rec["radius"] = round(r, 3)
            rec["size"] = [round(2 * r, 3), round(2 * r, 3), round(h, 3)]
        if ob["kind"] in ("cabinet", "unit", "shelf", "boxes"):
            opp = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y"}
            free = [opp[s] for s in snapped if opp[s] not in snapped]
            if free:
                rec["front"] = free[0]
            else:
                d = centroid - np.array(rec["center"])
                long_x = (fx1 - fx0) >= (fy1 - fy0)
                rec["front"] = ("+y" if d[1] > 0 else "-y") if long_x else ("+x" if d[0] > 0 else "-x")
        if ob["kind"] == "boxes":
            rec["pile"] = subgrid(top, xc, yc, rec["center"], rec["size"], 0.0, thr)
        out.append(rec)
        ci2 = (xc >= fx0 - 0.1) & (xc <= fx1 + 0.1); ri2 = (yc >= fy0 - 0.1) & (yc <= fy1 + 0.1)
        claimed[np.ix_(ri2, ci2)] = True
    # clutter
    m = (np.nan_to_num(top, nan=0) > clutter_z) & ~claimed
    gx, gy = np.meshgrid(xc, yc)
    m &= Path(poly).contains_points(np.c_[gx.ravel(), gy.ravel()], radius=-0.4).reshape(ny, nx)   # off the walls by 0.2 m
    m = ndimage.binary_opening(m, np.ones((2, 2)))
    lab, n = ndimage.label(m, np.ones((3, 3)))
    nclut, skipped = 0, []
    for k in range(1, n + 1):
        comp = lab == k
        area = comp.sum() * G * G
        if area < clutter_area or cnt[comp].sum() / comp.sum() < 25:
            continue
        if area > clutter_max:
            rr, cc = np.nonzero(comp)
            skipped.append({"box": [round(float(xc[cc].min()), 2), round(float(xc[cc].max()), 2), round(float(yc[rr].min()), 2),
                                    round(float(yc[rr].max()), 2)], "area_m2": round(area, 2)})
            continue
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (cx, cy), (w, hh), ang = cv2.minAreaRect(np.vstack(cnts))
        cx, cy = org[0] + (cx + 0.5) * G, org[1] + (cy + 0.5) * G
        w, hh = w * G + G, hh * G + G
        if w < hh:
            w, hh, ang = hh, w, ang + 90
        ang = ((ang + 90) % 180) - 90
        hz = float(np.nanpercentile(top[comp], 90))
        nclut += 1
        out.append({"name": f"clutter_{nclut:02d}", "kind": "clutter", "center": [round(cx, 3), round(cy, 3)],
                    "size": [round(w, 3), round(hh, 3), round(hz, 3)], "yaw_deg": round(float(ang), 1), "area_m2": round(area, 3),
                    "pile": subgrid(top, xc, yc, (cx, cy), (w, hh), float(ang), clutter_z)})
    ducts = []
    if a.ducts:
        for d in json.load(open(a.ducts))["ducts"]:
            dia = float(np.clip(d["height_p97_m"], 0.15, 0.45))
            ducts.append({"id": d["id"], "diameter": round(dia, 3), "length_m": d["length_m"], "polylines": d["polylines"]})
    json.dump({"source": {"list": os.path.basename(a.list), "params": vars(a)}, "objects": out, "ducts": ducts,
               "clutter_too_large": skipped},
              open(os.path.join(a.out, "objects.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 20))
    ax.imshow(top, origin="lower", extent=[org[0], org[0] + nx * G, org[1], org[1] + ny * G], cmap="turbo", vmin=0, vmax=2.4,
              interpolation="nearest", alpha=0.55)
    pp = np.vstack([poly, poly[:1]]); ax.plot(pp[:, 0], pp[:, 1], "k-", lw=1)
    for pl in spec["pillars"]:
        x0, x1, y0, y1 = pl["box"]; ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color="0.3")
    col = {"desk_block": "b", "cabinet": "r", "unit": "darkred", "shelf": "g", "partition": "k", "boxes": "saddlebrown",
           "duct_roll": "c", "clutter": "0.4"}
    for r in out:
        if r["kind"] == "duct_roll":
            ax.add_patch(plt.Circle(r["center"], r["radius"], fill=False, color="c", lw=1.5))
        else:
            b = cv2.boxPoints(((r["center"][0], r["center"][1]), (r["size"][0], r["size"][1]), r["yaw_deg"])); b = np.vstack([b, b[:1]])
            ax.plot(b[:, 0], b[:, 1], "-", color=col[r["kind"]], lw=1.5 if r["kind"] != "clutter" else 0.8)
        if r["kind"] != "clutter":
            ax.text(r["center"][0], r["center"][1], f"{r['name']}\n{r['size'][2]:.2f} m", fontsize=6.5, ha="center", va="center",
                    color=col[r["kind"]], weight="bold")
    for d in ducts:
        for ln in d["polylines"]:
            ln = np.array(ln); ax.plot(ln[:, 0], ln[:, 1], "-", color="silver", lw=d["diameter"] * 28, solid_capstyle="round", alpha=0.8)
    ax.set_aspect("equal"); ax.grid(True, lw=0.3)
    ax.set_title(f"{sum(r['kind'] != 'clutter' for r in out)} listed objects, {nclut} clutter boxes (grey), {len(ducts)} ducts (silver); pillars dark")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "plan_fit.png"), dpi=70)
    print(json.dumps([(r["name"], r["size"], r.get("desk_top_z"), r.get("levels"), r.get("front")) for r in out if r["kind"] != "clutter"], indent=0))
    for sk in skipped:
        x0, x1, y0, y1 = sk["box"]; ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "m--", lw=1)
    fig.savefig(os.path.join(a.out, "plan_fit.png"), dpi=70)
    print("clutter", nclut, "ducts", len(ducts), "too large (magenta, not modelled):", skipped)


if __name__ == "__main__":
    main()
