"""Hall v1 layout: the numbers the Blender script ``blender/b2_hall_v1.py`` builds the hall from.

    ~/miniforge3/envs/rsim/bin/python scripts/scene/hall_v1_layout.py \
        --spec <scene_spec.json> --out <hall_v1_layout.json> [--fig <layout.png>]

Reads ``scene_spec.json`` (B1: floor frame F, objects) and the pcd itself (to measure what B1 did not fit:
the wall behind the curtains, the curtain profile and its bottom edge, the pilasters, the panel, the floor and
ceiling height fields). Everything is written in the floor frame F of ``scene_spec`` (metres).

How each part is measured (points of the pcd moved to F; "room frame" (a, b) = F rotated by the dominant wall
direction, so that the walls are axis-parallel):

- **outline**: the room's wall outline is a rectilinear polygon. Its *topology* (the order of the edges and which
  side each lies on) is written below by hand from the top-view slices (``NOMINAL_OUTLINE``); the *position* of
  every edge is measured: the median offset of the points within +-0.2 m of the nominal line, in the height band
  of the edge (0.02-0.30 m behind the curtains, where only the wall shows under them; 0.05-1.0 m elsewhere),
  leaving 0.25 m at each end. An edge without 30 such points keeps its nominal value (flagged). Doors are closed.
- **lean** (as-mapped only): north and south walls: robust line fit of offset vs height (0.3-6.0 m, the panel
  excluded) -> lean in degrees, top away from the room positive. The walls behind the curtains are hidden above
  0.4 m, so they get the mean of north and south (an assumption, flagged).
- **curtains** (west and east): profile = median offset per 5 cm along the wall of the points 1.0-2.5 m high in
  the curtain zone, gaps interpolated, lightly smoothed (this keeps the ~1 m folds and the bulges round the
  pilasters); lean = slope of (offset - profile) vs height over 0.6-5.5 m; bottom edge = lowest height where the
  point density in the curtain zone reaches 30 % of its density at 0.8-1.5 m.
- **pilasters**: on the curtain sides, clusters of points 0.02-0.30 m high that stand 0.3 m or more in front of
  the wall: along-wall extent and the face offset.
- **panel** (north wall, 1.9-4.4 m): extent and face offset from points 2.2-4.0 m high in front of the wall. The
  two B1 "wall_panel" surfaces (S098, S134) are the same panel seen twice (5 cm apart); one box.
- **floor height field** (as-mapped): median height of the floor-band points (|z| < 0.12 m) in 0.5 m cells
  (>= 15 points), empty cells filled from the nearest filled one, Gaussian-smoothed (sigma 1 cell).
- **ceiling height field**: median height of the points above 6.3 m in 0.5 m cells (>= 10 points), filled the same
  way; "flat" quantises it to two levels (the lower grid and the coffers, split at the midpoint of the two modes).
- **objects**: B1 objects that stand on the floor (bottom below 1.0 m), are not ceiling fixtures or outside the
  room, and are not curtain fragments (centre within 0.3 m of a curtain and bottom above 0.25 m). Everything
  above 1.0 m (lamps, ceiling boxes, wall-mounted items) is dropped. Boxes whose bottom is 0.2-1.0 m up are
  tables or shelves whose legs the lidar did not resolve; the Blender script gives them four thin legs
  (an assumption, flagged in the USD).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess

import numpy as np

PCD = os.path.expanduser("~/Dataset/Learning_based_io/track/kd_1111_v1/kd_1111_v1.pcd")

# Rectilinear outline in the room frame (a, b), counter-clockwise, as a list of (axis, nominal, side, kind):
# an edge lies on the line a = nominal ('a') or b = nominal ('b'); consecutive edges alternate. kind:
# 'curtain_wall' = wall behind a curtain (measured in the low band), 'wall' = plain wall.
# Corners are the intersections of consecutive edge lines. Nominal values from the 2026-11-23 top-view slices.
NOMINAL_OUTLINE = [
    ("b", -3.78, "south", "wall"),          # SW corner -> door (closed) -> 3.4
    ("a", 3.45, "south", "wall"),           # jog down
    ("b", -6.20, "south", "wall"),
    ("a", 6.00, "south", "wall"),
    ("b", -6.40, "south", "wall"),
    ("a", 7.60, "south", "wall"),           # pilaster / niche into the room
    ("b", -5.50, "south", "wall"),
    ("a", 8.60, "south", "wall"),
    ("b", -6.40, "south", "wall"),
    ("a", 10.50, "south", "wall"),
    ("b", -6.20, "south", "wall"),
    ("a", 12.70, "south", "wall"),          # jog up
    ("b", -3.78, "south", "wall"),
    ("a", 18.45, "east", "curtain_wall"),   # east wall behind the curtain
    ("b", 19.65, "north", "wall"),
    ("a", -2.20, "west", "curtain_wall"),   # west wall behind the curtain
]


def git_state(path):
    try:
        c = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return c, bool(d)
    except Exception:
        return None, None


def fill_nearest(grid, valid):
    from scipy.ndimage import distance_transform_edt

    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return grid[tuple(idx)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default="")
    args = ap.parse_args()

    import open3d as o3d
    from matplotlib.path import Path
    from scipy.ndimage import gaussian_filter, median_filter

    spec = json.load(open(args.spec))
    T = np.array(spec["frames"]["T_floor_from_map"])
    P = np.asarray(o3d.io.read_point_cloud(PCD).points)
    P = P @ T[:3, :3].T + T[:3, 3]
    phi = math.radians(spec["frames"]["dominant_wall_normal_deg_mod90"] - 90.0)
    e1 = np.array([math.cos(phi), math.sin(phi)])
    e2 = np.array([-math.sin(phi), math.cos(phi)])
    a = P[:, :2] @ e1
    b = P[:, :2] @ e2
    z = P[:, 2]
    AB = np.c_[a, b]

    def to_F(ab):
        ab = np.asarray(ab, float)
        return ab[..., :1] * e1 + ab[..., 1:2] * e2

    out = {"schema": "racing-isaac-sim/hall_v1_layout v0.1", "frame": "floor frame F of scene_spec (m)",
           "room_frame": {"phi_deg": math.degrees(phi), "e1": e1.tolist(), "e2": e2.tolist(),
                          "note": "a = p_xy . e1, b = p_xy . e2"},
           "flags": []}

    # ------------------------------------------------------------------ outline edges
    n = len(NOMINAL_OUTLINE)
    nominal = [e[1] for e in NOMINAL_OUTLINE]
    fitted = list(nominal)
    edge_info = []
    for it in range(2):  # second pass uses the fitted neighbours for the edge extents
        edge_info = []
        for i, (ax, nom, side, kind) in enumerate(NOMINAL_OUTLINE):
            lo_n, hi_n = fitted[i - 1], fitted[(i + 1) % n]
            s0, s1 = sorted((lo_n, hi_n))
            s0, s1 = s0 + 0.25, s1 - 0.25
            off = a if ax == "a" else b
            along = b if ax == "a" else a
            zlo, zhi = (0.02, 0.30) if kind == "curtain_wall" else (0.05, 1.0)
            m = (np.abs(off - nom) < 0.2) & (along > s0) & (along < s1) & (z > zlo) & (z < zhi)
            if kind == "curtain_wall":
                # only the outer half: the pilaster faces and the curtain hem stand in front
                outward = 1.0 if (ax == "a" and nom > 8) else -1.0
                m &= (off - nom) * outward > -0.12
            cnt = int(m.sum())
            val = float(np.median(off[m])) if cnt >= 30 else nom
            if cnt < 30 and it == 1:
                out["flags"].append(f"edge {i} ({side}, {ax}={nom}) kept nominal: {cnt} points")
            fitted[i] = val
            edge_info.append({"i": i, "axis": ax, "nominal": nom, "fitted": val, "side": side, "kind": kind,
                              "n_points": cnt, "band_z": [zlo, zhi],
                              "spread_p10_p90": [float(np.percentile(off[m] - val, 10)), float(np.percentile(off[m] - val, 90))] if cnt else None})
    # corners: edge i-1 and edge i meet
    corners_ab = []
    for i in range(n):
        p, q = NOMINAL_OUTLINE[i - 1], NOMINAL_OUTLINE[i]
        assert p[0] != q[0]
        av = fitted[i - 1] if p[0] == "a" else fitted[i]
        bv = fitted[i - 1] if p[0] == "b" else fitted[i]
        corners_ab.append((av, bv))
    # edge i runs from corner i to corner i+1
    corners_ab = np.array(corners_ab)
    sgn = 0.5 * np.sum(corners_ab[:, 0] * np.roll(corners_ab[:, 1], -1) - np.roll(corners_ab[:, 0], -1) * corners_ab[:, 1])
    assert sgn > 0, "outline must be counter-clockwise"
    outline_F = to_F(corners_ab)
    room_path = Path(corners_ab)
    out["outline"] = {
        "corners_F": outline_F.tolist(), "corners_ab": corners_ab.tolist(), "area_m2": float(sgn),
        "edges": edge_info,
        "note": "counter-clockwise; edge i runs from corner i to corner i+1; room interior on the left",
    }

    def edge_of(side, kind=None):
        return [e for e in edge_info if e["side"] == side and (kind is None or e["kind"] == kind)]

    west = edge_of("west")[0]
    east = edge_of("east")[0]
    north = edge_of("north")[0]
    south_edges = edge_of("south")

    # ------------------------------------------------------------------ floor height field
    fb = np.abs(z) < 0.12
    x0, y0 = AB[fb].min(axis=0) - 1.0
    x1, y1 = AB[fb].max(axis=0) + 1.0
    cell = 0.5
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))

    def cell_median(mask, min_n):
        ia = np.clip(((a[mask] - x0) / cell).astype(int), 0, nx - 1)
        ib = np.clip(((b[mask] - y0) / cell).astype(int), 0, ny - 1)
        key = ia * ny + ib
        order = np.argsort(key)
        key, zz = key[order], z[mask][order]
        G = np.full(nx * ny, np.nan)
        cnt = np.zeros(nx * ny, int)
        uk, st, ct = np.unique(key, return_index=True, return_counts=True)
        for k, s, c in zip(uk, st, ct):
            cnt[k] = c
            if c >= min_n:
                G[k] = np.median(zz[s:s + c])
        return G.reshape(nx, ny), cnt.reshape(nx, ny)

    Fz, Fn = cell_median(fb, 15)
    valid = np.isfinite(Fz)
    Fz_f = gaussian_filter(fill_nearest(np.where(valid, Fz, 0.0), valid), 1.0)
    ca = x0 + (np.arange(nx) + 0.5) * cell
    cb = y0 + (np.arange(ny) + 0.5) * cell
    CA, CB = np.meshgrid(ca, cb, indexing="ij")
    inside = room_path.contains_points(np.c_[CA.ravel(), CB.ravel()]).reshape(nx, ny)
    vin = Fz_f[inside & valid]
    out["floor_heightfield"] = {
        "grid": "room frame (a, b): value [i][j] at a = a0 + (i + 0.5) * cell, b = b0 + (j + 0.5) * cell",
        "a0": float(x0), "b0": float(y0), "cell": cell, "nx": nx, "ny": ny,
        "z": np.round(Fz_f, 4).tolist(), "measured": valid.tolist(),
        "stats_inside_measured": {"p5": float(np.percentile(vin, 5)), "median": float(np.median(vin)),
                                  "p95": float(np.percentile(vin, 95)), "min": float(vin.min()), "max": float(vin.max())},
    }
    from scipy.interpolate import RegularGridInterpolator

    floor_at = RegularGridInterpolator((ca, cb), Fz_f, bounds_error=False, fill_value=None)

    # ------------------------------------------------------------------ ceiling height field
    cm = z > 6.3
    Cz, Cn = cell_median(cm, 10)
    cvalid = np.isfinite(Cz)
    Cz_f = fill_nearest(np.where(cvalid, Cz, 0.0), cvalid)
    cin = Cz_f[inside]
    lo_mode = float(np.median(cin[cin < 6.72]))
    hi_mode = float(np.median(cin[cin >= 6.72]))
    split = 0.5 * (lo_mode + hi_mode)
    out["ceiling_heightfield"] = {
        "grid": "same grid as floor_heightfield", "a0": float(x0), "b0": float(y0), "cell": cell, "nx": nx, "ny": ny,
        "z": np.round(Cz_f, 4).tolist(), "measured": cvalid.tolist(),
        "levels_flat": {"low": lo_mode, "high": hi_mode, "split": split,
                        "share_high_inside": float((cin >= split).mean())},
        "stats_inside": {"p5": float(np.percentile(cin, 5)), "median": float(np.median(cin)), "p95": float(np.percentile(cin, 95))},
    }

    # ------------------------------------------------------------------ wall lean (north, south)
    def lean_fit(offset_into_room, zz):
        """offset into the room vs height -> lean deg (top away from the room +)."""
        k = 0.0
        c = np.median(offset_into_room)
        for w in (0.25, 0.10, 0.06):
            r = offset_into_room - (c + k * zz)
            m = np.abs(r) < w
            if m.sum() < 50:
                break
            A = np.c_[np.ones(m.sum()), zz[m]]
            c, k = np.linalg.lstsq(A, offset_into_room[m], rcond=None)[0]
        return float(math.degrees(math.atan(-k))), int(m.sum()), float(c)

    # north: wall at b = fitted, room at smaller b; offset into room = fitted - b
    panel = None
    mN = (np.abs(b - north["fitted"]) < 0.4) & (a > corners_ab[:, 0].min() + 0.5) & (a < corners_ab[:, 0].max() - 0.5)
    # panel: points 2.2-4.0 m high in front of the north wall by 0.3-1.2 m
    mp = (z > 2.2) & (z < 4.0) & (north["fitted"] - b > 0.3) & (north["fitted"] - b < 1.2) & (a > 0) & (a < 17)
    if mp.sum() > 200:
        pa0, pa1 = np.percentile(a[mp], [1, 99])
        face = float(np.median(b[mp]))
        mz = (np.abs(b - face) < 0.12) & (a > pa0) & (a < pa1) & (z > 1.0) & (z < 5.5)
        pz0, pz1 = np.percentile(z[mz], [1, 99])
        panel = {"a_range": [float(pa0), float(pa1)], "b_face": face, "b_wall": north["fitted"],
                 "z_range": [float(pz0), float(pz1)], "n_points": int(mp.sum()),
                 "depth_m": float(north["fitted"] - face)}
    out["panel"] = panel
    mNl = mN & (z > 0.3) & (z < 6.0)
    if panel:
        mNl &= ~((a > panel["a_range"][0] - 0.3) & (a < panel["a_range"][1] + 0.3) & (z > 1.6) & (z < 4.7))
    leanN, nN, _ = lean_fit(north["fitted"] - b[mNl], z[mNl])
    offs, zs = [], []
    for e in south_edges:
        if e["axis"] != "b":
            continue
        i = e["i"]
        s0, s1 = sorted((corners_ab[i][0], corners_ab[(i + 1) % n][0]))
        m = (np.abs(b - e["fitted"]) < 0.4) & (a > s0 + 0.3) & (a < s1 - 0.3) & (z > 0.3) & (z < 6.0)
        offs.append(b[m] - e["fitted"])     # room at larger b
        zs.append(z[m])
    leanS, nS, _ = lean_fit(np.concatenate(offs), np.concatenate(zs))
    lean_cw = 0.5 * (leanN + leanS)
    out["lean_deg"] = {"north": leanN, "south": leanS, "east": lean_cw, "west": lean_cw,
                       "n_points": {"north": nN, "south": nS},
                       "note": "top away from the room +. East and west walls are hidden by the curtains above 0.4 m: "
                               "they get the mean of north and south (assumption)."}
    out["flags"].append("east/west wall lean = mean of north/south (walls hidden behind curtains)")

    # ------------------------------------------------------------------ curtains, pilasters
    curtains, pilasters = [], []
    for e in (west, east):
        wall = e["fitted"]
        into = 1.0 if e["side"] == "west" else -1.0          # +a is into the room on the west side
        i = e["i"]
        s0, s1 = sorted((corners_ab[i][1], corners_ab[(i + 1) % n][1]))
        off = (a - wall) * into                              # offset into the room from the wall
        zone = (off > 0.15) & (off < 1.3) & (b > s0) & (b < s1)
        mm = zone & (z > 1.0) & (z < 2.5)
        bins = np.arange(s0, s1 + 1e-9, 0.05)
        idx = np.digitize(b[mm], bins) - 1
        prof = np.full(len(bins) - 1, np.nan)
        for k in range(len(prof)):
            v = off[mm][idx == k]
            if len(v) >= 5:
                prof[k] = np.median(v)
        bc = 0.5 * (bins[:-1] + bins[1:])
        ok = np.isfinite(prof)
        prof_f = np.interp(bc, bc[ok], prof[ok])
        prof_s = gaussian_filter(median_filter(prof_f, 3, mode="nearest"), 1.0, mode="nearest")
        # lean: residual vs profile over 0.6-5.5 m
        ml = zone & (z > 0.6) & (z < 5.5)
        pr = np.interp(b[ml], bc, prof_s)
        res = off[ml] - pr
        keep = np.abs(res) < 0.6
        k_lean = 0.0
        for w in (0.4, 0.15, 0.08):
            r = res - k_lean * (z[ml] - 1.75)
            kk = keep & (np.abs(r) < w)
            k_lean = float(np.linalg.lstsq((z[ml][kk] - 1.75)[:, None], res[kk], rcond=None)[0][0])
        lean_deg = math.degrees(math.atan(-k_lean))     # offset into room shrinking with height = top away
        # bottom edge: density in the curtain zone (within 0.15 m of the profile) by height
        mb = zone & (z > -0.1) & (z < 1.6)
        rb = off[mb] - (np.interp(b[mb], bc, prof_s) + k_lean * (z[mb] - 1.75))
        zb = z[mb][np.abs(rb) < 0.15]
        hz, ez = np.histogram(zb, bins=np.arange(-0.1, 1.61, 0.02))
        ref = np.median(hz[(ez[:-1] >= 0.8) & (ez[:-1] < 1.5)])
        above = np.flatnonzero(hz >= 0.3 * ref)
        # the lowest bin from which the density stays above 30 % up to 0.8 m
        zbot = None
        for j in above:
            if np.all(hz[j:np.searchsorted(ez, 0.8)] >= 0.3 * ref):
                zbot = float(ez[j])
                break
        floor_near = float(np.median(floor_at(np.c_[np.full(len(bc), wall + into * 0.4), bc])))
        fold = prof_s - gaussian_filter(prof_s, 20, mode="nearest")     # minus the ~1 m-and-longer trend
        sp = np.abs(np.fft.rfft(fold - fold.mean()))
        fr = np.fft.rfftfreq(len(fold), 0.05)
        band = (fr > 0.4) & (fr < 3.0)
        period = float(1.0 / fr[band][np.argmax(sp[band])])
        curtains.append({
            "side": e["side"], "wall_edge": i, "wall_axis_value": wall, "into_room_sign_a": into,
            "b_samples": bc.tolist(), "offset_from_wall": np.round(prof_s, 4).tolist(),
            "profile_note": "offset into the room from the fitted wall line at 1.0-2.5 m height, per 5 cm along b",
            "offset_median": float(np.median(prof_s)), "offset_p5_p95": [float(np.percentile(prof_s, 5)), float(np.percentile(prof_s, 95))],
            "fold_std_m": float(fold.std()), "fold_period_m": period,
            "lean_deg": lean_deg, "lean_ref_height": 1.75, "n_lean_points": int(kk.sum()),
            "bottom_z_abs": zbot, "floor_z_near_wall": floor_near,
            "bottom_above_local_floor": None if zbot is None else zbot - floor_near,
        })
        # pilasters: low points standing 0.3 m or more in front of the wall
        mp_ = (z > 0.02) & (z < 0.30) & (off > 0.3) & (off < 1.0) & (b > s0) & (b < s1)
        hb, eb = np.histogram(b[mp_], bins=np.arange(s0, s1 + 1e-9, 0.1))
        on = hb >= max(8, 0.2 * np.percentile(hb[hb > 0], 90)) if (hb > 0).any() else np.zeros_like(hb, bool)
        runs, j = [], 0
        while j < len(on):
            if on[j]:
                k = j
                while k + 1 < len(on) and on[k + 1]:
                    k += 1
                runs.append((eb[j], eb[k + 1]))
                j = k + 1
            else:
                j += 1
        merged = []
        for r0, r1 in runs:                              # join runs less than 0.6 m apart
            if merged and r0 - merged[-1][1] < 0.6:
                merged[-1] = (merged[-1][0], r1)
            else:
                merged.append((r0, r1))
        for r0, r1 in merged:
            if r1 - r0 < 0.2 or r0 < s0 + 0.5 or r1 > s1 - 0.5:   # too short, or the room corner
                continue
            mr = mp_ & (b > r0) & (b < r1)
            face = float(np.median(off[mr]))
            pilasters.append({"side": e["side"], "b_range": [float(r0), float(r1)], "face_offset": face,
                              "a_wall": wall, "a_face": wall + into * face, "n_points": int(mr.sum())})
    out["curtains"] = curtains
    out["pilasters"] = pilasters

    # ------------------------------------------------------------------ objects
    def near_curtain(ab_c):
        for c in curtains:
            off_c = (ab_c[0] - c["wall_axis_value"]) * c["into_room_sign_a"]
            pr = np.interp(ab_c[1], c["b_samples"], c["offset_from_wall"])
            if abs(off_c - pr) < 0.3 and c["b_samples"][0] - 0.3 < ab_c[1] < c["b_samples"][-1] + 0.3:
                return True
        return False

    def dist_outline(p):
        q0, q1 = corners_ab, np.roll(corners_ab, -1, axis=0)
        d = q1 - q0
        t = np.clip(np.sum((p - q0) * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
        return float(np.min(np.linalg.norm(q0 + t[:, None] * d - p, axis=1)))

    kept, dropped = [], {}
    for o in spec["objects"]:
        cls = o["class"]
        if o["primitive"] == "box":
            bx = o["box"]
            c = np.array(bx["center"])
            zr = (c[2] - bx["size"][2] / 2, c[2] + bx["size"][2] / 2)
        else:
            cy = o["cylinder"]
            c = np.array(cy["center_xy"] + [0.0])
            zr = tuple(cy["z_range"])
        ab_c = np.array([c[:2] @ e1, c[:2] @ e2])
        reason = None
        if cls.startswith("outside_"):
            reason = "outside"
        elif cls == "ceiling_fixture":
            reason = "ceiling_fixture"
        elif zr[0] >= 1.0:
            reason = "bottom_above_1m"
        elif not room_path.contains_point(ab_c) and dist_outline(ab_c) > 0.6:
            reason = "outside_outline"
        elif zr[0] > 0.25 and near_curtain(ab_c):
            reason = "curtain_fragment"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        fl = float(floor_at([ab_c])[0])
        item = {"id": o["id"], "class": cls, "primitive": o["primitive"], "z_range_abs": [float(zr[0]), float(zr[1])],
                "floor_z_at_centre": fl, "material": o["material"]["suggested"],
                "legs": bool(0.2 <= zr[0] < 1.0 and o["primitive"] == "box"),
                "on_floor": bool(zr[0] < 0.2)}
        if o["primitive"] == "box":
            item["box"] = {"center_xy": c[:2].tolist(), "size_xy": o["box"]["size"][:2], "yaw_deg": o["box"]["yaw_deg"]}
            # B1 boxes are the min-area rectangles of whole clusters (outliers included, residual p95 up to
            # 0.5 m); shrink the footprint to the 3-97 % extents of the points inside it (box frame)
            yaw = math.radians(o["box"]["yaw_deg"])
            R2 = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
            q = (P[:, :2] - c[:2]) @ R2.T
            sx, sy = o["box"]["size"][:2]
            mi = (np.abs(q[:, 0]) < sx / 2 + 0.03) & (np.abs(q[:, 1]) < sy / 2 + 0.03) & (z > max(zr[0], 0.05) - 0.02) & (z < zr[1] + 0.02)
            if mi.sum() >= 20:
                lo = np.percentile(q[mi], 3, axis=0)
                hi = np.percentile(q[mi], 97, axis=0)
                cxy = c[:2] + ((lo + hi) / 2) @ R2
                item["box_refit"] = {"center_xy": cxy.tolist(), "size_xy": np.maximum(hi - lo, 0.05).tolist(),
                                     "yaw_deg": o["box"]["yaw_deg"], "n_points": int(mi.sum()),
                                     "note": "3-97 % extents of the pcd points inside the B1 box"}
        else:
            item["cylinder"] = {"center_xy": c[:2].tolist(), "radius": o["cylinder"]["radius"]}
        kept.append(item)
    out["objects"] = kept
    out["objects_dropped"] = dropped
    out["flags"].append("objects with a bottom 0.2-1.0 m up get four 4 cm legs (assumption: tables/shelves)")
    out["flags"].append("object boxes shrunk to the 3-97 % point extents inside the B1 box (box_refit)")
    out["flags"].append("doors closed (door candidates of B1 not modelled)")
    out["flags"].append("ceiling fixtures (lamps, boxes, rings at 4-6.3 m) dropped; ceiling = height field of points above 6.3 m")

    c, d = git_state(os.path.dirname(os.path.abspath(__file__)))
    out["source"] = {"scene_spec": os.path.abspath(args.spec), "scene_spec_git_commit": spec["source"].get("git_commit"),
                     "pcd": PCD, "code": "scripts/scene/hall_v1_layout.py", "git_commit": c, "git_dirty": d}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    # summary print
    print("outline area %.1f m2, %d corners" % (sgn, n))
    for e in edge_info:
        print(f"  edge {e['i']:2d} {e['side']:6s} {e['axis']}={e['fitted']:7.3f} (nominal {e['nominal']:6.2f}) n={e['n_points']}")
    print("lean deg", {k: round(v, 3) for k, v in out["lean_deg"].items() if isinstance(v, float)})
    for c_ in curtains:
        print(f"  curtain {c_['side']}: offset median {c_['offset_median']:.3f} p5-95 {c_['offset_p5_p95']}, fold std "
              f"{c_['fold_std_m']:.3f} period {c_['fold_period_m']:.2f}, lean {c_['lean_deg']:.2f} deg, bottom abs "
              f"{c_['bottom_z_abs']} (floor {c_['floor_z_near_wall']:.3f})")
    for p in pilasters:
        print(f"  pilaster {p['side']} b {p['b_range'][0]:.2f}..{p['b_range'][1]:.2f} face offset {p['face_offset']:.3f} n={p['n_points']}")
    print("panel", panel)
    print("floor hf", out["floor_heightfield"]["stats_inside_measured"])
    print("ceiling", out["ceiling_heightfield"]["levels_flat"], out["ceiling_heightfield"]["stats_inside"])
    print("objects kept", len(kept), "dropped", dropped)

    if args.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 3, figsize=(27, 11))
        for A, (lo, hi), title in ((axs[0], (0.02, 0.30), "points 0.02-0.30 m"), (axs[1], (0.30, 2.0), "points 0.3-2.0 m")):
            m = (z > lo) & (z < hi)
            A.scatter(a[m], b[m], s=0.05, c="0.5")
            cc = np.vstack([corners_ab, corners_ab[:1]])
            A.plot(cc[:, 0], cc[:, 1], "b-", lw=1.5, label="wall outline (v1)")
            for c_ in curtains:
                pa = c_["wall_axis_value"] + c_["into_room_sign_a"] * np.array(c_["offset_from_wall"])
                A.plot(pa, c_["b_samples"], "r-", lw=1, label=f"curtain {c_['side']} (1.0-2.5 m profile)")
            for p in pilasters:
                A.add_patch(plt.Rectangle((min(p["a_wall"], p["a_face"]), p["b_range"][0]), abs(p["a_face"] - p["a_wall"]),
                                          p["b_range"][1] - p["b_range"][0], fill=False, ec="g", lw=1.5))
            for o in kept:
                if "box" in o:
                    bx = o["box"]
                    cxy = np.array(bx["center_xy"])
                    yaw = math.radians(bx["yaw_deg"])
                    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
                    sx, sy = bx["size_xy"]
                    q = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy], [-sx, -sy]]) / 2 @ R.T + cxy
                    qa = np.c_[q @ e1, q @ e2]
                    A.plot(qa[:, 0], qa[:, 1], "m-", lw=0.8)
            if panel:
                A.add_patch(plt.Rectangle((panel["a_range"][0], panel["b_face"]), panel["a_range"][1] - panel["a_range"][0],
                                          panel["b_wall"] - panel["b_face"], fill=False, ec="k", lw=1.5, ls="--"))
            A.set_aspect("equal")
            A.set_title(f"room frame (a, b), {title}; blue outline, red curtains, green pilasters, magenta objects, dashed panel")
            A.grid(alpha=0.3)
        h = axs[2].imshow(np.where(inside, Fz_f, np.nan).T * 100, origin="lower", extent=(x0, x0 + nx * cell, y0, y0 + ny * cell),
                          cmap="RdBu_r", vmin=-8, vmax=8)
        axs[2].plot(*np.vstack([corners_ab, corners_ab[:1]]).T, "k-", lw=1)
        plt.colorbar(h, ax=axs[2], shrink=0.7, label="floor height [cm] (as-mapped height field)")
        axs[2].set_title("floor height field (smoothed 0.5 m cell medians)")
        axs[2].set_aspect("equal")
        plt.tight_layout()
        plt.savefig(args.fig, dpi=60)
        print("FIG", args.fig)


if __name__ == "__main__":
    main()
