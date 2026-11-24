"""Figures for scene_spec.json (top views, residual maps, floor flatness, perspective views).

    ~/miniforge3/envs/rsim/bin/python scripts/scene/plot_scene_spec.py \
        --spec <results>/scene_spec.json --labels <scratch>/point_labels.npz --outdir <results>/figs
"""
import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402
from scipy.stats import binned_statistic_2d  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--outdir", required=True)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
spec = json.load(open(args.spec))
L = np.load(args.labels)
P, dmin, powner, oowner, lab = L["P"], L["dmin"], L["plane_owner"], L["obj_owner"], L["lab"]
focus = spec["focus_height_m"]
surf = spec["surfaces"]
objs = spec["objects"]

CLS_COL = {
    "wall": "tab:blue", "wall_jog": "tab:cyan", "furniture_face": "tab:orange", "furniture_top": "gold",
    "ceiling": "tab:purple", "ceiling_vertical": "violet", "ceiling_slanted": "plum",
    "vertical_misc": "tab:olive", "horizontal_misc": "khaki", "slanted_misc": "tan",
    "furniture": "tab:red", "small_object": "salmon", "ceiling_fixture": "magenta", "tall_object": "tab:brown",
}


def point_class():
    cls = np.full(len(P), "unassigned", dtype=object)
    cls[lab == -3] = "floor"
    cls[lab == -2] = "floor_reflection"
    for k, s in enumerate(surf):
        cls[powner == k] = s["class"]
    for k, o in enumerate(objs):
        cls[oowner == k] = o["class"].replace("outside_", "")
    return cls


cls = point_class()


def draw_prims(ax, zlo, zhi):
    for s in surf:
        z0, z1 = s["z_range_m"]
        if z1 < zlo or z0 > zhi or not s["polygon"]:
            continue
        poly = np.array(s["polygon"][0])
        c = CLS_COL.get(s["class"], "k")
        if s["orientation"] == "vertical":
            ax.plot(poly[:, 0], poly[:, 1], "-", color=c, lw=1.2)
        else:
            ax.add_patch(Polygon(poly[:, :2], closed=True, fill=False, ec=c, lw=0.8))
    for o in objs:
        lo, hi = (o["cylinder"]["z_range"] if o["primitive"] == "cylinder" else
                  [o["box"]["center"][2] - o["box"]["size"][2] / 2, o["box"]["center"][2] + o["box"]["size"][2] / 2])
        if hi < zlo or lo > zhi:
            continue
        c = CLS_COL.get(o["class"].replace("outside_", ""), "k")
        if o["primitive"] == "cylinder":
            ax.add_patch(Circle(o["cylinder"]["center_xy"], o["cylinder"]["radius"], fill=False, ec=c, lw=1))
        else:
            b = o["box"]
            yaw = np.radians(b["yaw_deg"])
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            cc = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array(b["size"][:2]) / 2
            ax.add_patch(Polygon(cc @ R.T + b["center"][:2], closed=True, fill=False, ec=c, lw=1))
    for dct in spec["door_candidates"]:
        s = next(x for x in surf if x["id"] == dct["wall"])
        o = np.array(s["frame"]["origin"]); u = np.array(s["frame"]["u"])
        a, b = o + dct["u_range"][0] * u, o + dct["u_range"][1] * u
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color="lime", lw=4)


def top_view(zlo, zhi, fn, title):
    fig, ax = plt.subplots(figsize=(14, 15))
    m = (P[:, 2] >= zlo) & (P[:, 2] < zhi) & (lab != -3) & (lab != -2)
    for c in np.unique(cls[m]):
        mm = m & (cls == c)
        col = "0.6" if c == "unassigned" else CLS_COL.get(c, "k")
        ax.scatter(P[mm, 0], P[mm, 1], s=0.2, c=col, label=f"{c} ({mm.sum()})", rasterized=True)
    draw_prims(ax, zlo, zhi)
    if spec["floor"]["polygon"]:
        fp = np.array(spec["floor"]["polygon"][0])
        ax.plot(np.r_[fp[:, 0], fp[0, 0]], np.r_[fp[:, 1], fp[0, 1]], "k--", lw=0.8, label="floor outline")
    ax.set_aspect("equal"); ax.grid(True, lw=0.3)
    ax.legend(markerscale=20, fontsize=8, loc="upper left")
    ax.set_title(title); ax.set_xlabel("x_F [m]"); ax.set_ylabel("y_F [m]")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, fn), dpi=110); plt.close(fig)


top_view(spec["floor_fit"]["floor_band_points"]["n"] and 0.0, focus,
         "fig_top_below_focus.png", f"Floor frame, points {0}-{focus} m above floor (floor removed), primitives outlined; green = door candidates")
top_view(focus, 20, "fig_top_above_focus.png", f"Floor frame, points above {focus} m")

# residual map and histograms
valid = lab != -2
fig, ax = plt.subplots(1, 2, figsize=(26, 13))
for a, (lo, hi) in zip(ax, [(-0.5, focus), (focus, 20)]):
    m = valid & (P[:, 2] >= lo) & (P[:, 2] < hi)
    order = np.argsort(dmin[m])
    sc = a.scatter(P[m, 0][order], P[m, 1][order], s=0.2, c=np.clip(dmin[m][order], 0, 0.15), cmap="turbo", rasterized=True)
    a.set_aspect("equal"); a.grid(True, lw=0.3); a.set_title(f"distance to nearest primitive, h in [{lo}, {hi}) m")
    plt.colorbar(sc, ax=a, label="m (clipped at 0.15)")
fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig_residual_map.png"), dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
bins = np.linspace(0, 0.3, 121)
for lo, hi, lb in [(-0.5, focus, f"below {focus} m"), (focus, 20, f"above {focus} m")]:
    m = valid & (P[:, 2] >= lo) & (P[:, 2] < hi)
    ax[0].hist(dmin[m], bins=bins, histtype="step", lw=1.5, density=True,
               label=f"{lb}: median {np.median(dmin[m]) * 100:.1f} cm, p95 {np.percentile(dmin[m], 95) * 100:.1f} cm")
ax[0].set_xlabel("point to nearest primitive [m]"); ax[0].legend(); ax[0].set_yscale("log")
rows = []
for s in surf:
    r = s["residual"]["all"]
    rows.append((s["class"], r["median_m"], r["p95_m"], s["n_points"]))
for o in objs:
    r = o["residual"]["all"]
    rows.append((o["class"].replace("outside_", ""), r["median_m"], r["p95_m"], o["n_points"]))
cl_names = sorted(set(r[0] for r in rows))
for i, c in enumerate(cl_names):
    rr = np.array([(r[1], r[2], r[3]) for r in rows if r[0] == c])
    ax[1].scatter(np.full(len(rr), i), rr[:, 1] * 100, s=np.clip(rr[:, 2] / 200, 3, 200), c=CLS_COL.get(c, "k"), alpha=0.6)
ax[1].set_xticks(range(len(cl_names))); ax[1].set_xticklabels(cl_names, rotation=45, ha="right")
ax[1].set_ylabel("own-point residual p95 [cm] (marker size ~ points)"); ax[1].grid(True, lw=0.3)
fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig_residual_hist.png"), dpi=110); plt.close(fig)

# floor flatness (floor frame)
fm = lab == -3
st = binned_statistic_2d(P[fm, 0], P[fm, 1], P[fm, 2], "median", bins=[np.arange(-6, 26, 0.5), np.arange(-12, 22, 0.5)])
ct = binned_statistic_2d(P[fm, 0], P[fm, 1], None, "count", bins=[st.x_edge, st.y_edge]).statistic
z = np.where(ct >= 20, st.statistic, np.nan)
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(z.T * 100, origin="lower", extent=[st.x_edge[0], st.x_edge[-1], st.y_edge[0], st.y_edge[-1]], cmap="RdBu_r", vmin=-8, vmax=8)
plt.colorbar(im, ax=ax, label="median floor-point height above the fitted floor plane [cm] (0.5 m cells, >= 20 pts)")
ax.set_aspect("equal"); ax.set_title(f"Floor flatness, floor frame (tilt removed: {spec['frames']['floor_tilt_deg']:.2f} deg)")
fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig_floor_flatness.png"), dpi=110); plt.close(fig)


# wall elevations: points near each big wall in its (u, v) frame, coloured by offset into the room
big = sorted([s for s in surf if s["class"] == "wall" and s["fit_pass"] == "fine"], key=lambda s: -s["area_m2"])[:8]
fig, axs = plt.subplots(len(big), 1, figsize=(18, 3.2 * len(big)))
for a, s in zip(np.atleast_1d(axs), big):
    o = np.array(s["frame"]["origin"]); u = np.array(s["frame"]["u"]); v = np.array(s["frame"]["v"])
    nin = np.array(s["normal_into_room"])
    q = P - o
    uu, vv, off = q @ u, P[:, 2], q @ nin  # vertical axis: height above floor
    u0, u1 = s["uv_range"][0] - 0.5, s["uv_range"][1] + 0.5
    m = (uu > u0) & (uu < u1) & (np.abs(off) < 0.8) & (lab != -2)
    sc = a.scatter(uu[m], vv[m], s=0.3, c=np.clip(off[m], -0.8, 0.8), cmap="coolwarm_r", vmin=-0.8, vmax=0.8, rasterized=True)
    for dct in spec["door_candidates"]:
        if dct["wall"] == s["id"]:
            a.add_patch(matplotlib.patches.Rectangle((dct["u_range"][0], 0.0), dct["width_m"], 2.1, fill=False, ec="lime", lw=2))
    a.set_xlim(u0, u1); a.set_ylim(-0.1, 7.2); a.set_aspect("equal")
    a.set_title(f"{s['id']} wall, area {s['area_m2']:.0f} m2, lean {s.get('lean_top_away_from_room_deg', 0):.2f} deg "
                f"(colour: offset into room, m; blue = in front of the wall, red = behind it)", fontsize=9)
    plt.colorbar(sc, ax=a, fraction=0.02)
fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig_wall_elevations.png"), dpi=80); plt.close(fig)


# perspective views of the primitives
def box_faces(b):
    yaw = np.radians(b["yaw_deg"])
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    s = np.array(b["size"]) / 2
    c = np.array([[x, y, zz] for zz in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * s
    v = c @ R.T + b["center"]
    F = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [v[f] for f in F]


def cyl_faces(c, n=24):
    t = np.linspace(0, 2 * np.pi, n + 1)
    x = c["center_xy"][0] + c["radius"] * np.cos(t)
    y = c["center_xy"][1] + c["radius"] * np.sin(t)
    z0, z1 = c["z_range"]
    return [np.array([[x[i], y[i], z0], [x[i + 1], y[i + 1], z0], [x[i + 1], y[i + 1], z1], [x[i], y[i], z1]]) for i in range(n)]


def persp(fn, elev, azim, zmax, title, cutaway=None):
    fig = plt.figure(figsize=(16, 13))
    ax = fig.add_subplot(111, projection="3d")
    polys, cols = [], []
    fp = np.array(spec["floor"]["polygon"][0])
    polys.append(fp); cols.append((0.8, 0.8, 0.8, 0.5))
    for s in surf:
        if not s["polygon"] or s["z_range_m"][0] > zmax:
            continue
        poly = np.array(s["polygon"][0])
        if cutaway is not None and cutaway(poly):
            continue
        polys.append(poly)
        cols.append(matplotlib.colors.to_rgba(CLS_COL.get(s["class"], "k"), 0.55))
    for o in objs:
        if o["class"].startswith("outside_"):
            continue
        faces = cyl_faces(o["cylinder"]) if o["primitive"] == "cylinder" else box_faces(o["box"])
        if min(f[:, 2].min() for f in faces) > zmax:
            continue
        polys += faces
        cols += [matplotlib.colors.to_rgba(CLS_COL.get(o["class"], "k"), 0.5)] * len(faces)
    keep = [i for i, pp in enumerate(polys) if np.all(np.isfinite(pp)) and len(pp) >= 3]
    polys = [polys[i] for i in keep]; cols = [cols[i] for i in keep]
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.25), linewidths=0.2))
    ax.set_xlim(-5, 24); ax.set_ylim(-10, 21); ax.set_zlim(0, max(zmax, 3))
    ax.set_box_aspect((29, 31, max(zmax, 3)))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, fn), dpi=100); plt.close(fig)


persp("fig_persp_full.png", 28, -60, 8, "All primitives (floor frame)")
persp("fig_persp_below_ceiling.png", 35, -120, 4.5, "Primitives starting below 4.5 m (walls, furniture), view from the south-east")
persp("fig_persp_car_level.png", 12, -30, 2.0, "Primitives starting below 2 m (what the car sees)")
print("figures in", args.outdir)
