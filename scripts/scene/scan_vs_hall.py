"""Real Hokuyo scans against hall meshes at the same pose (CPU ray casting), table and top-view GIF.

    PYTHONPATH=<worktree>:<worktree>/scripts ~/miniforge3/envs/rsim/bin/python scripts/scene/scan_vs_hall.py \
        --spec <scene_spec.json> --mesh flat=<hall_v1_flat_raycast.npz> --mesh as-mapped=<hall_v1_mapped_raycast.npz> \
        --runs slow_normal_1,slow_1,fast_normal_1,slow_slick_1 --per-run 300 --out <dir> \
        [--gif-run slow_normal_1 --gif-start 20 --gif-seconds 10 --gif <scan_overlay.gif>]

Poses and frames are those of ``scripts/compare_scan_real.py`` (its ``RealRun``: GLIM GT spline, laser extrinsic
dx, dy, dz, dyaw and time offset tau of the 2D map's ``numbers.json``, every beam at its own time = deskew, the
run's 2D GT offset against the map). Here the laser is kept in 3D: origin and direction of each beam in the GLIM
map frame -> floor frame F of scene_spec (``T_floor_from_map``), and the centre ray of each beam is cast against
the mesh triangles (open3d RaycastingScene). ``--attitude level`` (default) makes every beam horizontal in F:
with the GT attitude the centre ray points 1.8 deg (p5-p95 1.2-2.4) down straight ahead and ends on the floor
6 m ahead in 30 % of the beams, while the real scans see the walls 15-20 m ahead, so the laser is not parallel
to the GT IMU attitude in pitch (laser mount or GT attitude offset; not resolved here). The beam is a ray (no divergence), so the real floor returns
(the beam's lower edge reaching the floor 3-8 m ahead) are not reproduced; they are kept out of the "wall" set.

Per beam: real range r (no return = 65.5 m in the npz), simulated range s per mesh. Sets:
- ``both``: beams with a real return (r < 30 m) and a simulated hit in every mesh;
- ``wall``: of those, the beams where at least one mesh is within 0.5 m of the real range (one gate for all
  meshes, so every mesh is scored on the same beams; removes floor returns, people and things not modelled).
Numbers: median |s - r|, share within 2 / 5 / 10 cm, bias (median s - r), and the share of simulated rays that
end on the floor (part label "floor").
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--spec", required=True)
parser.add_argument("--mesh", action="append", required=True, help="name=raycast.npz (from blender/b2_hall_v1.py)")
parser.add_argument("--runs", default="slow_normal_1,slow_1,fast_normal_1,slow_slick_1")
parser.add_argument("--no-objects-copy", default="", help="mesh name: also score a copy of it without the object parts "
                                                           "(B1 furniture boxes and their legs), named '<name>-no-objects'")
parser.add_argument("--per-run", type=int, default=300)
parser.add_argument("--out", required=True)
parser.add_argument("--gif-run", default="")
parser.add_argument("--gif-start", type=float, default=20.0, help="seconds after the first valid scan")
parser.add_argument("--gif-seconds", type=float, default=10.0)
parser.add_argument("--gif-fps", type=float, default=10.0)
parser.add_argument("--gif", default="")
parser.add_argument("--attitude", default="level", choices=["level", "gt", "gt-mount"],
                    help="level (default): every beam horizontal in F (GT yaw and laser position kept); gt: the GT roll and "
                         "pitch as well (the laser assumed parallel to the IMU, as in compare_scan_real); gt-mount: GT "
                         "attitude with a constant laser mount tilt per run removed (the run's median direction of F-up "
                         "in the laser frame is taken as the laser's up), so the car's pitch and roll during the run stay")
parser.add_argument("--gif-size", type=int, default=640)
args = parser.parse_args()

sys.argv = [sys.argv[0], "--stage", "compare"]          # compare_scan_real parses its own arguments on import
import compare_scan_real as csr  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

GATE = 0.5
RMAX = 30.0

spec = json.load(open(args.spec))
T = np.array(spec["frames"]["T_floor_from_map"])
R_FM, t_FM = T[:3, :3], T[:3, 3]

meshes = {}
for m in args.mesh:
    name, path = m.split("=", 1)
    d = np.load(path)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(d["vertices"].astype(np.float32)), o3d.core.Tensor(d["triangles"].astype(np.uint32)))
    meshes[name] = {"scene": sc, "part": d["part"], "part_names": [str(s) for s in d["part_names"]], "path": path,
                    "V": d["vertices"], "Tri": d["triangles"]}
if args.no_objects_copy:
    src = meshes[args.no_objects_copy]
    pn = src["part_names"]
    keep = ~np.isin(src["part"], [pn.index(k) for k in ("object", "object_leg") if k in pn])
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(src["V"].astype(np.float32)), o3d.core.Tensor(src["Tri"][keep].astype(np.uint32)))
    meshes[args.no_objects_copy + "-no-objects"] = {"scene": sc, "part": src["part"][keep], "part_names": pn,
                                                    "path": src["path"] + " (object parts removed)", "V": src["V"],
                                                    "Tri": src["Tri"][keep]}
names = list(meshes)

calib = csr.load_calib()
MOUNT_TILT = {}
rmap = csr.RoomMap()


def beams_F(run: "csr.RealRun", idx: np.ndarray):
    """Origins (S, B, 3) and unit directions (S, B, 3) of every beam in F."""
    P, M = run.beam_frames(idx, np.arange(run.nbeam))
    th = run.angles
    d_loc = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
    if args.attitude == "gt-mount":
        up_map = R_FM.T @ np.array([0.0, 0.0, 1.0])
        u = np.einsum("sji,j->si", M[:, run.nbeam // 2], up_map)          # F-up in the laser frame, per scan
        um = np.median(u, 0)
        um /= np.linalg.norm(um)
        v = np.cross([0.0, 0.0, 1.0], um)
        sv, cv = np.linalg.norm(v), um[2]
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_fix = np.eye(3) + vx + vx @ vx * ((1 - cv) / max(sv ** 2, 1e-18)) if sv > 1e-12 else np.eye(3)
        d_loc = d_loc @ R_fix.T
        MOUNT_TILT[run.name] = float(np.degrees(np.arccos(np.clip(cv, -1, 1))))
    D = np.einsum("sbij,bj->sbi", M, d_loc)
    # the run's 2D offset against the map: rotation about off_c, then translation (as RealRun.correct_xy)
    P = P.copy()
    P[..., :2] = run.correct_xy(P[..., :2])
    c, s = math.cos(run.off_yaw), math.sin(run.off_yaw)
    D = np.stack([c * D[..., 0] - s * D[..., 1], s * D[..., 0] + c * D[..., 1], D[..., 2]], -1)
    O_F, D_F = P @ R_FM.T + t_FM, D @ R_FM.T
    if args.attitude == "level":
        D_F[..., 2] = 0.0
        D_F /= np.linalg.norm(D_F, axis=-1, keepdims=True)
    return O_F, D_F


def cast(name, O, D):
    rays = np.concatenate([O.reshape(-1, 3), D.reshape(-1, 3)], 1).astype(np.float32)
    ans = meshes[name]["scene"].cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy().reshape(O.shape[:2]).astype(np.float64)
    pid = ans["primitive_ids"].numpy().reshape(O.shape[:2]).astype(np.int64)
    part = np.full(pid.shape, -1, np.int64)
    ok = np.isfinite(t)
    part[ok] = meshes[name]["part"][pid[ok]]
    return t, part


def summarize(res_list):
    out = {}
    r = np.concatenate([x["real"] for x in res_list])
    sims = {n: np.concatenate([x["sim"][n] for x in res_list]) for n in names}
    parts = {n: np.concatenate([x["part"][n] for x in res_list]) for n in names}
    real_ok = (r > 0.02) & (r < RMAX)
    both = real_ok & np.all([np.isfinite(sims[n]) & (sims[n] < RMAX) for n in names], axis=0)
    gate = np.any([np.abs(sims[n] - r) < GATE for n in names], axis=0) & both
    out["n_beams"] = int(r.size)
    out["n_real_return"] = int(real_ok.sum())
    out["n_both"] = int(both.sum())
    out["n_wall"] = int(gate.sum())
    out["wall_share_of_both"] = float(gate.sum() / max(both.sum(), 1))
    for n in names:
        e = sims[n] - r
        fl = meshes[n]["part_names"].index("floor") if "floor" in meshes[n]["part_names"] else -99
        q = {}
        for key, m in (("both", both), ("wall", gate)):
            a = np.abs(e[m])
            q[key] = {"median_abs_cm": float(np.median(a) * 100), "p90_abs_cm": float(np.percentile(a, 90) * 100),
                      "within_2cm": float((a < 0.02).mean()), "within_5cm": float((a < 0.05).mean()),
                      "within_10cm": float((a < 0.10).mean()), "bias_median_cm": float(np.median(e[m]) * 100)}
        q["sim_floor_hit_share"] = float((parts[n] == fl).mean())
        q["sim_floor_hit_share_where_real_return"] = float((parts[n][real_ok] == fl).mean())
        hp, he = {}, {}
        for k, pn in enumerate(meshes[n]["part_names"]):
            hp[pn] = float((parts[n][gate] == k).mean())
            mk = gate & (parts[n] == k)
            if mk.sum() > 100:
                ak = np.abs(e[mk])
                he[pn] = {"n": int(mk.sum()), "median_abs_cm": float(np.median(ak) * 100), "within_5cm": float((ak < 0.05).mean()),
                          "bias_median_cm": float(np.median(e[mk]) * 100)}
        q["wall_set_hit_parts"] = hp
        q["wall_set_by_part"] = he
        out[n] = q
    return out


os.makedirs(args.out, exist_ok=True)
runs = [s for s in args.runs.split(",") if s]
per_run, all_res = {}, []
for name in runs:
    run = csr.RealRun(name, calib)
    run.set_offset_centre(rmap)
    valid = run.valid_scans()
    sel = valid[np.unique(np.linspace(0, len(valid) - 1, args.per_run).round().astype(int))]
    O, D = beams_F(run, sel)
    res = {"real": run.ranges[sel].astype(np.float64).ravel(), "sim": {}, "part": {}}
    for n in names:
        t, p = cast(n, O, D)
        res["sim"][n] = t.ravel()
        res["part"][n] = p.ravel()
    res["laser_z"] = O[:, run.nbeam // 2, 2]
    all_res.append(res)
    per_run[name] = summarize([res])
    per_run[name]["laser_height_F_median_m"] = float(np.median(res["laser_z"]))
    print(f"[{name}] scans {len(sel)}, laser z_F median {np.median(res['laser_z']):.3f} m, " + ", ".join(
        f"{n}: wall median {per_run[name][n]['wall']['median_abs_cm']:.1f} cm, <5cm {per_run[name][n]['wall']['within_5cm']:.3f}"
        for n in names), flush=True)
pooled = summarize(all_res)
numbers = {"runs": runs, "per_run_scans": args.per_run, "gate_m": GATE, "rmax_m": RMAX, "meshes": {n: meshes[n]["path"] for n in names},
           "pooled": pooled, "per_run": per_run,
           "mount_tilt_removed_deg": MOUNT_TILT,
           "note": "centre ray per beam, real GT pose (deskewed), floor frame F; 'wall' = beams where any mesh is within 0.5 m of the real range"}
with open(os.path.join(args.out, "scan_numbers.json"), "w") as f:
    json.dump(numbers, f, indent=1)

# table
lines = ["| run | set | n beams | " + " | ".join(f"{n}: median abs cm | {n}: within 5 cm" for n in names) + " |",
         "|---|---|---|" + "---|---|" * len(names)]
for rn, q in list(per_run.items()) + [("pooled", pooled)]:
    for key in ("wall", "both"):
        nb = q["n_wall"] if key == "wall" else q["n_both"]
        lines.append(f"| {rn} | {key} | {nb} | " + " | ".join(
            f"{q[n][key]['median_abs_cm']:.1f} | {q[n][key]['within_5cm']:.3f}" for n in names) + " |")
lines.append("")
lines.append("| mesh | wall: within 2 cm | within 10 cm | bias median cm | p90 abs cm | sim rays on the floor (all beams) |")
lines.append("|---|---|---|---|---|---|")
for n in names:
    q = pooled[n]
    lines.append(f"| {n} | {q['wall']['within_2cm']:.3f} | {q['wall']['within_10cm']:.3f} | {q['wall']['bias_median_cm']:.1f} | "
                 f"{q['wall']['p90_abs_cm']:.1f} | {q['sim_floor_hit_share']:.3f} |")
lines.append("")
lines.append(f"wall set = {pooled['wall_share_of_both']:.3f} of the beams with a real return and a hit in every mesh "
             f"(gate {GATE} m); hit parts in the wall set: " + "; ".join(
                 f"{n}: " + ", ".join(f"{k} {v:.3f}" for k, v in pooled[n]['wall_set_hit_parts'].items() if v > 0.001) for n in names))
lines.append("")
lines.append("| mesh | part hit by the sim ray | n beams (wall set) | median abs cm | within 5 cm | bias median cm (sim - real) |")
lines.append("|---|---|---|---|---|---|")
for n in names:
    for pn, v in pooled[n]["wall_set_by_part"].items():
        lines.append(f"| {n} | {pn} | {v['n']} | {v['median_abs_cm']:.1f} | {v['within_5cm']:.3f} | {v['bias_median_cm']:.1f} |")
lines.append("")
lines.append(f"attitude: {args.attitude}")
open(os.path.join(args.out, "scan_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ------------------------------------------------------------------ GIF
if args.gif:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    run = csr.RealRun(args.gif_run, calib)
    run.set_offset_centre(rmap)
    valid = run.valid_scans()
    t0 = run.t_scan[valid[0]] + args.gif_start
    step = max(1, int(round(1.0 / (args.gif_fps * 0.025))))
    sel = valid[(run.t_scan[valid] >= t0) & (run.t_scan[valid] < t0 + args.gif_seconds)][::step]
    O, D = beams_F(run, sel)
    r = run.ranges[sel].astype(np.float64)
    sims = {n: cast(n, O, D)[0] for n in ([n for n in names if n in ("flat", "as-mapped")])}
    # background: horizontal slice of the first mesh's triangles at the median laser height
    zc = float(np.median(O[..., 2]))
    first = meshes[names[0]]
    V, Tr = first["V"], first["Tri"]
    segs = []
    zt = V[Tr][..., 2]
    cand = np.flatnonzero((zt.min(1) < zc) & (zt.max(1) > zc))
    for k in cand:
        p = V[Tr[k]]
        pts = []
        for i_, j_ in ((0, 1), (1, 2), (2, 0)):
            za, zb = p[i_, 2], p[j_, 2]
            if (za - zc) * (zb - zc) < 0:
                w = (zc - za) / (zb - za)
                pts.append(p[i_] + w * (p[j_] - p[i_]))
        if len(pts) == 2:
            segs.append(np.array(pts)[:, :2])
    cols = {"flat": "#1f77b4", "as-mapped": "#ff7f0e"}
    gif_names = [n for n in names if n in cols]
    frames = []
    S = args.gif_size
    for k in range(len(sel)):
        fig = plt.figure(figsize=(S / 100, S / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        for sg in segs:
            ax.plot(sg[:, 0], sg[:, 1], color="0.82", lw=0.8, zorder=1)
        o = O[k]
        dd = D[k]
        ok = (r[k] > 0.02) & (r[k] < RMAX)
        rp = o[ok] + r[k][ok, None] * dd[ok]
        txt = []
        for n in gif_names:
            s = sims[n][k]
            m = np.isfinite(s) & (s < RMAX)
            sp = o[m] + s[m, None] * dd[m]
            ax.scatter(sp[:, 0], sp[:, 1], s=9.0 if n == "flat" else 2.5, c=cols.get(n, "g"), lw=0,
                       zorder=2 if n == "flat" else 3, label=f"sim {n}")
            both = ok & m
            g = both & (np.abs(s - r[k]) < GATE)
            e = np.abs(s - r[k])[g]
            txt.append(f"{n}: median |sim-real| {np.median(e) * 100:.1f} cm, <5 cm {np.mean(e < 0.05) * 100:.0f} %")
        ax.scatter(rp[:, 0], rp[:, 1], s=1.5, c="k", lw=0, zorder=4, label="real Hokuyo")
        c0 = o[o.shape[0] // 2]
        hd = dd[o.shape[0] // 2]
        ax.arrow(c0[0], c0[1], 0.6 * hd[0], 0.6 * hd[1], width=0.08, color="#d62728", zorder=5)
        ax.set_xlim(c0[0] - 9, c0[0] + 9)
        ax.set_ylim(c0[1] - 9, c0[1] + 9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7, markerscale=4, framealpha=0.8)
        ax.text(0.01, 0.01, f"{args.gif_run}  t = {run.t_scan[sel[k]] - run.t_scan[valid[0]]:.1f} s  (18 m window, floor frame)\n" + "\n".join(txt),
                transform=ax.transAxes, fontsize=7, va="bottom", bbox=dict(fc="w", alpha=0.8, lw=0))
        fig.canvas.draw()
        im = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        frames.append(Image.fromarray(im))
    # one fixed palette with the plot colours (adaptive palettes drop the small scatter colours)
    base = [(255, 255, 255), (0, 0, 0), (31, 119, 180), (255, 127, 14), (214, 39, 40), (209, 209, 209), (128, 128, 128)]
    sw = Image.new("RGB", (64 * len(base), 64))
    for i_, c_ in enumerate(base):
        sw.paste(c_, (64 * i_, 0, 64 * (i_ + 1), 64))
    grad = Image.fromarray(np.repeat(np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None], 3, 2).repeat(8, 0))
    probe = Image.new("RGB", (max(sw.width, 256), 72), (255, 255, 255))
    probe.paste(sw, (0, 0))
    probe.paste(grad, (0, 64))
    pal = probe.quantize(colors=24, method=Image.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=int(1000 / args.gif_fps), loop=0, optimize=True)
    print("GIF", args.gif, len(frames), "frames", os.path.getsize(args.gif), "bytes", flush=True)
