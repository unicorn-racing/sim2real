"""Closed-loop laps in the 11-11 hall: the real car (2026-11-11 stack runs) against the sim runs (run_matrix.sh).

    ~/miniforge3/envs/rsim/bin/python -I scripts/closedloop/compare_closedloop.py <results dir>

Reads <results>/real/<run>.npz (extract_real_runs.py) and <results>/runs/<level>_<car>_r<k>/ (trace.csv, sim_summary.json,
sim.log, scenario.json). Writes <results>/tables.md, numbers.json, fig_closedloop.png.

Method (the same for real and sim):
* Positions are projected on the raceline of the run (/global_waypoints_scaled, the same xy as the map's json): arc length s
  and signed lateral offset d (left +), from a 1 cm resampling of the closed raceline.
* Laps: crossings of s = 0 on the unwrapped arc length, crossing time interpolated. Every lap between two crossings counts;
  a lap whose start crossing is slower than 0.8 x the median crossing speed of that run is a standing start and dropped.
  Times: real = /car_state/odom header stamps, sim = simulation time (the run's real-time factor is reported next to it).
* Per lap, d, speed and lateral acceleration a_y = vx * yaw rate are averaged in 0.25 m bins of s. The "real driven path"
  of a level is the mean d(s) of all real laps of that level (both runs). Cross-track RMS of a lap = RMS over s of
  d_lap(s) - d_real(s); speed RMS likewise. The real floor: each real lap against the mean of the *other* run's laps.
* Steering: the stack's command (real: nav_1 at 50 Hz; sim: cmd_steer of the trace at 20 Hz) inside the laps.
* Track-limit: share of samples with d outside the raceline's d_left / d_right (the virtual track, driven path +- 1 m).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

LEVELS = tuple(os.environ.get("CL_LEVELS", "slow,fast,very_fast").split(","))
CARS = tuple(os.environ.get("CL_CARS", "o3,physx").split(","))
"""CL_LEVELS / CL_CARS (comma lists, environment) select other levels and car variants (runs/<level>_<car>_r<k>); defaults as before."""
REAL_RUNS = {lv: [f"{lv}_normal_1", f"{lv}_normal_2"] for lv in LEVELS}
DS = 0.25
class _Default(dict):
    def __init__(self, base, fallback):
        super().__init__(base)
        self._fb = fallback

    def __missing__(self, key):
        return self._fb(key, len(self))


LABEL = _Default({"real": "real car", "o3": "O3 (SRC_dw, pacejka)", "physx": "PhysX real"}, lambda k, n: k)
_CYCLE = ("#1f6fd1", "#e07b00", "#2a9d3c", "#b23a9a", "#8c6d1f", "#17becf", "#d62728")
COLOR = _Default({"real": "#222222", "o3": "#1f6fd1", "physx": "#e07b00"},
                 lambda k, n: _CYCLE[(CARS.index(k) if k in CARS else n) % len(_CYCLE)])


class Raceline:
    def __init__(self, gw: np.ndarray):
        xy = gw[:, 1:3]
        self.gw = gw
        seg = np.diff(np.vstack([xy, xy[:1]]), axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1])
        self.L = float(sl.sum())
        s0 = np.concatenate([[0.0], np.cumsum(sl)])
        n = int(self.L / 0.01)
        s = np.linspace(0.0, self.L, n, endpoint=False)
        closed = np.vstack([xy, xy[:1]])
        self.px = np.interp(s, s0, closed[:, 0])
        self.py = np.interp(s, s0, closed[:, 1])
        self.s = s
        tx = np.gradient(np.r_[self.px[-1], self.px, self.px[0]])[1:-1]
        ty = np.gradient(np.r_[self.py[-1], self.py, self.py[0]])[1:-1]
        nrm = np.hypot(tx, ty)
        self.tx, self.ty = tx / nrm, ty / nrm
        from scipy.spatial import cKDTree

        self.tree = cKDTree(np.c_[self.px, self.py])
        self.dl = np.interp(s, s0, np.r_[gw[:, 6], gw[0, 6]])
        self.dr = np.interp(s, s0, np.r_[gw[:, 7], gw[0, 7]])

    def frenet(self, x, y):
        _, i = self.tree.query(np.c_[x, y])
        dx, dy = x - self.px[i], y - self.py[i]
        along = dx * self.tx[i] + dy * self.ty[i]
        d = -dx * self.ty[i] + dy * self.tx[i]
        return (self.s[i] + along) % self.L, d, i


def laps_of(t, s, v, L):
    """Lap windows (t0, t1, i0, i1) from crossings of s = 0 on the unwrapped arc length."""
    su = np.unwrap(s * 2 * np.pi / L) * L / (2 * np.pi)
    k = np.floor(su / L)
    idx = np.where(np.diff(k) > 0)[0]
    cross = []
    for i in idx:
        target = k[i + 1] * L
        f = (target - su[i]) / max(su[i + 1] - su[i], 1e-9)
        cross.append((t[i] + f * (t[i + 1] - t[i]), i + 1, v[i] + f * (v[i + 1] - v[i])))
    out = []
    if len(cross) < 2:
        return out
    vmed = np.median([c[2] for c in cross])
    for a, b in zip(cross, cross[1:]):
        if a[2] < 0.8 * vmed:
            continue
        out.append((a[0], b[0], a[1], b[1]))
    return out


def binned(s, val, L):
    """Values of one lap at the bin centres of s (linear interpolation along the lap's unwrapped arc length, so a
    20 Hz trace at 9 m/s, 0.45 m between samples, leaves no empty bin)."""
    nb = int(np.ceil(L / DS))
    su = np.unwrap(s * 2 * np.pi / L) * L / (2 * np.pi)
    su = su - np.floor(su[0] / L) * L
    order = np.argsort(su)
    c = (np.arange(nb) + 0.5) * DS
    c = np.where(c < su.min(), c + L, c)
    return np.interp(c, su[order], val[order], left=np.nan, right=np.nan)


def lap_records(src, t, x, y, vx, wz, steer_t, steer, rl: Raceline, cmd_speed=None):
    s, d, i = rl.frenet(x, y)
    ay = vx * wz
    out = []
    for t0, t1, i0, i1 in laps_of(t, s, vx, rl.L):
        sl = slice(i0, i1)
        ms = (steer_t >= t0) & (steer_t < t1)
        out_lim = (d[sl] > rl.dl[i[sl]]) | (-d[sl] > rl.dr[i[sl]])
        out.append({
            "src": src, "t0": float(t0), "time": float(t1 - t0),
            "d": binned(s[sl], d[sl], rl.L), "v": binned(s[sl], vx[sl], rl.L), "ay": binned(s[sl], ay[sl], rl.L),
            "ay_abs_p95": float(np.percentile(np.abs(ay[sl]), 95)), "ay_abs_max": float(np.abs(ay[sl]).max()),
            "steer": steer[ms], "aeb_share": float(np.mean(np.isclose(cmd_speed[ms], 2.0, atol=1e-3))),
            "out_frac": float(out_lim.mean()), "xy": np.c_[x[sl], y[sl]], "tt": t[sl] - t0,
            "vv": vx[sl], "yaw_xy": None,
        })
    return out


def real_laps(R, run):
    d = np.load(os.path.join(R, "real", f"{run}.npz"))
    o, nav, gw = d["odom"], d["nav"], d["gw"]
    rl = Raceline(gw)
    recs = lap_records("real", o[:, 0], o[:, 1], o[:, 2], o[:, 4], o[:, 6], nav[:, 0], nav[:, 2], rl, nav[:, 1])
    for r in recs:
        r["run"] = run
    lap_data = d["lap"][:, 2].tolist()
    return rl, recs, lap_data


def sim_run(R, lv, car, k, rl):
    D = os.path.join(R, "runs", f"{lv}_{car}_r{k}")
    tr = np.genfromtxt(os.path.join(D, "trace.csv"), delimiter=",", names=True)
    recs = lap_records(car, tr["t"], tr["x"], tr["y"], tr["vx"], tr["wz"], tr["t"], tr["cmd_steer"], rl, tr["cmd_speed"])
    sm = json.load(open(os.path.join(D, "sim_summary.json")))
    win = [float(m) for m in re.findall(r"rtf=([0-9.]+)", open(os.path.join(D, "sim.log")).read())]
    sc = json.load(open(os.path.join(D, "scenario.json"))) if os.path.exists(os.path.join(D, "scenario.json")) else {}
    info = {"run": f"{lv}_{car}_r{k}", "rtf": sm["rtf"], "rtf_5s_min": min(win[1:]) if len(win) > 1 else None,
            "late_steps": sm["late_steps"], "stamp_jumps": sm["stamps"].get("jumps"), "track_limit_events": sm["wall_contacts"],
            "states": sc.get("state_time_s"), "scenario_laps_wall_s": sc.get("lap_times_s"), "n_laps": len(recs)}
    for r in recs:
        r["run"] = info["run"]
    return recs, info


def stats(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": float(v.mean()) if v.size else None, "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            "min": float(v.min()) if v.size else None, "max": float(v.max()) if v.size else None}


def rms(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a))) if a.size else float("nan")


def main():
    R = sys.argv[1]
    numbers = {"levels": {}, "runs": []}
    allrec = {}
    for lv in LEVELS:
        rl = None
        real, lapdata = [], {}
        for run in REAL_RUNS[lv]:
            rl_r, recs, ld = real_laps(R, run)
            rl = rl or rl_r
            real += recs
            lapdata[run] = ld
        sim = {c: [] for c in CARS}
        for c in CARS:
            for D in sorted(glob.glob(os.path.join(R, "runs", f"{lv}_{c}_r*"))):
                if not os.path.exists(os.path.join(D, "sim_summary.json")):
                    continue
                k = int(D.rsplit("_r", 1)[1])
                recs, info = sim_run(R, lv, c, k, rl)
                sim[c] += recs
                numbers["runs"].append(info)
        dref = np.nanmean(np.stack([r["d"] for r in real]), axis=0)
        vref = np.nanmean(np.stack([r["v"] for r in real]), axis=0)
        ayref = np.nanmean(np.stack([r["ay"] for r in real]), axis=0)
        # real floor: each real lap against the other run's mean
        floor_d, floor_v = [], []
        for run in REAL_RUNS[lv]:
            other = [r for r in real if r["run"] != run]
            od = np.nanmean(np.stack([r["d"] for r in other]), axis=0)
            ov = np.nanmean(np.stack([r["v"] for r in other]), axis=0)
            for r in real:
                if r["run"] == run:
                    floor_d.append(rms(r["d"] - od))
                    floor_v.append(rms(r["v"] - ov))
        lvl = {"raceline_length_m": rl.L, "real_lap_data_s": lapdata, "sources": {}}
        for src, recs in (("real", real), *((c, sim[c]) for c in CARS)):
            if not recs:
                continue
            st = np.concatenate([r["steer"] for r in recs])
            if src == "real":
                xt, vr = floor_d, floor_v
            else:
                xt = [rms(r["d"] - dref) for r in recs]
                vr = [rms(r["v"] - vref) for r in recs]
            lvl["sources"][src] = {
                "lap_time_s": stats([r["time"] for r in recs]),
                "laps_per_run": {rn: sum(1 for r in recs if r["run"] == rn) for rn in sorted({r["run"] for r in recs})},
                "lap_time_by_run_mean_s": {rn: float(np.mean([r["time"] for r in recs if r["run"] == rn]))
                                           for rn in sorted({r["run"] for r in recs})},
                "crosstrack_rms_vs_real_path_m": stats(xt),
                "crosstrack_note": "real: each lap vs the other real run's mean path (floor)" if src == "real" else
                "each lap vs the mean real path of the level",
                "abs_d_from_raceline_mean_m": float(np.nanmean(np.abs(np.stack([r["d"] for r in recs])))),
                "speed_rms_vs_real_mps": stats(vr),
                "speed_mean_mps": float(np.nanmean(np.stack([r["v"] for r in recs]))),
                "speed_max_mps": float(max(np.nanmax(r["vv"]) for r in recs)),
                "ay_abs_p95_mps2": stats([r["ay_abs_p95"] for r in recs]),
                "ay_abs_max_mps2": stats([r["ay_abs_max"] for r in recs]),
                "ay_rms_vs_real_mps2": stats([rms(r["ay"] - ayref) for r in recs]) if src != "real" else None,
                "steer_cmd_rad": {"mean": float(st.mean()), "sd": float(st.std()), "abs_p50": float(np.percentile(np.abs(st), 50)),
                                  "abs_p95": float(np.percentile(np.abs(st), 95)), "abs_max": float(np.abs(st).max()),
                                  "share_at_limit_0.53": float(np.mean(np.abs(st) > 0.529))},
                "track_limit_out_share": float(np.mean([r["out_frac"] for r in recs])),
                "speed_cmd_at_2mps_share": float(np.mean([r["aeb_share"] for r in recs])),
            }
        numbers["levels"][lv] = lvl
        allrec[lv] = {"real": real, **sim, "rl": rl, "dref": dref, "vref": vref}
    json.dump(numbers, open(os.path.join(R, "numbers.json"), "w"), indent=1)
    write_tables(R, numbers)
    figure(R, allrec, numbers)
    np.savez_compressed(os.path.join(R, "laps_for_gif.npz"), **lap_arrays(allrec))
    print(open(os.path.join(R, "tables.md")).read())


def lap_arrays(allrec):
    """The median-time lap of each source per level (for the GIF)."""
    out = {}
    for lv, a in allrec.items():
        for src in ("real", *CARS):
            recs = a.get(src) or []
            if not recs:
                continue
            r = sorted(recs, key=lambda r: r["time"])[len(recs) // 2]
            out[f"{lv}__{src}__xy"] = r["xy"]
            out[f"{lv}__{src}__t"] = r["tt"]
            out[f"{lv}__{src}__v"] = r["vv"]
            out[f"{lv}__{src}__meta"] = np.array([r["time"], r["t0"]])
            out[f"{lv}__{src}__run"] = np.array(r["run"])
        rl = a["rl"]
        out[f"{lv}__raceline"] = np.c_[rl.px[::10], rl.py[::10], rl.dl[::10], rl.dr[::10], rl.tx[::10], rl.ty[::10]]
    return out


def fmt(st, nd=2):
    if st is None or st.get("mean") is None:
        return "–"
    return f"{st['mean']:.{nd}f} ± {st['sd']:.{nd}f}" if st.get("sd") is not None else f"{st['mean']:.{nd}f}"


def write_tables(R, N):
    L = ["# Closed-loop laps in the 11-11 hall: real car vs sim (2026-11-23)", "",
         "Laps between crossings of the raceline's s = 0 (standing starts dropped); real times from /car_state/odom stamps,",
         "sim times in simulation time. Cross-track and speed RMS against the mean real lap of the level (real row: each real",
         "lap against the other real run = the floor). a_y = vx * yaw rate. Steering = the stack's command.", ""]
    L.append("| level | source | laps (runs) | lap time [s] | cross-track RMS vs real path [m] | mean abs d from raceline [m] | "
             "speed RMS vs real [m/s] | mean / max speed [m/s] | abs a_y p95 / max [m/s²] | steer cmd sd / abs p95 / at 0.53 | speed cmd = 2.0 m/s (AEB_thres fallback) | outside virtual track |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lv, d in N["levels"].items():
        for src, s in d["sources"].items():
            st = s["steer_cmd_rad"]
            L.append(f"| {lv} | {LABEL[src]} | {s['lap_time_s']['n']} ({len(s['laps_per_run'])}) | {fmt(s['lap_time_s'])} | "
                     f"{fmt(s['crosstrack_rms_vs_real_path_m'], 3)} | {s['abs_d_from_raceline_mean_m']:.3f} | "
                     f"{fmt(s['speed_rms_vs_real_mps'])} | {s['speed_mean_mps']:.2f} / {s['speed_max_mps']:.2f} | "
                     f"{s['ay_abs_p95_mps2']['mean']:.2f} / {s['ay_abs_max_mps2']['mean']:.2f} | "
                     f"{st['sd']:.3f} / {st['abs_p95']:.3f} / {100 * st['share_at_limit_0.53']:.1f} % | {100 * s['speed_cmd_at_2mps_share']:.0f} % | "
                     f"{100 * s['track_limit_out_share']:.1f} % |")
    L += ["", "Lap time per run (mean of its laps):", ""]
    for lv, d in N["levels"].items():
        for src, s in d["sources"].items():
            L.append(f"- {lv} {src}: " + ", ".join(f"{k} {v:.2f} s ({s['laps_per_run'][k]})" for k, v in s["lap_time_by_run_mean_s"].items()))
        L.append(f"- {lv} real /lap_data (car's lap_analyser, first entry includes the wait): {d['real_lap_data_s']}")
    L += ["", "Real-time factor of every sim run:", "",
          "| run | RTF (whole run) | 5 s windows min | late steps (> 50 ms) | stamp jumps | laps | virtual-track exits (events) | states |",
          "|---|---|---|---|---|---|---|---|"]
    for r in N["runs"]:
        L.append(f"| {r['run']} | {r['rtf']:.3f} | {r['rtf_5s_min']} | {r['late_steps']} | {r['stamp_jumps']} | {r['n_laps']} | "
                 f"{r['track_limit_events']} | {r['states']} |")
    open(os.path.join(R, "tables.md"), "w").write("\n".join(L) + "\n")


def hall_background(ax):
    p = s2r_paths.results("2026-11-23-hall-v1", "usd", "hall_v1_flat_raycast.npz")
    d = np.load(p)
    V, T, part, names = d["vertices"], d["triangles"], d["part"], list(d["part_names"])
    from matplotlib.collections import PolyCollection

    keep = [names.index(n) for n in ("wall", "pilaster", "curtain", "object", "object_leg", "panel") if n in names]
    m = np.isin(part, keep)
    tri = V[T[m]][:, :, :2]
    ax.add_collection(PolyCollection(tri, facecolors="#c8c8c8", edgecolors="none", alpha=0.6, zorder=0))
    w = V[T[part == names.index("wall")]].reshape(-1, 3)
    return w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max()


def figure(R, allrec, N):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(LEVELS), 3, figsize=(16, 14.5 * len(LEVELS) / 3 + 0.5), gridspec_kw={"width_ratios": [1.15, 1.6, 0.8]},
                            squeeze=False)
    for row, lv in enumerate(LEVELS):
        a = allrec[lv]
        rl = a["rl"]
        ax = axs[row, 0]
        hx0, hx1, hy0, hy1 = hall_background(ax)
        for sgn, w in ((1, rl.dl), (-1, rl.dr)):
            ax.plot(rl.px - sgn * w * rl.ty, rl.py + sgn * w * rl.tx, color="#999999", lw=0.6, ls="--", zorder=1)
        for src in ("real", *CARS):
            for j, r in enumerate(a.get(src) or []):
                ax.plot(r["xy"][:, 0], r["xy"][:, 1], color=COLOR[src], lw=0.6, alpha=0.5, zorder=2,
                        label=LABEL[src] if j == 0 else None)
        ax.set_aspect("equal")
        ax.set_xlim(hx0 - 0.5, hx1 + 0.5)
        ax.set_ylim(hy0 - 0.5, hy1 + 0.5)
        ax.set_title(f"{lv}: paths in the hall (F; grey = walls, curtains, objects),\nvirtual track dashed", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        if row == 0:
            ax.legend(fontsize=8, loc="upper left")
        ax = axs[row, 1]
        sb = (np.arange(len(a["vref"])) + 0.5) * DS
        for src in ("real", *CARS):
            recs = a.get(src) or []
            if not recs:
                continue
            V = np.stack([r["v"] for r in recs])
            mu, lo, hi = np.nanmean(V, 0), np.nanmin(V, 0), np.nanmax(V, 0)
            ax.fill_between(sb, lo, hi, color=COLOR[src], alpha=0.15, lw=0)
            ax.plot(sb, mu, color=COLOR[src], lw=1.4, label=f"{LABEL[src]} ({len(recs)} laps)")
        vwp = rl.gw[:, 5]
        ax.plot(rl.gw[:, 0], vwp, color="#7a7a7a", lw=0.8, ls=":", label="raceline speed (scaled)")
        ax.set_xlim(0, rl.L)
        ax.set_xlabel("arc length s on the raceline [m]")
        ax.set_ylabel("speed [m/s]")
        ax.set_title(f"{lv}: speed vs arc length (mean, band = min..max over laps)", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
        ax = axs[row, 2]
        srcs = [s for s in ("real", *CARS) if s in N["levels"][lv]["sources"]]
        for k, src in enumerate(srcs):
            times = [r["time"] for r in a[src]]
            st = N["levels"][lv]["sources"][src]["lap_time_s"]
            ax.bar(k, st["mean"], yerr=st["sd"] or 0, color=COLOR[src], alpha=0.75, capsize=4)
            ax.scatter(k + np.linspace(-0.25, 0.25, len(times)), times, s=8, color="k", zorder=3)
            ax.text(k, st["mean"] * 1.01, f"{st['mean']:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(srcs)), [LABEL[s].split(" (")[0] for s in srcs], fontsize=8)
        tmin = min(min(r["time"] for r in a[s]) for s in srcs)
        ax.set_ylim(0.85 * tmin, None)
        ax.set_ylabel("lap time [s]")
        ax.set_title(f"{lv}: lap time (mean ± sd, dots = laps)", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Rust stack in the 11-11 hall: real car (2026-11-11 stack laps) vs Isaac O3 and PhysX (2026-11-23)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_closedloop.png"), dpi=110)


if __name__ == "__main__":
    main()
