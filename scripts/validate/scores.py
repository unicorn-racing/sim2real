"""Scores of the validation harness: per-window errors, group summaries, tables and figures.

Per window and horizon T (the protocol grid, samples 0..k with k = T / grid):
    rmse_vxm@T, rmse_vym@T, rmse_r@T, rmse_vw@T   RMSE over [0, T] of the IMU-point velocity (IMU axes), yaw rate, wheel speed
    pos@T                                           position error of the IMU point at T [m]  ("position drift")
    yaw@T                                           |heading error| at T [deg], unwrapped (as sysid fit.evaluate)
    rbias@T                                         mean yaw-rate error over [0, T] (> 0: the backend turns further left)
exactly as sysid fit.evaluate (and replay_real_commands.window_metrics for the reset replays).

Summaries per group (grip/all, slip/all, grip|slip/<tire>, spin/all, slip_nospin/all, all/all):
    across_runs   per run: RMS over windows for rmse_*, mean for pos / yaw / rbias; then mean, std, min, max across runs
                  (sysid fit.summarize: the 11-12 table)
    pooled        over windows: mean and p90 (pos, yaw), RMS (rmse_*), mean (rbias)  (2026-11-14 / 2026-11-15 tables)
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.dont_write_bytecode = True

import numpy as np

CONDS = ("unsuffixed", "normal", "slick")
TIRE_NAME = {"unsuffixed": "taped", "normal": "normal", "slick": "slick"}
Q_RMSE = ("vxm", "vym", "r", "vw")


def unwrap_like(pred_yaw: np.ndarray, gt_yaw0: np.ndarray) -> np.ndarray:
    """Unwrap a (N, K) heading series in time and move it by 2 pi n next to the ground truth's (unwrapped) start heading."""
    u = np.unwrap(pred_yaw, axis=1)
    return u + 2 * np.pi * np.round((gt_yaw0 - u[:, 0]) / (2 * np.pi))[:, None]


def window_metrics(pred: dict, gt: dict, horizons, grid_dt) -> dict:
    """pred / gt: dicts of (N, H + 1) arrays px, py, yaw, vxm, vym, r, vw on the protocol grid. Returns {metric@T: (N,)}."""
    out = {}
    for T in horizons:
        k = int(round(T / grid_dt))
        for q in Q_RMSE:
            if q in pred and q in gt:
                e = pred[q][:, :k + 1] - gt[q][:, :k + 1]
                out[f"rmse_{q}@{T}"] = np.sqrt(np.mean(e * e, axis=1))
        out[f"pos@{T}"] = np.hypot(pred["px"][:, k] - gt["px"][:, k], pred["py"][:, k] - gt["py"][:, k])
        out[f"yaw@{T}"] = np.degrees(np.abs(pred["yaw"][:, k] - gt["yaw"][:, k]))
        out[f"rbias@{T}"] = np.mean(pred["r"][:, :k + 1] - gt["r"][:, :k + 1], axis=1)
    return out


def group_masks(run, kind, cond, spin) -> dict:
    g = {"all/all": np.ones(len(run), bool)}
    for kd in ("grip", "slip"):
        g[f"{kd}/all"] = kind == kd
        for c in CONDS:
            m = (kind == kd) & (cond == c)
            if m.any():
                g[f"{kd}/{c}"] = m
    g["spin/all"] = spin.astype(bool)
    g["slip_nospin/all"] = (kind == "slip") & ~spin.astype(bool)
    g["grip_nospin/all"] = (kind == "grip") & ~spin.astype(bool)
    return {k: v for k, v in g.items() if v.any()}


def _agg_run(key, v):
    return float(np.sqrt(np.mean(v ** 2))) if key.startswith("rmse") else float(np.mean(v))


def summarize(m: dict, run, kind, cond, spin) -> dict:
    """m: {metric: (N,)} per window. Returns {group: {'n_runs', 'n_windows', 'across_runs': {metric: [mean, std, min, max]},
    'pooled': {metric: {...}}}} and per-run values."""
    run = np.asarray(run)
    per_run = {}
    for r in sorted(set(run.tolist())):
        s = run == r
        per_run[r] = {k: _agg_run(k, v[s]) for k, v in m.items()}
        per_run[r]["n"] = int(s.sum())
    out = {}
    for g, mask in group_masks(run, np.asarray(kind), np.asarray(cond), np.asarray(spin)).items():
        rr = sorted(set(run[mask].tolist()))
        e = {"n_runs": len(rr), "n_windows": int(mask.sum()), "across_runs": {}, "pooled": {}}
        for k, v in m.items():
            # across runs: the run's value from ITS windows in this group (a spin group takes only the spin windows)
            pr = np.array([_agg_run(k, v[mask & (run == r)]) for r in rr])
            e["across_runs"][k] = [float(pr.mean()), float(pr.std()), float(pr.min()), float(pr.max())]
            vv = v[mask]
            if k.startswith("rmse"):
                e["pooled"][k] = dict(rms=float(np.sqrt(np.mean(vv ** 2))))
            elif k.startswith("rbias"):
                e["pooled"][k] = dict(mean=float(np.mean(vv)))
            else:
                e["pooled"][k] = dict(mean=float(np.mean(vv)), p90=float(np.percentile(vv, 90)), median=float(np.median(vv)),
                                      max=float(np.max(vv)))
        out[g] = e
    return out, per_run


# ----------------------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------------------
HEAD_GROUPS = ("grip/all", "slip/all", "slip_nospin/all", "spin/all")


def _fmt(e, k, style, dig=3):
    if k not in e[style]:
        return "–"
    if style == "across_runs":
        a = e[style][k]
        return f"{a[0]:.{dig}f} ± {a[1]:.{dig}f}"
    d = e[style][k]
    if "rms" in d:
        return f"{d['rms']:.{dig}f}"
    if "p90" in d:
        return f"{d['mean']:.{dig}f} ({d['p90']:.{dig}f})"
    return f"{d['mean']:+.{dig}f}"


def protocol_table(ps: dict, style: str | None = None, groups=HEAD_GROUPS) -> str:
    """Markdown table of one protocol's summary (ps = scores['protocols'][name])."""
    style = style or ps["summary_style"]
    hz = ps["horizons"]
    lab = "mean ± std across runs" if style == "across_runs" else "pooled over windows: mean (p90); RMSE pooled"
    lines = [f"{lab}", "",
             "| group | n runs / windows | T [s] | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position [m] | heading [deg] | wheel speed [m/s] | yaw-rate bias [rad/s] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        e = ps["groups"].get(g)
        if not e:
            continue
        for T in hz:
            lines.append(f"| {g.replace('/all', '')} | {e['n_runs']} / {e['n_windows']} | {T} | {_fmt(e, f'rmse_vxm@{T}', style)} | "
                         f"{_fmt(e, f'rmse_vym@{T}', style)} | {_fmt(e, f'rmse_r@{T}', style)} | {_fmt(e, f'pos@{T}', style)} | "
                         f"{_fmt(e, f'yaw@{T}', style, 1)} | {_fmt(e, f'rmse_vw@{T}', style)} | {_fmt(e, f'rbias@{T}', style)} |")
    return "\n".join(lines)


def tire_table(ps: dict, T: float, style: str | None = None) -> str:
    style = style or ps["summary_style"]
    lines = ["| group | n runs / windows | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position [m] | heading [deg] |", "|---|---|---|---|---|---|---|"]
    for kd in ("grip", "slip"):
        for c in CONDS:
            e = ps["groups"].get(f"{kd}/{c}")
            if not e:
                continue
            lines.append(f"| {kd} / {TIRE_NAME[c]} | {e['n_runs']} / {e['n_windows']} | {_fmt(e, f'rmse_vxm@{T}', style)} | {_fmt(e, f'rmse_vym@{T}', style)} | "
                         f"{_fmt(e, f'rmse_r@{T}', style)} | {_fmt(e, f'pos@{T}', style)} | {_fmt(e, f'yaw@{T}', style, 1)} |")
    return "\n".join(lines)


def settle_table(ps: dict) -> str:
    s = ps.get("settle_error")
    if not s:
        return ""
    lines = [f"Settle window: {s['settle_s']} s before the window start (physx), error at its end against the measured state "
             f"(before the re-sync{'' if s['resync'] else '; no re-sync: the window starts from this state'}). Mean (p90); velocities RMS.", "",
             "| group | n | position [m] | heading [deg] | vx [m/s] | vy [m/s] | yaw rate [rad/s] | wheel speed [m/s] |", "|---|---|---|---|---|---|---|---|"]
    for g, e in s["groups"].items():
        lines.append(f"| {g} | {e['n']} | {e['pos'][0]:.3f} ({e['pos'][1]:.3f}) | {e['yaw'][0]:.2f} ({e['yaw'][1]:.2f}) | {e['vx']:.3f} | {e['vy']:.3f} | {e['r']:.3f} | {e['vw']:.3f} |")
    return "\n".join(lines)


def settle_summary(se: dict, kind, spin, settle_s, resync) -> dict:
    kind = np.asarray(kind); spin = np.asarray(spin, bool)
    out = {"settle_s": settle_s, "resync": resync, "groups": {}}
    for g, mask in (("grip", kind == "grip"), ("slip", kind == "slip"), ("all", np.ones(len(kind), bool))):
        if not mask.any():
            continue
        rms = lambda a: float(np.sqrt(np.mean(a[mask] ** 2)))
        out["groups"][g] = dict(n=int(mask.sum()), pos=[float(se["pos"][mask].mean()), float(np.percentile(se["pos"][mask], 90))],
                                yaw=[float(np.degrees(se["yaw"][mask]).mean()), float(np.percentile(np.degrees(se["yaw"][mask]), 90))],
                                vx=rms(se["vx"]), vy=rms(se["vy"]), r=rms(se["r"]), vw=rms(se["vw"]))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "savefig.bbox": "tight"})
    return plt


def fig_tire_boxes(path, wm: dict, kind, cond, title, horizons=(1.0, 2.0)):
    """Per-tire box plots of the per-window position drift (and yaw-rate RMSE) at the given horizons, grip vs slip."""
    plt = _style()
    hz = [T for T in horizons if f"pos@{T}" in wm]
    fig, axes = plt.subplots(2, len(hz), figsize=(4.2 * len(hz), 6.2), squeeze=False)
    kind = np.asarray(kind); cond = np.asarray(cond)
    for j, T in enumerate(hz):
        for i, (key, lab) in enumerate(((f"pos@{T}", f"position drift at {T:g} s [m]"), (f"rmse_r@{T}", f"yaw-rate RMSE over {T:g} s [rad/s]"))):
            ax = axes[i, j]; data, labels, cols = [], [], []
            for kd, col in (("grip", BLUE), ("slip", ORANGE)):
                for c in CONDS:
                    s = (kind == kd) & (cond == c)
                    if s.any():
                        data.append(wm[key][s]); labels.append(f"{kd}\n{TIRE_NAME[c]}\n(n={s.sum()})"); cols.append(col)
            bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True, widths=0.6, medianprops=dict(color=INK))
            for patch, col in zip(bp["boxes"], cols):
                patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
            ax.set_ylabel(lab); ax.tick_params(axis="x", labelsize=7.5)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.savefig(path); plt.close(fig)


def fig_overlay(path, paths: dict, title):
    """paths: {run: dict(gt=(K, 2), pred=list of (K_i, 2) segments, starts=(M, 2))}: reset replay against the GLIM path."""
    plt = _style()
    runs = list(paths)
    fig, axes = plt.subplots(1, len(runs), figsize=(5.0 * len(runs), 4.8), squeeze=False)
    for ax, run in zip(axes[0], runs):
        p = paths[run]
        ax.plot(p["gt"][:, 0], p["gt"][:, 1], color=MUTED, lw=1.6, label="real car (GLIM)")
        for i, seg in enumerate(p["pred"]):
            ax.plot(seg[:, 0], seg[:, 1], color=BLUE, lw=1.0, label=p.get("label", "backend") if i == 0 else None)
        ax.plot(p["starts"][:, 0], p["starts"][:, 1], "o", ms=2.5, color=INK, label="reset")
        ax.set_aspect("equal"); ax.set_title(run, fontsize=9, color=INK); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=10, color=INK)
    fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# sensor scores (hook, not built)
# ----------------------------------------------------------------------------------------------------------------------
def sensor_scores(sensors: dict, truth: dict) -> dict:
    """Later step (plan section 3, step 6): sensor scores at the same GLIM pose, e.g. the 2D scan beam difference against
    the real /scan (scripts/compare_scan_real.py does the offline version), Mid-360 point distribution, IMU PSD.
    A backend that renders sensors puts them into StepOut.sensors; run_validate passes them here. Not implemented."""
    if sensors:
        raise NotImplementedError("sensor scores are a later step (docs/validation.md, 'sensor hook')")
    return {}


def load_scores(d: str) -> dict:
    with open(os.path.join(d, "scores.json")) as f:
        return json.load(f)
