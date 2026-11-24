"""Figures for the report (out/fig/*.png).

    ~/miniforge3/envs/imuchal/bin/python sysid/figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import common as C
import evaluate as E
import fit as F
from data import DT, RunSet
from model import CONDS, K_ERPM

FIG = os.path.join(C.OUT, "fig")
COL = dict(real="k", kin_cmd="#999999", gym_asis="#d95f02", gym_cal="#e6ab02", pac_meas="#1b9e77", pac_cmd="#7570b3", pac_cmd_res="#e7298a", lin_meas="#66a61e", kin_meas="#bbbbbb", gym_meas="#a6761d")
LAB = dict(real="real car", kin_cmd="kinematic (cmd)", gym_asis="current sim: dynamics.yaml (cmd)", gym_cal="dynamics.yaml + identified actuators maps (cmd)",
           pac_meas="fitted Pacejka (measured wheel speed)", pac_cmd="fitted Pacejka + actuators (cmd only)", pac_cmd_res="... + residual net",
           lin_meas="fitted linear tires (meas)", kin_meas="kinematic (meas)", gym_meas="dynamics.yaml (measured wheel speed, identified steering)")


@torch.no_grad()
def overlay(rs, fns, run, t_start, n_win=8, names=("gym_asis", "kin_cmd", "pac_meas", "pac_cmd"), fn_out=None, title=None):
    """Consecutive 2 s windows; every model restarts from the measured state at each window start."""
    w = rs.windows([run], 200, 100, 200, min_speed=-1.0)
    t0s = rs.X[w["start"] + 100, rs.ci["t"]].numpy()
    sel = torch.as_tensor(np.where(t0s >= t_start)[0][:n_win])
    b = rs.batch(w, sel)
    outs = {n: fns[n][1](b) for n in names if n in fns}
    fig, ax = plt.subplots(5, 1, figsize=(15, 14), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 3, 1.5, 1.5]))
    for i in range(len(sel)):
        tt = float(b["t0"][i]) + np.arange(201) * DT
        for a, k in zip(ax[:3], ["vxm", "vym", "r"]):
            a.plot(tt, b["tgt"][k][i].numpy(), color="k", lw=2.2, label=LAB["real"] if i == 0 else None)
            for n, o in outs.items():
                a.plot(tt, o[k][i].numpy(), color=COL[n], lw=1.3, label=LAB[n] if i == 0 else None)
            a.axvline(tt[0], color="0.85", lw=0.8)
        ax[3].plot(tt, b["cmd"][i, 100:].numpy() / K_ERPM[C.cond_of(run)], color="tab:red", lw=1, label="cmd_erpm / k" if i == 0 else None)
        ax[3].plot(tt, b["tgt"]["vw"][i].numpy(), color="tab:green", lw=1, label="measured wheel speed" if i == 0 else None)
        if "pac_cmd" in outs:
            ax[3].plot(tt, outs["pac_cmd"]["vw"][i].numpy(), color=COL["pac_cmd"], lw=1, ls="--", label="model wheel speed (cmd only)" if i == 0 else None)
        ax[4].plot(tt, b["servo"][i, 100:].numpy(), color="tab:blue", lw=1)
    ax[0].set_ylabel("vx at IMU [m/s]"); ax[1].set_ylabel("vy at IMU [m/s]"); ax[2].set_ylabel("yaw rate [rad/s]"); ax[3].set_ylabel("wheel speed [m/s]"); ax[4].set_ylabel("servo cmd"); ax[4].set_xlabel("time in run [s]")
    ax[0].legend(loc="upper right", ncol=2, fontsize=8); ax[3].legend(loc="upper right", ncol=3, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title(title or f"{run}: open-loop 2 s rollouts, restarted from the measured state at every grey line")
    fig.tight_layout(); fig.savefig(fn_out or os.path.join(FIG, f"overlay_{run}.png"), dpi=80); plt.close(fig)


def tire_curves(m, fn_out):
    s = np.linspace(0, 1.2, 400); st = torch.as_tensor(s)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for i, cond in enumerate(CONDS):
        tp = m.tire_params(torch.tensor([i]))
        for a, ls, lab in (("f", "-", "front"), ("r", "--", "rear")):
            mu = m.mf(st, tp["B" + a], tp["C" + a], tp["D" + a], tp["E" + a]).detach().numpy()
            ax[i].plot(np.degrees(np.arctan(s)), mu, ls, lw=2, label=f"{lab}: lateral, mu(slip angle)")
            ax[i].plot(np.degrees(np.arctan(s)), np.interp(s * float(tp["kx"]), s, mu, right=mu[-1]), ls, lw=1, color="0.5", label=f"{lab}: longitudinal, mu(slip ratio), x axis = atan(kappa)")
        ax[i].set_title(f"{cond}"); ax[i].set_xlabel("slip angle [deg]  (or atan(slip ratio))"); ax[i].grid(alpha=0.3)
    ax[0].set_ylabel("force / normal load"); ax[0].legend(fontsize=7)
    fig.suptitle("Fitted axle friction curves (magic formula on the combined slip)"); fig.tight_layout(); fig.savefig(fn_out, dpi=80); plt.close(fig)


def steering_fig(m, fn_out):
    import actuators as A
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    L = m.cfg["L"]
    for c, col in zip(CONDS, ("tab:blue", "tab:green", "tab:orange")):
        X = []
        for run in [r for r in runs if C.cond_of(r) == c]:
            d = C.load(run); t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; sv = np.interp(t - 0.08, t, d["servo"]); vw = d["erpm"] / K_ERPM[c]
            mk = (vx > 0.5) & (vx < 2.5) & (np.abs(vx * r) < 1.0) & (np.abs(np.gradient(vx, t)) < 1.0) & (np.abs(vw - vx) < 0.15) & (np.abs(d["vy_i"]) < 0.25)
            X.append(np.c_[sv[mk], np.arctan(L * r[mk] / vx[mk])][::7])
        X = np.concatenate(X); ax[0].plot(X[:, 0], np.degrees(X[:, 1]), ".", ms=1.5, color=col, alpha=0.4, label=f"{c}: atan(L r / vx), |ay| < 1 m/s2, v < 2.5 m/s")
    xs = np.linspace(0.1, 0.72, 100)
    with torch.no_grad():
        s0 = m.s0(); s0 = float(s0.mean())
        dl = float(m.sg()) * (xs - s0) + float(m.sc3()) * (xs - s0) ** 3
    ax[0].plot(xs, np.degrees(dl), "k-", lw=2, label=f"identified: delta = {float(m.sg()):.3f} (servo - {s0:.4f})")
    ax[0].plot(xs, np.degrees((xs - C.SERVO_OFFSET) / C.SERVO_GAIN), "r--", lw=1.5, label="vesc.yaml: (servo - 0.41) / 0.5153")
    ax[0].set_xlabel("servo command"); ax[0].set_ylabel("steering angle [deg]"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8); ax[0].set_title("Static steering map")
    # step response of the identified actuator
    T = 60; u = torch.zeros(1, T, dtype=torch.float64) + s0; u[:, 10:] = s0 + 0.2
    with torch.no_grad():
        d = m.steer_seq(u, torch.tensor([1]))[0].numpy()
    tt = (np.arange(T) - 10) * DT
    ax[1].plot(tt, np.degrees(float(m.sg()) * (u[0].numpy() - s0)), "r--", label="command (static map)"); ax[1].plot(tt, np.degrees(d), "k-", lw=2, label="identified actuator")
    ax[1].set_xlabel("time after a 0.2 servo-unit step [s]"); ax[1].set_ylabel("steering angle [deg]"); ax[1].grid(alpha=0.3); ax[1].legend()
    txt = f"delay {float(m.tau_d()) * 1e3:.0f} ms, lag {float(m.tau_s()) * 1e3:.0f} ms" + (f", rate limit {float(m.s_rate()) * float(m.sg()):.1f} rad/s" if m.cfg["steer_rate"] else "")
    ax[1].set_title("Steering actuator: " + txt)
    fig.tight_layout(); fig.savefig(fn_out, dpi=80); plt.close(fig)


@torch.no_grad()
def long_openloop(rs, m, run, t_start, dur, fn_out, gym=True):
    """One long open-loop simulation from the measured state at t_start, commands only (plus the current simulator)."""
    H = int(round(dur / DT)); w = rs.windows([run], H, 100, 10, min_speed=-1.0)
    t0s = rs.X[w["start"] + 100, rs.ci["t"]].numpy(); sel = torch.as_tensor([int(np.argmin(np.abs(t0s - t_start)))])
    b = rs.batch(w, sel); o = m.rollout(b, "cmd"); tt = float(b["t0"][0]) + np.arange(H + 1) * DT
    k = K_ERPM[C.cond_of(run)]
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    ax[0].plot(tt, b["cmd"][0, 100:].numpy() / k, color="tab:red", lw=1, label="cmd_erpm / k_erpm")
    ax[0].plot(tt, b["tgt"]["vw"][0].numpy(), color="tab:green", lw=2, label="wheel speed, measured"); ax[0].plot(tt, o["vw"][0].numpy(), color="tab:green", ls="--", lw=1.5, label="wheel speed, model")
    ax[0].plot(tt, b["tgt"]["vxm"][0].numpy(), "k", lw=2, label="vx, measured"); ax[0].plot(tt, o["vxm"][0].numpy(), color=COL["pac_cmd"], lw=1.5, label="vx, model (commands only)")
    if gym:
        import baselines as BL
        pm = m; lr_mine = pm.cfg["L"] * (1 - pm.cfg["lf_frac"])
        g = BL.gym_rollout(b, float(pm.x_i()) + lr_mine - BL.GYM["lr"], float(pm.y_i()), float(pm.eps()), b["cmd"] / C.SPEED_TO_ERPM_GAIN, (b["servo"] - C.SERVO_OFFSET) / C.SERVO_GAIN)
        ax[0].plot(tt, g["vxm"][0].numpy(), color=COL["gym_asis"], lw=1.2, label="vx, current simulator")
        ax[2].plot(tt, g["r"][0].numpy(), color=COL["gym_asis"], lw=1.2); ax[3].plot(tt, g["vym"][0].numpy(), color=COL["gym_asis"], lw=1.2)
    ax[0].set_ylabel("[m/s]"); ax[0].legend(ncol=3, fontsize=8)
    ax[1].plot(tt, b["tgt"]["cur"][0].numpy(), "k", lw=1.5, label="motor current, measured"); ax[1].plot(tt[:-1], o["cur"][0].numpy()[:H], color=COL["pac_cmd"], lw=1.2, label="model"); ax[1].set_ylabel("[A]"); ax[1].legend(fontsize=8)
    ax[2].plot(tt, b["tgt"]["r"][0].numpy(), "k", lw=2); ax[2].plot(tt, o["r"][0].numpy(), color=COL["pac_cmd"], lw=1.5); ax[2].set_ylabel("yaw rate [rad/s]")
    ax[3].plot(tt, b["tgt"]["vym"][0].numpy(), "k", lw=2); ax[3].plot(tt, o["vym"][0].numpy(), color=COL["pac_cmd"], lw=1.5); ax[3].set_ylabel("vy [m/s]"); ax[3].set_xlabel("time in run [s]")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title(f"{run}: ONE open-loop simulation of {dur:.0f} s from the state at t = {t_start:.1f} s, commands only")
    fig.tight_layout(); fig.savefig(fn_out, dpi=80); plt.close(fig)


def horizon_curves(metrics, fn_out, names=("kin_cmd", "gym_asis", "gym_cal", "pac_meas", "pac_cmd", "pac_cmd_res")):
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for j, g in enumerate(("grip/all", "slip/all")):
        for i, (q, lab) in enumerate((("rmse_vxm", "vx RMSE [m/s]"), ("rmse_vym", "vy RMSE [m/s]"), ("rmse_r", "yaw-rate RMSE [rad/s]"), ("pos", "position drift [m]"))):
            a = ax[j, i]
            for n in names:
                if n not in metrics["models"]:
                    continue
                s = metrics["models"][n]["summary"].get(g)
                if not s:
                    continue
                hz = [h for h in metrics["horizons"] if f"{q}@{h}" in s]
                y = np.array([s[f"{q}@{h}"][0] for h in hz]); e = np.array([s[f"{q}@{h}"][1] for h in hz])
                a.errorbar(hz, y, yerr=e, color=COL[n], marker="o", capsize=3, lw=1.5, label=LAB[n])
            a.set_title(f"{g.split('/')[0]} runs: {lab}"); a.set_xlabel("horizon [s]"); a.grid(alpha=0.3); a.set_yscale("log")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Held-out runs: open-loop error vs horizon (mean over runs, bars = std across runs)"); fig.tight_layout(); fig.savefig(fn_out, dpi=80); plt.close(fig)


def main():
    torch.set_num_threads(4); os.makedirs(FIG, exist_ok=True)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs); M = E.load_all(); fns = E.model_fns(M, rs)
    overlay(rs, fns, "fast_normal_2", 12.0); overlay(rs, fns, "spin_2", 2.0); overlay(rs, fns, "donut_slick_2", 6.0); overlay(rs, fns, "fast_2", 20.0)
    overlay(rs, fns, "overshoot_slick_2", 20.0); overlay(rs, fns, "very_fast_normal_2", 10.0); overlay(rs, fns, "slow_normal_2", 20.0); overlay(rs, fns, "donut_normal_2", 6.0)
    tire_curves(M["pac_meas"], os.path.join(FIG, "tire_curves.png"))
    steering_fig(M["pac_meas"], os.path.join(FIG, "steering.png"))
    if "pac_cmd" in M:
        for run, ts, dur in (("launch_2", 5.5, 8.0), ("launch_normal_2", 4.0, 8.0), ("launch_slick_2", 1.0, 8.0), ("fast_normal_2", 12.0, 8.0)):
            long_openloop(rs, M["pac_cmd"], run, ts, dur, os.path.join(FIG, f"openloop_{run}.png"))
    p = os.path.join(C.OUT, "metrics.json")
    if os.path.exists(p):
        horizon_curves(json.load(open(p)), os.path.join(FIG, "error_vs_horizon.png"))


if __name__ == "__main__":
    main()
