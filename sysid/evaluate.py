"""Final comparison of all models on the same held-out windows (2 s horizon) + figures.

    ~/miniforge3/envs/imuchal/bin/python sysid/evaluate.py

Models (open loop from the measured state at the window start, inputs over the horizon):
  'meas' input mode  = measured wheel speed (ERPM) + servo command      -> tests vehicle / tire / steering model
  'cmd'  input mode  = cmd_erpm + servo command only                     -> what a simulator receives
    kin_meas, kin_cmd        kinematic bicycle (own fitted steering map, delay, lag; first-order speed lag in cmd mode)
    gym_asis (cmd)           current simulator: f1tenth-gym single track with dynamics.yaml, fed the Ackermann command the
                             stack would send (speed = cmd_erpm / 3447.54, steer = (servo - 0.41) / 0.5153)
    gym_cal (cmd)            same dynamics.yaml, but speed = cmd_erpm / k_erpm(cond) and steer = identified steering map
    gym_meas (meas)          same dynamics.yaml, desired speed = measured wheel speed, steer = identified steering angle
    lin_meas                 fitted single track, linear tires
    pac_meas                 fitted single track, Pacejka tires
    pac_cmd                  Pacejka + identified steering and drivetrain actuators, commands only
    pac_cmd_res              pac_cmd + small residual network (if present)
Writes out/metrics.json, out/table.md, out/fig/*.png
"""
import json
import os
import sys

import numpy as np
import torch

import baselines as BL
import common as C
import fit as F
from data import DT, RunSet
from model import CONDS, K_ERPM

EXP = os.path.join(C.OUT, "final")
FIG = os.path.join(C.OUT, "fig")
HZ = (0.5, 1.0, 2.0)
GROUPS = ("grip/all", "slip/all", "grip/unsuffixed", "grip/normal", "grip/slick", "slip/unsuffixed", "slip/normal", "slip/slick")


def load_all(zero_test_trim=True):
    """Load the final models. With zero_test_trim the per-run steering trims of the held-out runs are set to zero
    (headline numbers: no adaptation to a held-out run); the fitted nuisance trims of the fit runs are kept."""
    M = {}
    for name in ("pac_meas", "lin_meas", "pac_cmd", "pac_cmd_res"):
        p = os.path.join(EXP, name + ".pt")
        if os.path.exists(p):
            m, d = F.load_model(p)
            if zero_test_trim and m.cfg["run_trim"]:
                runs, fit_runs = d["extra"]["runs"], d["extra"]["fit_runs"]
                with torch.no_grad():
                    for i, r in enumerate(runs):
                        if r not in fit_runs:
                            m.trim[i] = 0.0
            M[name] = m
    for name in ("kin_meas", "kin_cmd"):
        p = os.path.join(EXP, name + ".pt")
        if os.path.exists(p):
            k = BL.Kinematic().double(); k.load_state_dict(torch.load(p, weights_only=False)["state"]); M[name] = k
    return M


def model_fns(M, rs):
    fns = {}
    pm = M["pac_meas"]
    x_cg, y_i, eps = float(pm.x_i()), float(pm.y_i()), float(pm.eps())
    lr_mine = pm.cfg["L"] * (1 - pm.cfg["lf_frac"])
    x_gym = x_cg + lr_mine - BL.GYM["lr"]                 # IMU ahead of the gym model's CG
    kc = torch.tensor([K_ERPM[c] for c in CONDS], dtype=torch.float64)

    def with_trim(m, mode):
        return lambda b: m.rollout(b, mode)
    if "kin_meas" in M:
        fns["kin_meas"] = ("meas", lambda b: M["kin_meas"].rollout(b, "meas"))
    if "kin_cmd" in M:
        fns["kin_cmd"] = ("cmd", lambda b: M["kin_cmd"].rollout(b, "cmd"))
    fns["gym_asis"] = ("cmd", lambda b: BL.gym_rollout(b, x_gym, y_i, eps, b["cmd"] / C.SPEED_TO_ERPM_GAIN, (b["servo"] - C.SERVO_OFFSET) / C.SERVO_GAIN))
    fns["gym_cal"] = ("cmd", lambda b: BL.gym_rollout(b, x_gym, y_i, eps, b["cmd"] / kc[b["cond"]][:, None], pm.steer_seq(b["servo"], b["cond"], b.get("rid")), steer_buffer=0))
    fns["gym_meas"] = ("meas", lambda b: BL.gym_rollout(b, x_gym, y_i, eps, b["vw_meas"], pm.steer_seq(b["servo"], b["cond"], b.get("rid")), steer_buffer=0))
    if "lin_meas" in M:
        fns["lin_meas"] = ("meas", with_trim(M["lin_meas"], "meas"))
    fns["pac_meas"] = ("meas", with_trim(pm, "meas"))
    for n in ("pac_cmd", "pac_cmd_res"):
        if n in M:
            fns[n] = ("cmd", with_trim(M[n], "cmd"))
    return fns


def table_md(res, order):
    lines = ["| model | input | group | n runs / windows | T [s] | vx RMSE [m/s] | vy RMSE [m/s] | r RMSE [rad/s] | pos drift [m] | yaw drift [deg] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in order:
        if name not in res:
            continue
        for g in ("grip/all", "slip/all"):
            s = res[name]["summary"].get(g)
            if not s:
                continue
            for T in HZ:
                f = lambda k: f"{s[k][0]:.3f} ± {s[k][1]:.3f}"
                lines.append(f"| {name} | {res[name]['mode']} | {g.split('/')[0]} | {s['n_runs']} / {s['n_windows']} | {T} | {f(f'rmse_vxm@{T}')} | {f(f'rmse_vym@{T}')} | {f(f'rmse_r@{T}')} | {f(f'pos@{T}')} | {s[f'yaw@{T}'][0]:.1f} ± {s[f'yaw@{T}'][1]:.1f} |")
    return "\n".join(lines)


def run_eval(M, rs, w, tag=""):
    fns = model_fns(M, rs); res = {}
    for name, (mode, fn) in fns.items():
        with torch.no_grad():
            ev = F.evaluate(fn, rs, w, HZ)
        summ, per_run = F.summarize(ev, w, rs, HZ)
        res[name] = dict(mode=mode, summary=summ, per_run=per_run)
        print(f"== {name} ({mode}) {tag}\n" + F.fmt_table(summ, GROUPS[:2]), flush=True)
    return res


def table_cond(res, names, T=1.0):
    lines = [f"| model | group | n runs / windows | vx RMSE [m/s] | vy RMSE [m/s] | r RMSE [rad/s] | pos drift [m] | yaw drift [deg] |", "|---|---|---|---|---|---|---|---|"]
    for name in names:
        if name not in res:
            continue
        for g in GROUPS[2:]:
            s = res[name]["summary"].get(g)
            if not s:
                continue
            f = lambda k: f"{s[k][0]:.3f} ± {s[k][1]:.3f}"
            lines.append(f"| {name} | {g} | {s['n_runs']} / {s['n_windows']} | {f(f'rmse_vxm@{T}')} | {f(f'rmse_vym@{T}')} | {f(f'rmse_r@{T}')} | {f(f'pos@{T}')} | {s[f'yaw@{T}'][0]:.1f} ± {s[f'yaw@{T}'][1]:.1f} |")
    return "\n".join(lines)


def main():
    torch.set_num_threads(4)
    os.makedirs(FIG, exist_ok=True)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs)
    fit_runs, test_runs = C.split_runs(runs)
    w = rs.windows(test_runs, 200, 100, 25)
    order = ["kin_meas", "gym_meas", "lin_meas", "pac_meas", "kin_cmd", "gym_asis", "gym_cal", "pac_cmd", "pac_cmd_res"]
    res = run_eval(load_all(True), rs, w)
    res_trim = run_eval({k: v for k, v in load_all(False).items() if k in ("pac_meas", "pac_cmd", "lin_meas", "pac_cmd_res")}, rs, w, "(per-run steering trim calibrated)")
    # fit-run numbers of the main models (to show the generalisation gap)
    w_fit = rs.windows(fit_runs, 200, 100, 25)
    res_fit = run_eval({k: v for k, v in load_all(True).items() if k in ("pac_meas", "pac_cmd")}, rs, w_fit, "(FIT runs)")
    json.dump(dict(horizons=HZ, test_runs=test_runs, fit_runs=fit_runs, models=res, models_trim_calibrated={k: v for k, v in res_trim.items() if k.startswith(("pac", "lin"))},
                   models_on_fit_runs={k: v for k, v in res_fit.items() if k.startswith("pac")}), open(os.path.join(C.OUT, "metrics.json"), "w"), indent=1)
    md = "### Held-out runs, grip vs slip (mean ± std across runs)\n\n" + table_md(res, order)
    md += "\n\n### Held-out runs per condition, horizon 1 s\n\n" + table_cond(res, ["gym_asis", "pac_meas", "pac_cmd"])
    md += "\n\n### Same models with the steering trim of each held-out run calibrated on that run (1 scalar per run)\n\n" + table_md(res_trim, ["pac_meas", "pac_cmd", "pac_cmd_res"])
    md += "\n\n### Fit runs (for the generalisation gap)\n\n" + table_md(res_fit, ["pac_meas", "pac_cmd"])
    open(os.path.join(C.OUT, "table.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
