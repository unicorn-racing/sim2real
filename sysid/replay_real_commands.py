"""Replay of the real car's recorded VESC commands through the simulator's car model, with resets to the measured state.

    cd sysid && ~/miniforge3/envs/imuchal/bin/python replay_real_commands.py [--out DIR]

Question: how close is `SingleTrackModel` with out/vehicle_params.yaml (what the racing simulator steps every 5 ms,
unicorn_sim/sim/single_track.py) to the real car when it gets the car's own commands, and how much does the
run-to-run steering zero (play in the steering linkage) matter?

1. Replay. Held-out runs (index >= 2, `common.split_runs`; `damaged_*` never used). The recorded `cmd_erpm` and `servo`
   go into SingleTrackModel with the run's tire set (no suffix = "taped", `_normal`, `_slick`). Every T seconds the
   model is reset to the measured state; errors are taken at the end of each window, in the ground-truth frame
   (`imu_pose`, `imu_velocity`). Step 5 ms (as the simulator: SingleTrackDriver builds the model with internal_dt = dt)
   and 10 ms (the fit; the data decimated 200 -> 100 Hz as in data.RunSet). T = 0.5 ... 5 s, tables for T = 2 and 5 s.
   Plus one open-loop replay of a whole grip lap.
2. Per-run steering zero instead of the model's servo_zero: the quasi-kinematic least squares of
   actuators.steering_static (same sample mask, 80 ms servo lag, kinematic angle atan(L r / vx), gain and offset fitted)
   on the first 20 % of each run (time); evaluated only on windows inside the remaining 80 %, where the fixed zero is
   evaluated again on the same windows. Runs with fewer than 300 such samples in the first 20 % (the threshold of
   steering_static) keep the fixed zero; a sensitivity variant takes every run with >= 30 samples.
   Reference only (not out of sample): the per-run trims that the rollout fit (exp.py) calibrated on the WHOLE held-out
   run (out/final/pac_cmd.pt). They were fitted to the 1 s rollout loss of vx, vy, r, not to position drift, so they are a
   comparison, not a bound.
3. Figures (Korean labels): (a) paths with 5 s resets, (b) position error vs window length, (c) one open-loop lap.

Reset state (as the held-out evaluation, evaluate.py, and the numpy check of export.py): over 1 s before the reset the
steering filter, the delay buffers and the speed controller's ramp/integrator are replayed with the recorded commands
and the measured ERPM; at the reset vx, vy, r come from the measurement (smoother velocity of the IMU point, 10 Hz
low-passed gyro), a_lt / a_lat from the measured accelerations, wheel speed from the measured ERPM, the integrator from
the measured motor current, and the pose from the GLIM pose (IMU point; CG via the identified lever arm and axis yaw).
Windows where nothing moves (max(|v|, wheel speed) <= 0.3 m/s over the window) are dropped, as in data.RunSet.windows.
A check reruns the README's held-out windows (2 s, every 0.25 s) with this code and compares with out/metrics.json.

Only reads the repo and the prepared runs; writes PNG / JSON / MD into --out. No __pycache__ is written.
"""
import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True          # importing common / single_track_model must not leave __pycache__ files in the repo

import numpy as np
import yaml

import common as C
from single_track_model import SingleTrackModel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

OUT_DEFAULT = s2r_paths.results("2026-11-14-replay-real-commands")   # $SIM2REAL_RESULTS/...
PARAMS_FILE = os.path.join(C.OUT, "vehicle_params.yaml")
ACT_FILE = os.path.join(C.OUT, "actuators.json")
METRICS_FILE = os.path.join(C.OUT, "metrics.json")
PAC_FILE = os.path.join(C.OUT, "final", "pac_cmd.pt")
C2DO_FILE = os.path.join(C.OUT, "exp", "c2_do.json")
STEPS = (0.005, 0.01)                   # model step [s]: simulator, fit
T_LIST = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
T_TABLE = (2.0, 5.0)
HIST_S = 1.0                            # actuator history replayed before each reset (evaluate.py: n_hist = 100 at 10 ms)
MIN_SPEED = 0.3                         # data.RunSet.windows
FRAC = 0.2                              # the zero is estimated on the first 20 % of each run
N_MIN, N_MIN_LO = 300, 30               # quasi-kinematic samples needed (steering_static: 300) / sensitivity variant
FIG_RUNS = ("fast_normal_2", "launch_2", "spin_2")     # runs the README figures already use
OPEN_LOOP_RUN = "fast_normal_2"
VARIANTS = ("fixed", "static", "static_lo", "insample")
GROUPS = ("grip", "slip")
TIRE_KO = {"unsuffixed": "종이테이프", "normal": "normal", "slick": "slick"}
# dataviz reference palette (light): series, text ink, chrome
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


# ----------------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------------
def load_run(run, dec, kerpm):
    """Arrays of one prepared run on the model grid (200 Hz / dec), built like data.RunSet.__init__ (same channels)."""
    d = C.load(run)
    sl = slice(0, None, dec)
    t = d["t"][sl]
    vxm, vym = d["vx_i"][sl], d["vy_i"][sl]
    r = d["r_lp"][sl]
    ax = np.gradient(vxm, t) - r * vym; ay = np.gradient(vym, t) + r * vxm
    a = dict(t=t, vxm=vxm, vym=vym, r=r, yaw=d["yaw"][sl], px=d["pos"][sl, 0], py=d["pos"][sl, 1], erpm=d["erpm"][sl],
             vw_meas=d["erpm"][sl] / kerpm[C.cond_of(run)], cur=d["cur"][sl], servo=d["servo"][sl], cmd=d["cmd_erpm"][sl], ax=ax, ay=ay)
    a["speed"] = np.maximum(np.hypot(vxm, vym), np.abs(a["vw_meas"]))       # what RunSet.windows thresholds
    return a


def check_loader(runs, kerpm):
    """The 100 Hz arrays here must be those of data.RunSet (which the README evaluation used)."""
    import torch  # noqa: F401  (data.py needs it)
    from data import CH, RunSet
    rs = RunSet(runs); X = rs.X.numpy(); worst = 0.0
    for run in runs:
        a = load_run(run, 2, kerpm); o, n = rs.off[run], rs.len[run]
        for i, k in enumerate(CH):
            if k in a:                                                  # every channel used here (not duty)
                worst = max(worst, float(np.max(np.abs(X[o:o + n, i] - a[k]))))
    return worst


# ----------------------------------------------------------------------------------------------------------------------
# steering zero: the quasi-kinematic samples of actuators.steering_static
# ----------------------------------------------------------------------------------------------------------------------
def kinematic_samples(run, kc, L=0.33, lag=0.08):
    """Same mask, lag and kinematic angle as actuators.steering_static. Returns t, mask, lagged servo, kinematic angle."""
    d = C.load(run); t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; sv = np.interp(t - lag, t, d["servo"]); vw = d["erpm"] / kc[C.cond_of(run)]
    ay = vx * r; ax = np.gradient(vx, t)
    m = (vx > 0.8) & (np.abs(ay) < 0.8) & (np.abs(ax) < 1.0) & (np.abs(vw - vx) < 0.15) & (np.abs(d["vy_i"]) < 0.25)
    y = np.full(len(t), np.nan); y[m] = np.arctan(L * r[m] / vx[m])
    return t, m, sv, y


def zero_fit(sv, y, sg_model):
    """Least squares y = g (sv - s0) with g and s0 free (as the per-tire-set fit of steering_static), plus two
    single-parameter variants for comparison: g fixed to the model's gain, and the median with g = 1.47 (per-run value
    of steering_static)."""
    n = len(sv)
    out = dict(n=int(n))
    if n >= 2 and np.ptp(sv) > 0:
        co = np.linalg.lstsq(np.c_[sv, np.ones(n)], y, rcond=None)[0]
        out.update(s0_ls=float(-co[1] / co[0]), gain_ls=float(co[0]), rms_ls_deg=float(np.degrees(np.std(y - np.c_[sv, np.ones(n)] @ co))))
    if n >= 1:
        out.update(s0_fixed_gain=float(np.mean(sv - y / sg_model)), s0_median_147=float(np.median(sv - y / 1.47)))
    return out


def estimate_zeros(test_runs, fit_runs, kc, sg_model, act):
    """Per-run zero from the first 20 % of each held-out run, and the whole-run values for reference."""
    res = {}
    for run in test_runs + fit_runs:
        t, m, sv, y = kinematic_samples(run, kc)
        t20 = FRAC * t[-1]
        first = m & (t < t20)
        res[run] = dict(t_end=float(t[-1]), t20=float(t20), first20=zero_fit(sv[first], y[first], sg_model), whole=zero_fit(sv[m], y[m], sg_model))
    # check: the mask reproduces steering_static's per-run values (median, gain 1.47, >= 300 samples, whole run)
    ref = act["steering_zero_per_run"]; dev = []
    for run, v in ref.items():
        if run in res:
            w = res[run]["whole"]; dev.append(abs(w["s0_median_147"] - v["s0"])); assert w["n"] == v["n"], (run, w["n"], v["n"])
    return res, dict(runs_compared=len(dev), max_abs_diff_s0=float(max(dev)) if dev else None)


def insample_zeros(s0_model):
    """Steering trims the rollout fit calibrated per run on whole runs (exp.py calibrate_trim), from out/final/pac_cmd.pt."""
    import torch
    d = torch.load(PAC_FILE, map_location="cpu", weights_only=False)
    trim = d["state"]["trim"].numpy(); runs = d["extra"]["runs"]
    assert abs(float(d["summary"]["s0"]) - s0_model) < 1e-5
    return {r: float(s0_model + trim[i]) for i, r in enumerate(runs)}


def trim_spread(ins, s0_model, sg):
    """Spread of the per-run trims: final command-mode model (pac_cmd.pt) and out/exp/c2_do.json (README section 4). Degrees in the
    README's convention: sg * trim, + = the zero moves to a larger servo value (wheels further right at the same command)."""
    out = {}
    for name, trims in (("pac_cmd", {r: z - s0_model for r, z in ins.items()}), ("c2_do", json.load(open(C2DO_FILE)).get("trim", {}))):
        deg = {r: float(np.degrees(sg * t)) for r, t in trims.items()}
        v = np.array(list(deg.values()))
        out[name] = dict(n=len(v), std_servo=float(np.std(list(trims.values()))), std_deg=float(v.std()), min_deg=float(v.min()), max_deg=float(v.max()),
                         min_run=min(deg, key=deg.get), max_run=max(deg, key=deg.get))
    return out


def trim_vs_turning(ins, s0_model, sg):
    """Does the per-run trim follow the turning direction (as left/right play would)? Mean yaw rate while moving per run."""
    rows = {}
    for run, z in ins.items():
        d = C.load(run); r = d["r_lp"]; mv = np.hypot(d["vx_i"], d["vy_i"]) > 0.5
        rows[run] = dict(kind=C.kind_of(run), angle_change_deg=float(np.degrees(-sg * (z - s0_model))), mean_r=float(r[mv].mean()),
                         frac_left=float((r[mv] > 0.1).mean()), frac_right=float((r[mv] < -0.1).mean()))
    t = np.array([v["angle_change_deg"] for v in rows.values()]); m = np.array([v["mean_r"] for v in rows.values()])
    g = np.array([v["kind"] == "grip" for v in rows.values()])
    return dict(note="angle_change_deg: change of the wheel angle at a fixed servo command by the trim of pac_cmd.pt (negative = more to the right); "
                     "mean_r: mean yaw rate while |v| > 0.5 m/s (positive = left)",
                corr_all=float(np.corrcoef(t, m)[0, 1]), corr_grip=float(np.corrcoef(t[g], m[g])[0, 1]), corr_slip=float(np.corrcoef(t[~g], m[~g])[0, 1]), runs=rows)


# ----------------------------------------------------------------------------------------------------------------------
# replay
# ----------------------------------------------------------------------------------------------------------------------
def gather(a, j, H, n_hist):
    """Inputs and targets of the windows of one run that reset at indices j (model grid)."""
    j = np.asarray(j, dtype=int)
    ih = j[:, None] + np.arange(-n_hist, H + 1)[None, :]
    iz = j[:, None] + np.arange(H + 1)[None, :]
    w = {k: a[k][ih] for k in ("servo", "cmd", "erpm")}
    w.update({"gt_" + k: a[k][iz] for k in ("px", "py", "yaw", "r", "vxm", "vym")})
    w.update({k + "0": a[k][j] for k in ("vxm", "vym", "r", "ax", "ay", "cur", "px", "py", "yaw")})
    return w


def cat(ws):
    return {k: np.concatenate([w[k] for w in ws]) for k in ws[0]}


def replay(params, cond, h, w, s0, n_hist, keep_path=False):
    """Run SingleTrackModel on N windows at once (one model 'car' per window). w: from gather() (concatenated), s0: (N,)
    steering zero per window. Returns per-sample errors (N, H+1) against the ground truth and optionally the IMU path."""
    car = SingleTrackModel(params, condition=cond, internal_dt=h)      # as SingleTrackDriver: internal_dt = dt
    servo, cmd, erpm = w["servo"], w["cmd"], w["erpm"]
    N, L = servo.shape; H = L - n_hist - 1
    s = car.init_state(n=N)
    car.s0 = np.asarray(s0, dtype=float) * np.ones(N)                 # the zero of steer_map, per window
    d = car.d
    # history: steering filter, delay buffers, speed controller on the measured ERPM (export.check_numpy, vectorised)
    s["servo_f"] = servo[:, 0].copy(); s["delta"] = car.steer_map(s["servo_f"])
    s["servo_buf"] = np.tile(servo[:, 0], (s["servo_buf"].shape[0], 1)); s["cmd_buf"] = np.tile(cmd[:, 0], (s["cmd_buf"].shape[0], 1))
    s["sp"] = np.where(np.abs(cmd[:, 0]) < 1.0, 0.0, erpm[:, 0]); s["integ"] = np.zeros(N)
    a_s = 1.0 - math.exp(-h / car.tau_s)
    for k in range(n_hist):
        sb = np.roll(s["servo_buf"], -1, axis=0); sb[-1] = servo[:, k]
        cb = np.roll(s["cmd_buf"], -1, axis=0); cb[-1] = cmd[:, k]
        u = car._delayed(sb, car.tau_d, h)
        st = a_s * (u - s["servo_f"])
        if car.s_rate is not None:
            st = np.clip(st, -car.s_rate * h, car.s_rate * h)
        s["servo_f"] = s["servo_f"] + st; s["delta"] = car.steer_map(s["servo_f"])
        _, s["sp"], s["integ"] = car._pid(car._delayed(cb, d["delay"] + h, h), erpm[:, k], s["sp"], s["integ"], h)
        s["servo_buf"], s["cmd_buf"] = sb, cb
    # reset to the measured state
    e0 = s["sp"] - erpm[:, n_hist]; sg0 = np.sign(erpm[:, n_hist] + 0.1 * s["sp"] + 1e-9)
    pm0 = np.clip(sg0 * d["kp"] * e0, -d["p_limit_brake"], d["p_limit_drive"])
    s["integ"] = np.where(np.abs(s["sp"]) >= d["min_erpm"], np.clip(sg0 * (sg0 * w["cur0"] - pm0), -d["i_max"], d["i_max"]), 0.0)
    s["vw"] = erpm[:, n_hist] / car.kerpm
    yaw = w["yaw0"] + car.eps                                          # vehicle axes = measured (IMU-derived) axes + eps
    s["yaw"] = yaw.copy()
    s["x"] = w["px0"] - (np.cos(yaw) * car.x_i - np.sin(yaw) * car.y_i)
    s["y"] = w["py0"] - (np.sin(yaw) * car.x_i + np.cos(yaw) * car.y_i)
    s = car.state_from_imu(s, w["vxm0"], w["vym0"], w["r0"]); s["a_lt"] = w["ax0"].copy(); s["a_lat"] = w["ay0"].copy()
    E = {k: np.zeros((N, H + 1)) for k in ("pos", "head", "r", "vx", "vy")}
    path = np.zeros((N, H + 1, 3)) if keep_path else None
    for k in range(H + 1):
        xm, ym, pm = car.imu_pose(s); vxm, vym = car.imu_velocity(s)
        E["pos"][:, k] = np.hypot(xm - w["gt_px"][:, k], ym - w["gt_py"][:, k])
        E["head"][:, k] = np.degrees(np.abs(pm - w["gt_yaw"][:, k]))      # both unwrapped, as fit.evaluate
        E["r"][:, k] = s["r"] - w["gt_r"][:, k]
        E["vx"][:, k] = vxm - w["gt_vxm"][:, k]; E["vy"][:, k] = vym - w["gt_vym"][:, k]
        if keep_path:
            path[:, k] = np.c_[xm, ym, pm]
        if k == H:
            break
        s = car.step(s, (cmd[:, n_hist + k], servo[:, n_hist + k]), h)
    return E, path


def window_metrics(E, k):
    """Metrics of a window of length k samples: position / heading error at k, rms of r, vx, vy over [0, k]."""
    rms = lambda e: np.sqrt(np.mean(e[:, :k + 1] ** 2, axis=1))
    return dict(pos=E["pos"][:, k], head=E["head"][:, k], r=rms(E["r"]), vx=rms(E["vx"]), vy=rms(E["vy"]), r_bias=np.mean(E["r"][:, :k + 1], axis=1))


def stats(m, runs):
    """m: dict of per-window arrays; runs: run name per window. Pooled over windows (mean, p90; rms for the rms metrics)
    and README style (per run: mean of drift, rms of rmse; then mean / std across runs)."""
    runs = np.asarray(runs); u = sorted(set(runs.tolist()))
    if len(runs) == 0:
        return dict(n_runs=0, n_windows=0), {}
    out = dict(n_runs=len(u), n_windows=int(len(runs)),
               pos_mean=float(m["pos"].mean()), pos_p90=float(np.percentile(m["pos"], 90)), pos_max=float(m["pos"].max()),
               head_mean=float(m["head"].mean()), head_p90=float(np.percentile(m["head"], 90)),
               r_rms=float(np.sqrt(np.mean(m["r"] ** 2))), vx_rms=float(np.sqrt(np.mean(m["vx"] ** 2))), vy_rms=float(np.sqrt(np.mean(m["vy"] ** 2))),
               r_bias=float(np.mean(m["r_bias"])))
    per = {}
    for r in u:
        s = runs == r
        per[r] = dict(n=int(s.sum()), pos=float(m["pos"][s].mean()), head=float(m["head"][s].mean()),
                      r=float(np.sqrt(np.mean(m["r"][s] ** 2))), vx=float(np.sqrt(np.mean(m["vx"][s] ** 2))), vy=float(np.sqrt(np.mean(m["vy"][s] ** 2))),
                      r_bias=float(np.mean(m["r_bias"][s])))
    out["across_runs"] = {k: [float(np.mean([per[r][k] for r in u])), float(np.std([per[r][k] for r in u]))] for k in ("pos", "head", "r", "vx", "vy")}
    return out, per


def reset_starts(a100, k_first, H100):
    """Reset indices (100 Hz grid) every H100 samples from k_first; full windows only; windows that do not move dropped."""
    n = len(a100["t"])
    ks = np.arange(k_first, n - H100, H100)
    keep = np.array([a100["speed"][k:k + H100 + 1].max() > MIN_SPEED for k in ks], dtype=bool) if len(ks) else np.zeros(0, bool)
    return ks[keep], int(len(ks))


# ----------------------------------------------------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------------------------------------------------
def readme_check(params, test_runs, D, s0_fixed, s0_ins):
    """The README held-out windows (2 s horizon, start every 0.25 s, data.RunSet.windows(test, 200, 100, 25)) at 10 ms,
    metrics as fit.evaluate / fit.summarize, compared with out/metrics.json (pac_cmd, with and without the trims)."""
    ref = json.load(open(METRICS_FILE)); n_hist, H, stride = 100, 200, 25
    res = {}
    for var, ref_key in (("fixed", "models"), ("insample", "models_trim_calibrated")):
        per_run = {}
        for cond in C.CONDS:
            rr = [r for r in test_runs if C.cond_of(r) == cond]; ws, lab, z = [], [], []
            for run in rr:
                a = D[0.01][run]; n = len(a["t"]); T = n_hist + H + 1
                i = np.arange(0, n - T, stride)
                i = i[np.array([a["speed"][k + n_hist:k + T].max() > MIN_SPEED for k in i], dtype=bool)]
                ws.append(gather(a, i + n_hist, H, n_hist)); lab += [run] * len(i)
                z += [s0_fixed if var == "fixed" else s0_ins[run]] * len(i)
            E, _ = replay(params, cond, 0.01, cat(ws), np.array(z), n_hist)
            lab = np.array(lab)
            for T_ in (0.5, 1.0, 2.0):
                k = int(round(T_ / 0.01)); m = window_metrics(E, k)
                for run in rr:
                    s = lab == run
                    per_run.setdefault(run, {}).update({f"rmse_vxm@{T_}": float(np.sqrt(np.mean(m["vx"][s] ** 2))), f"rmse_vym@{T_}": float(np.sqrt(np.mean(m["vy"][s] ** 2))),
                                                        f"rmse_r@{T_}": float(np.sqrt(np.mean(m["r"][s] ** 2))), f"pos@{T_}": float(m["pos"][s].mean()),
                                                        f"yaw@{T_}": float(m["head"][s].mean()), "n": int(s.sum())})
        cmp = {}
        for g in GROUPS:
            rr = [r for r in test_runs if C.kind_of(r) == g]; s_ref = ref[ref_key]["pac_cmd"]["summary"][f"{g}/all"]
            for key in [f"{q}@{T_}" for T_ in (0.5, 1.0, 2.0) for q in ("rmse_vxm", "rmse_vym", "rmse_r", "pos", "yaw")]:
                mine = float(np.mean([per_run[r][key] for r in rr]))
                cmp[f"{g}/{key}"] = dict(here=mine, metrics_json=s_ref[key][0], diff=mine - s_ref[key][0])
            cmp[f"{g}/n_windows"] = dict(here=int(sum(per_run[r]["n"] for r in rr)), metrics_json=s_ref["n_windows"])
        res[var] = cmp
    return res


def run_resets(params, test_runs, D, zeros_by_variant, fig_runs, group_sets):
    """All reset replays: for each step and window length, the full-run grid (from t = 1 s, fixed zero) and the 80 % grid
    (from 20 % of the run, every zero variant). Stats per group of runs (group_sets: name -> runs). Returns the stats and
    the paths of the figure runs (T = 5 s, full grid, fixed zero)."""
    out = {}; paths = {}; nwin = {}
    for h in STEPS:
        per10 = int(round(0.01 / h)); n_hist = int(round(HIST_S / h))      # model-grid samples per 10 ms sample
        for T in T_LIST:
            H100 = int(round(T / 0.01)); H = H100 * per10
            rows = {}                                     # (grid, variant) -> list of (run, metrics)
            for cond in C.CONDS:
                rr = [r for r in test_runs if C.cond_of(r) == cond]
                ws, lab, z, key = [], [], [], []
                for run in rr:
                    a100 = D[0.01][run]; a = D[h][run]
                    k_full, n_full = reset_starts(a100, int(round(HIST_S / 0.01)), H100)
                    k20 = max(int(round(HIST_S / 0.01)), int(np.searchsorted(a100["t"], FRAC * D[0.005][run]["t"][-1])))
                    k_80, n_80 = reset_starts(a100, k20, H100)
                    nwin[(h, T, run)] = dict(full=[int(len(k_full)), n_full], last80=[int(len(k_80)), n_80])
                    for grid, ks, variants in (("full", k_full, ("fixed",)), ("last80", k_80, VARIANTS)):
                        if len(ks) == 0:
                            continue
                        for v in variants:
                            ws.append(gather(a, ks * per10, H, n_hist)); lab += [run] * len(ks); z += [zeros_by_variant[v][run]] * len(ks)
                            key += [(grid, v)] * len(ks)
                if not ws:
                    continue
                keep = (T == 5.0) and any(r in fig_runs for r in rr)
                E, P = replay(params, cond, h, cat(ws), np.array(z), n_hist, keep_path=keep)
                m = window_metrics(E, H); lab = np.array(lab); key_arr = np.array([f"{g}|{v}" for g, v in key])
                for gk in sorted(set(key_arr.tolist())):
                    s = key_arr == gk
                    rows.setdefault(gk, []).append((lab[s], {q: m[q][s] for q in m}))
                if keep:
                    for run in fig_runs:
                        s = (lab == run) & (key_arr == "full|fixed")
                        if s.any():
                            paths[(h, run)] = P[s]
            for gk, parts in rows.items():
                lab = np.concatenate([p[0] for p in parts]); m = {q: np.concatenate([p[1][q] for p in parts]) for q in parts[0][1]}
                for g, members in group_sets.items():
                    s = np.isin(lab, list(members))
                    st, per = stats({q: m[q][s] for q in m}, lab[s])
                    out[f"h={h}|T={T}|{gk}|{g}"] = dict(stats=st, per_run=per if T in T_TABLE else None)
            print(f"  step {h * 1e3:.0f} ms, T = {T:.1f} s done", flush=True)
    return out, paths, nwin


def run_open_loop(params, D, run, s0):
    """One simulation over the whole run from the measured state at t = 1 s (no reset)."""
    res = {}
    for h in STEPS:
        per10 = int(round(0.01 / h)); n_hist = int(round(HIST_S / h)); a = D[h][run]
        k0 = int(round(HIST_S / 0.01)); n100 = len(D[0.01][run]["t"]); H = (n100 - 1 - k0) * per10; j0 = k0 * per10
        E, P = replay(params, C.cond_of(run), h, gather(a, [j0], H, n_hist), np.array([s0]), n_hist, keep_path=True)
        t = a["t"][j0:j0 + H + 1] - a["t"][j0]
        res[h] = dict(t=t, pos=E["pos"][0], head=E["head"][0], path=P[0], gt=np.c_[a["px"][j0:j0 + H + 1], a["py"][j0:j0 + H + 1]])
    return res


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        # as fig_mass_from_current.py: NanumGothic, DejaVu Sans for the glyphs NanumGothic lacks (minus sign etc.)
        "font.family": ["NanumGothic", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "font.size": 13, "text.color": INK, "axes.unicode_minus": True,
        "axes.titlesize": 14.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 10,
        "axes.labelsize": 13, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.frameon": False, "legend.fontsize": 12, "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def fig_paths(path_png, D, paths, res, runs):
    """(a) measured path vs replay with resets every 5 s (5 ms and 10 ms step), one grip lap, one launch, one spin."""
    plt = style()
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.6), dpi=200, layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.95]))
    kind_ko = {"fast_normal_2": "그립 주행", "launch_2": "출발 가속", "spin_2": "스핀"}
    for ax, run in zip(axs, runs):
        a = D[0.005][run]
        k0 = int(round(HIST_S / 0.005))
        ax.plot(a["px"][k0:], a["py"][k0:], color=INK2, lw=2.0, solid_capstyle="round", zorder=2)
        # 5 ms (the simulator) as the wide line, 10 ms as a thin line on top: where they agree the orange runs inside the blue
        for h, col, lw, z in ((0.005, BLUE, 2.6, 3), (0.01, ORANGE, 1.0, 4)):
            for p in paths.get((h, run), []):
                ax.plot(p[:, 0], p[:, 1], color=col, lw=lw, solid_capstyle="round", zorder=z)
        P = paths[(0.005, run)]
        ax.plot(P[:, 0, 0], P[:, 0, 1], ls="", marker="o", ms=8, color=INK2, mec="white", mew=2.0, zorder=6)
        ax.plot(P[:, -1, 0], P[:, -1, 1], ls="", marker="o", ms=8, color=BLUE, mec="white", mew=2.0, zorder=6)
        st = res[f"h=0.005|T=5.0|full|fixed|{C.kind_of(run)}"]["per_run"][run]
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title(f"{kind_ko[run]}: {run} ({TIRE_KO[C.cond_of(run)]} 타이어)", pad=26)
        ax.text(0, 1.012, f"5 s 뒤 오차 평균: 위치 {st['pos']:.2f} m, 방향 {st['head']:.0f}° (구간 {st['n']}개)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=12, color=INK2)
    hd = [Line2D([], [], color=INK2, lw=2.0, label="실측 경로 (GLIM)"),
          Line2D([], [], color=BLUE, lw=2.6, label="모델, 5 ms 스텝 (시뮬레이터)"),
          Line2D([], [], color=ORANGE, lw=1.0, label="모델, 10 ms 스텝 (피팅): 파란 선 위의 가는 선"),
          Line2D([], [], ls="", marker="o", ms=8, color=INK2, mec="white", mew=2.0, label="리셋: 5 s마다 실측 상태로"),
          Line2D([], [], ls="", marker="o", ms=8, color=BLUE, mec="white", mew=2.0, label="5 s 뒤 모델 위치")]
    fig.legend(handles=hd, loc="outside lower center", ncol=5, handletextpad=0.5, columnspacing=1.4, labelcolor=INK2)
    fig.suptitle("실차 명령(cmd_erpm, servo)으로 돌린 시뮬레이터 차량 모델, 5초마다 실측 상태로 리셋 (고정 조향 영점)", x=0.01, ha="left",
                 fontsize=15.5, fontweight="semibold", color=INK)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def fig_error_vs_T(path_png, res, zeros_info):
    """(b) position error at the end of the window vs window length, fixed vs per-run zero (5 ms step, last 80 % of each run).
    Panels: all grip laps, the grip laps that got a per-run zero (n >= 300), slip runs (none got one: per-run = fixed)."""
    plt = style()
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.0), dpi=200, layout="constrained")
    series = (("fixed", BLUE, "고정 영점 (servo 0.4394)"), ("static", ORANGE, "주행별 영점 (처음 20 %에서 추정)"),
              ("insample", AQUA, "참고: 피팅이 주행 전체(평가 구간 포함)로 맞춘 영점"))
    Ts = np.array(T_LIST)
    used = [r for r, z in zeros_info.items() if z["used_static"]]
    panels = (("grip", "그립 주행 전체", f"7개 주행, 그중 {len(used)}개만 영점 추정 가능 (n ≥ {N_MIN})"),
              ("zero_used", "그중 영점을 추정한 느린 주행", ", ".join(used)),
              ("slip", "슬립 주행", "12개 주행, 처음 20 %에서 영점 추정 가능한 주행 없음: 주행별 = 고정"))
    for ax, (g, title, sub) in zip(axs, panels):
        get = lambda v, q: np.array([res[f"h=0.005|T={T}|last80|{v}|{g}"]["stats"][q] for T in T_LIST])
        draw = [s for s in series if not (g == "slip" and s[0] == "static")]
        for v, col, _ in draw:
            if v != "insample":
                ax.plot(Ts, get(v, "pos_p90"), color=col, lw=1.2, zorder=3)
            ax.plot(Ts, get(v, "pos_mean"), color=col, lw=2.0, marker="o", ms=8, mec="white", mew=2.0, zorder=5 if v == "static" else 4)
        mf, pf = get("fixed", "pos_mean")[-1], get("fixed", "pos_p90")[-1]
        ax.annotate("평균", (5.0, mf), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=12, color=INK2)
        ax.annotate("90 백분위", (5.0, pf), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=12, color=INK2)
        st = res[f"h=0.005|T=5.0|last80|fixed|{g}"]["stats"]
        ax.set_title(title, pad=26)
        ax.text(0, 1.012, f"{sub}; 5 s 구간 {st['n_windows']}개", transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, color=INK2)
        ax.set_xlabel("리셋 간격 = 구간 길이 T [s]"); ax.set_ylabel("구간 끝 위치 오차 [m]")
        ax.set_xlim(0, 6.2); ax.set_ylim(bottom=0)
        ax.set_xticks([0.5, 1, 1.5, 2, 3, 4, 5], ["0.5", "1", "1.5", "2", "3", "4", "5"])
    hd = [Line2D([], [], color=c, lw=2.0, marker="o", ms=8, mec="white", mew=2.0, label=l) for _, c, l in series]
    hd.append(Line2D([], [], color=INK2, lw=1.2, label="가는 선: 90 백분위 (고정, 주행별)"))
    fig.legend(handles=hd, loc="outside lower center", ncol=4, handletextpad=0.5, columnspacing=1.4, labelcolor=INK2)
    fig.suptitle("주행마다 다른 조향 영점의 영향: 5 ms 스텝, 각 주행의 뒤 80 %에서 평가", x=0.01, ha="left", fontsize=15.5, fontweight="semibold", color=INK)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def fig_open_loop(path_png, ol, run):
    """(c) one open-loop replay of a whole grip lap: path and position error over time."""
    plt = style()
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.4), dpi=200, layout="constrained", gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    ax = axs[0]
    a = ol[0.005]
    ax.plot(a["gt"][:, 0], a["gt"][:, 1], color=INK2, lw=2.0, zorder=2)
    ax.plot(a["path"][:, 0], a["path"][:, 1], color=BLUE, lw=2.4, zorder=3)
    ax.plot(ol[0.01]["path"][:, 0], ol[0.01]["path"][:, 1], color=ORANGE, lw=1.0, zorder=4)
    ax.plot(*a["gt"][0], ls="", marker="o", ms=9, color=INK2, mec="white", mew=2.0, zorder=6)
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title(f"경로: {run}, 리셋 없이 {a['t'][-1]:.0f} s", pad=26)
    ax.text(0, 1.012, "실측 경로는 같은 바퀴를 여러 번 돈다", transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color=INK2)
    ax = axs[1]
    for h, col, lw in ((0.005, BLUE, 2.4), (0.01, ORANGE, 1.0)):
        b = ol[h]
        ax.plot(b["t"], b["pos"], color=col, lw=lw, zorder=3 if h == 0.005 else 4)
    b = ol[0.005]
    for tq, lab in ((5.0, "5 s"), (10.0, "10 s"), (b["t"][-1], "끝")):
        i = min(int(np.searchsorted(b["t"], tq)), len(b["t"]) - 1)
        ax.plot(b["t"][i], b["pos"][i], ls="", marker="o", ms=8, color=BLUE, mec="white", mew=2.0, zorder=6)
        off, ha, va = {"5 s": ((10, -6), "left", "top"), "10 s": ((0, 12), "center", "bottom")}.get(lab, ((-10, 8), "right", "bottom"))
        ax.annotate(f"{lab}: {b['pos'][i]:.1f} m", (b["t"][i], b["pos"][i]), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=12, color=INK)
    ax.set_xlabel("시작부터의 시간 [s]"); ax.set_ylabel("위치 오차 [m]"); ax.set_ylim(0, 1.12 * max(ol[h]["pos"].max() for h in ol)); ax.set_xlim(0, b["t"][-1] + 0.5)
    ax.set_title("위치 오차 (IMU 위치, 실측 대비)", pad=26)
    ax.text(0, 1.012, "실측 상태(t = 1 s)에서 시작해 실차 명령만으로 끝까지", transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color=INK2)
    hd = [Line2D([], [], color=INK2, lw=2.0, label="실측 경로 (GLIM)"), Line2D([], [], color=BLUE, lw=2.4, label="모델, 5 ms 스텝 (시뮬레이터)"),
          Line2D([], [], color=ORANGE, lw=1.0, label="모델, 10 ms 스텝 (피팅): 파란 선 위의 가는 선"),
          Line2D([], [], ls="", marker="o", ms=9, color=INK2, mec="white", mew=2.0, label="시작점")]
    fig.legend(handles=hd, loc="outside lower center", ncol=4, handletextpad=0.5, columnspacing=1.4, labelcolor=INK2)
    fig.suptitle("한 바퀴 주행 전체를 개루프로 재생 (그립 주행, 고정 조향 영점)", x=0.01, ha="left", fontsize=15.5, fontweight="semibold", color=INK)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def check_figure(fn, *args):
    """Draw and report missing glyphs / font fallbacks (as fig_mass_from_current.py)."""
    import logging
    import warnings

    class Grab(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO); self.msgs = []

        def emit(self, rec):
            self.msgs.append(rec.getMessage())
    grab = Grab(); logging.getLogger("matplotlib").addHandler(grab)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn(*args)
    logging.getLogger("matplotlib").removeHandler(grab)
    msgs = [str(w.message) for w in caught] + grab.msgs
    return [m for m in msgs if any(s in m.lower() for s in ("glyph", "dummy", "not found"))]


# ----------------------------------------------------------------------------------------------------------------------
# run.md
# ----------------------------------------------------------------------------------------------------------------------
def write_run_md(path, N, args):
    R = N["results"]; Z = N["zeros"]; meta = N["meta"]; ck = N["checks"]
    g_ko = dict(grip="grip laps", slip="slip runs", zero_used="runs with a per-run zero (n >= 300)", zero_lo_used="runs with a per-run zero (n >= 30)")
    f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
    L = []
    w = L.append
    w("# 2026-11-14: the simulator's car model driven by the real car's recorded commands\n")
    w("Held-out runs of `Learning_based_io` (run index >= 2, `common.split_runs`, no `damaged_*`): the recorded `cmd_erpm` and `servo` go into "
      "`SingleTrackModel` (`sysid/out/vehicle_params.yaml`) with the run's tire set; the model is reset to the measured state every T seconds and "
      "compared with the ground truth at the end of each window (IMU point, IMU axes: `imu_pose`, `imu_velocity`). "
      "Then the same with a per-run steering zero estimated on the first 20 % of each run. Generated by the script; a notes section may follow at the end.\n")
    w("## Command\n")
    w("```\ncd sim2real/sysid\n" + f"{meta['python']} replay_real_commands.py --out {args.out}" + "\n```\n")
    w(f"- Python: `{meta['python']}` (numpy {meta['numpy']}; torch only to read `pac_cmd.pt` and for the `data.RunSet` check). Nothing installed.")
    w(f"- Code: repo `sim2real`, branch `{meta['git_branch']}`, `git rev-parse --short HEAD` = `{meta['git_head']}`.")
    st = meta["script_git_status"]
    w(f"  - `sysid/replay_real_commands.py` is **not committed** (`git status --porcelain`: `{st}`): a new, untracked file. No existing file was changed; no `__pycache__` written."
      if st.startswith("??") else f"  - `git status --porcelain sysid/replay_real_commands.py`: `{st}`.")
    w(f"- Started {meta['started']}, ended {meta['ended']} ({meta['runtime_s']:.0f} s).")
    w("- Inputs (read only): " + ", ".join(f"`{x}`" for x in meta["inputs"]) + ".")
    w(f"- Held-out runs ({len(N['setup']['test_runs'])}): " + ", ".join(N["setup"]["test_runs"]) + ".\n")
    w("## Set-up\n")
    w("- Step 5 ms = the simulator (`SingleTrackDriver` builds the model with `internal_dt = dt = 5 ms`; 200 Hz data). Step 10 ms = the fit (100 Hz, as `data.RunSet`).")
    w("- Reset every T: windows back to back, from t = 1 s (\"whole run\") or from 20 % of the run duration (\"last 80 %\"); full windows only; windows where "
      "max(|v|, wheel speed) <= 0.3 m/s are dropped (`RunSet.windows`). Same windows for 5 and 10 ms.")
    w("- State at a reset (as `evaluate.py` / `export.check_numpy`): steering filter, delay buffers, ramp and integrator replayed over the previous 1 s "
      "with the recorded commands and measured ERPM; vx, vy, r, a_x, a_y, wheel speed (ERPM), integrator (motor current) and pose from the measurement.")
    w("- Metrics at the end of a window: position error of the IMU point, |heading error| (unwrapped), and the rms of the yaw-rate error over the window. "
      "Mean / p90 over all windows of a group (yaw-rate rms pooled).")
    w(f"- Zero variants: fixed = `servo_zero` {N['setup']['servo_zero_model']:.6f}; per-run = least squares `y = g (servo - s0)` (g, s0 free) on the quasi-kinematic "
      f"samples of `actuators.steering_static` in the first 20 % of the run, used when n >= {N['setup']['n_min']} (else fixed); sensitivity: n >= {N['setup']['n_min_lo']}; "
      "reference (not out of sample): `servo_zero` + the trim `exp.py` calibrated on the whole held-out run (`out/final/pac_cmd.pt`).\n")

    w("## Checks\n")
    rc = ck["readme_windows"]
    worst = lambda v, yaw: max(abs(x["diff"]) for k, x in rc[v].items() if "diff" in x and (k.split("/")[1].startswith("yaw") == yaw))
    w(f"- The 100 Hz arrays equal those of `data.RunSet` (max |diff| {ck['loader_vs_data_RunSet_max_abs_diff']:.1e}).")
    w(f"- The sample mask reproduces `steering_static`'s per-run values in `actuators.json` ({ck['steering_static_per_run_reproduced']['runs_compared']} runs, "
      f"max |diff| {ck['steering_static_per_run_reproduced']['max_abs_diff_s0']:.1e}, same n).")
    w(f"- This replay code on the README's held-out windows (2 s, every 0.25 s, 10 ms, {rc['fixed']['grip/n_windows']['here']} + {rc['fixed']['slip/n_windows']['here']} windows) "
      f"reproduces `out/metrics.json` `pac_cmd`: max |diff| {worst('fixed', False):.4f} (m/s, rad/s, m) and {worst('fixed', True):.3f} deg; "
      f"with the calibrated trims (`models_trim_calibrated`) {worst('insample', False):.4f} and {worst('insample', True):.3f} deg.\n")

    def row(key):
        return R.get(key, {}).get("stats", {})
    w("## 1. Replay with resets, fixed zero, whole runs\n")
    w("| T | runs | step | runs / windows | position mean [m] | position p90 [m] | heading mean [deg] | heading p90 [deg] | yaw-rate rms [rad/s] | vx rms [m/s] | vy rms [m/s] |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for T in T_TABLE:
        for g in GROUPS:
            for h in STEPS:
                s = row(f"h={h}|T={T}|full|fixed|{g}")
                w(f"| {T:.0f} s | {g} | {h * 1e3:.0f} ms | {s['n_runs']} / {s['n_windows']} | {f3(s['pos_mean'])} | {f3(s['pos_p90'])} | {s['head_mean']:.1f} | {s['head_p90']:.1f} | {f3(s['r_rms'])} | {f3(s['vx_rms'])} | {f3(s['vy_rms'])} |")
    w("")
    w("Same, README style (per run: mean / rms over its windows; then mean ± std across runs), T = 2 s, against the README's held-out 2 s numbers "
      "(windows every 0.25 s instead of back to back):\n")
    w("| runs | step | position [m] | heading [deg] | yaw rate [rad/s] | vx [m/s] | vy [m/s] |")
    w("|---|---|---|---|---|---|---|")
    for g in GROUPS:
        for h in STEPS:
            a = row(f"h={h}|T=2.0|full|fixed|{g}")["across_runs"]
            w(f"| {g} | {h * 1e3:.0f} ms, back-to-back windows | {f3(a['pos'][0])} ± {f3(a['pos'][1])} | {a['head'][0]:.1f} ± {a['head'][1]:.1f} | {f3(a['r'][0])} ± {f3(a['r'][1])} | {f3(a['vx'][0])} ± {f3(a['vx'][1])} | {f3(a['vy'][0])} ± {f3(a['vy'][1])} |")
        rr = rc["fixed"]
        w(f"| {g} | README (`metrics.json`, 10 ms) | {f3(rr[g + '/pos@2.0']['metrics_json'])} | {rr[g + '/yaw@2.0']['metrics_json']:.1f} | {f3(rr[g + '/rmse_r@2.0']['metrics_json'])} | {f3(rr[g + '/rmse_vxm@2.0']['metrics_json'])} | {f3(rr[g + '/rmse_vym@2.0']['metrics_json'])} |")
    w("")
    w("Position error mean [m] for all window lengths (whole runs, fixed zero):\n")
    w("| runs | step | " + " | ".join(f"T = {T:g} s" for T in T_LIST) + " |")
    w("|---|---|" + "---|" * len(T_LIST))
    for g in GROUPS:
        for h in STEPS:
            w(f"| {g} | {h * 1e3:.0f} ms | " + " | ".join(f3(row(f"h={h}|T={T}|full|fixed|{g}")["pos_mean"]) for T in T_LIST) + " |")
    w("")

    w("## 2. Per-run steering zero (estimated on the first 20 %, evaluated on the last 80 %)\n")
    w("Per-run zeros, as the wheel angle at servo 0.41 with the model's gain 1.4622 rad per unit (right negative; the fixed zero gives "
      f"{Z[N['setup']['test_runs'][0]]['angle_at_041_deg']['fixed']:+.2f} deg). n = quasi-kinematic samples in the first 20 %.\n")
    w("| run | runs | tire | n (first 20 %) | per-run zero, first 20 % [deg] | used | fitted gain [rad/unit] | whole run, same LS [deg] | rollout trim, whole run (reference) [deg] |")
    w("|---|---|---|---|---|---|---|---|---|")
    for run in N["setup"]["test_runs"]:
        z = Z[run]; a = z["angle_at_041_deg"]
        fmt = lambda x: "–" if x is None else f"{x:+.2f}"
        used = "yes" if z["used_static"] else ("n >= 30 only" if z["used_static_lo"] else "no (fixed)")
        gain = "–" if z["gain_first20_ls"] is None else f"{z['gain_first20_ls']:.2f}"
        tire = "taped" if z["tire"] == "unsuffixed" else z["tire"]
        w(f"| {run} | {z['kind']} | {tire} | {z['n_first20']} | {fmt(a['first20_ls'])} | {used} | {gain} | {fmt(a['whole_run_ls'])} | {fmt(a['insample_rollout'])} |")
    sv = N["static_vs_rollout_zero_fit_runs"]
    w("")
    w(f"Static least squares vs the rollout zero on the fit runs with >= 300 samples (whole runs): " +
      ", ".join(f"{r} {d:+.2f}" for r, d in zip(sv["fit_runs"], sv["diff_angle_at_041_deg"])) + f" deg (mean {sv['mean_diff_angle_at_041_deg']:+.2f} deg).\n")
    sp = N["trim_spread"]; tv = N["trim_vs_turning"]
    w(f"Spread of the whole-run trims (README convention, + = zero to a larger servo value): final model `pac_cmd.pt` std {sp['pac_cmd']['std_deg']:.2f} deg, "
      f"range {sp['pac_cmd']['min_deg']:+.2f} ({sp['pac_cmd']['min_run']}) to {sp['pac_cmd']['max_deg']:+.2f} deg ({sp['pac_cmd']['max_run']}), {sp['pac_cmd']['n']} runs; "
      f"`out/exp/c2_do.json` (the numbers in README section 4) std {sp['c2_do']['std_deg']:.2f} deg, range {sp['c2_do']['min_deg']:+.2f} to {sp['c2_do']['max_deg']:+.2f} deg.\n")
    don = {r: v for r, v in tv["runs"].items() if r.startswith("donut")}
    w(f"Trim vs turning direction (left/right play would make them follow each other): correlation of the wheel-angle change with the run's mean yaw rate "
      f"{tv['corr_all']:+.2f} (38 runs; grip {tv['corr_grip']:+.2f}, slip {tv['corr_slip']:+.2f}). Donuts: " +
      ", ".join(f"{r} {v['angle_change_deg']:+.2f} deg at mean yaw rate {v['mean_r']:+.2f} rad/s" for r, v in sorted(don.items())) + ".\n")
    w("Signed mean yaw-rate error (model - measured) on the runs with a per-run zero, T = 2 s, 5 ms, last 80 % (positive = the model turns too far left):\n")
    w("| run | mean yaw rate of the run [rad/s] | fixed | per-run | reference trim |")
    w("|---|---|---|---|---|")
    for run in N["setup"]["groups"]["zero_used"]:
        b = [R[f"h=0.005|T=2.0|last80|{x}|grip"]["per_run"][run]["r_bias"] for x in ("fixed", "static", "insample")]
        w(f"| {run} | {tv['runs'][run]['mean_r']:+.3f} | {b[0]:+.3f} | {b[1]:+.3f} | {b[2]:+.3f} |")
    w("")
    w("Errors on the last 80 % (same windows for every zero). Δ = per-run minus fixed, relative.\n")
    w("| T | runs | step | runs / windows | position mean [m] fixed → per-run (Δ) | position p90 [m] fixed → per-run | heading mean [deg] fixed → per-run | yaw-rate rms [rad/s] fixed → per-run |")
    w("|---|---|---|---|---|---|---|---|")
    pct = lambda a, b: f"{100 * (b - a) / a:+.1f} %" if a else "–"
    for T in T_TABLE:
        for g in ("grip", "slip", "zero_used"):
            for h in STEPS:
                a = row(f"h={h}|T={T}|last80|fixed|{g}"); b = row(f"h={h}|T={T}|last80|static|{g}")
                if not a.get("n_windows"):
                    continue
                w(f"| {T:.0f} s | {g_ko[g]} | {h * 1e3:.0f} ms | {a['n_runs']} / {a['n_windows']} | {f3(a['pos_mean'])} → {f3(b['pos_mean'])} ({pct(a['pos_mean'], b['pos_mean'])}) | "
                  f"{f3(a['pos_p90'])} → {f3(b['pos_p90'])} | {a['head_mean']:.1f} → {b['head_mean']:.1f} | {f3(a['r_rms'])} → {f3(b['r_rms'])} |")
    w("")
    w("All zero variants, position error mean [m] on the last 80 % (5 ms step):\n")
    w("| T | runs | fixed | per-run, n >= 300 | per-run, n >= 30 | reference: whole-run rollout trim |")
    w("|---|---|---|---|---|---|")
    for T in T_LIST:
        for g in ("grip", "slip"):
            v = [row(f"h=0.005|T={T}|last80|{x}|{g}").get("pos_mean") for x in VARIANTS]
            w(f"| {T:g} s | {g} | " + " | ".join(f3(x) for x in v) + " |")
    w("")
    w("Per run, T = 5 s, 5 ms, last 80 %: position error mean [m], fixed → per-run (n >= 300) / per-run (n >= 30) / reference trim:\n")
    w("| run | windows | fixed | per-run, n >= 300 | per-run, n >= 30 | reference trim |")
    w("|---|---|---|---|---|---|")
    for run in N["setup"]["test_runs"]:
        g = C.kind_of(run)
        vals = [(R.get(f"h=0.005|T=5.0|last80|{x}|{g}", {}).get("per_run") or {}).get(run) for x in VARIANTS]
        if vals[0] is None:
            continue
        w(f"| {run} | {vals[0]['n']} | " + " | ".join(f3(x["pos"]) for x in vals) + " |")
    w("")

    w("## 3. Open-loop replay of one whole grip lap\n")
    ol = N["open_loop"]
    w(f"`{ol['run']}`, from the measured state at t = 1 s, no reset, fixed zero. Position error [m] / heading error [deg] after:\n")
    keys = list(ol["steps"]["0.005"]["at"].keys())
    w("| step | " + " | ".join(k.replace("s", " s") if k != "end" else f"end ({ol['steps']['0.005']['at']['end']['t']:.0f} s)" for k in keys) + " |")
    w("|---|" + "---|" * len(keys))
    for h in ("0.005", "0.01"):
        at = ol["steps"][h]["at"]
        w(f"| {float(h) * 1e3:.0f} ms | " + " | ".join(f"{at[k]['pos']:.2f} / {at[k]['head']:.0f}" for k in keys) + " |")
    w("")
    w("## Outputs\n")
    w("- `a_paths_reset5s.png`: measured path vs replay with resets every 5 s (5 ms and 10 ms), `fast_normal_2`, `launch_2`, `spin_2`.")
    w("- `b_pos_error_vs_window.png`: position error (mean, p90) at the end of the window vs window length, fixed vs per-run zero (and the reference trim), "
      "5 ms, last 80 %; panels: all grip laps, the slow laps that got a per-run zero, slip runs (none got one, so per-run = fixed there).")
    w("- `c_open_loop_lap.png`: the open-loop lap.")
    w("- `numbers.json`: every number above, per-run values for T = 2 and 5 s, window counts, the checks.")
    if N["figure_problems"]:
        w("- Figure warnings: " + "; ".join(N["figure_problems"]))
    w("")
    open(path, "w").write("\n".join(L) + "\n")

# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = datetime.datetime.now().astimezone(); t0 = time.time()
    params = yaml.safe_load(open(PARAMS_FILE)); pm = params["model"]
    s0_fixed, sg = float(pm["steering"]["servo_zero"]), float(pm["steering"]["gain"])
    kerpm = {c: float(pm["erpm_per_mps"][c]) for c in C.CONDS}
    act = json.load(open(ACT_FILE)); kc = {c: act["erpm_per_mps"][c]["median"] for c in C.CONDS}
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    fit_runs, test_runs = C.split_runs(runs)
    print(f"held-out runs ({len(test_runs)}):", test_runs, flush=True)
    D = {h: {run: load_run(run, int(round(h / C.DT)), kerpm) for run in test_runs} for h in STEPS}   # 200 Hz / 100 Hz
    loader_diff = check_loader(test_runs, kerpm)
    print(f"100 Hz arrays vs data.RunSet: max |diff| {loader_diff:.2e}", flush=True)

    # ---- per-run steering zero
    Z, zcheck = estimate_zeros(test_runs, fit_runs, kc, sg, act)
    ins = insample_zeros(s0_fixed)
    spread = trim_spread(ins, s0_fixed, sg); turning = trim_vs_turning(ins, s0_fixed, sg)
    ang = lambda s0: float(np.degrees(sg * (0.41 - s0)))           # wheel angle at servo 0.41 with the model's gain
    zeros_info = {}
    zeros = {v: {} for v in VARIANTS}
    for run in test_runs:
        f = Z[run]["first20"]
        has_ls = "s0_ls" in f
        used = has_ls and f["n"] >= N_MIN; used_lo = has_ls and f["n"] >= N_MIN_LO
        zeros["fixed"][run] = s0_fixed
        zeros["static"][run] = f["s0_ls"] if used else s0_fixed
        zeros["static_lo"][run] = f["s0_ls"] if used_lo else s0_fixed
        zeros["insample"][run] = ins[run]
        zeros_info[run] = dict(kind=C.kind_of(run), tire=C.cond_of(run), t_end_s=Z[run]["t_end"], t20_s=Z[run]["t20"], n_first20=f["n"],
                               used_static=bool(used), used_static_lo=bool(used_lo),
                               s0_first20_ls=f.get("s0_ls"), gain_first20_ls=f.get("gain_ls"), s0_first20_fixed_gain=f.get("s0_fixed_gain"),
                               s0_whole_run_ls=Z[run]["whole"].get("s0_ls"), n_whole_run=Z[run]["whole"]["n"], s0_insample_rollout=ins[run],
                               angle_at_041_deg=dict(fixed=ang(s0_fixed), first20_ls=ang(f["s0_ls"]) if has_ls else None,
                                                     first20_fixed_gain=ang(f["s0_fixed_gain"]) if "s0_fixed_gain" in f else None,
                                                     whole_run_ls=ang(Z[run]["whole"]["s0_ls"]) if "s0_ls" in Z[run]["whole"] else None,
                                                     insample_rollout=ang(ins[run])))
        print(f"  {run:20s} n(first 20 %) {f['n']:5d}  zero LS {f.get('s0_ls', float('nan')):.4f} ({ang(f['s0_ls']) if has_ls else float('nan'):+.2f} deg at 0.41)"
              f"  in-sample rollout {ins[run]:.4f} ({ang(ins[run]):+.2f} deg)  {'USED' if used else ('lo' if used_lo else '-')}", flush=True)
    # static vs rollout zero on the fit runs with enough samples (whole runs; tells whether the static estimate is offset)
    off = [(Z[r]["whole"]["s0_ls"] - ins[r]) for r in fit_runs if Z[r]["whole"]["n"] >= N_MIN and "s0_ls" in Z[r]["whole"]]
    off_runs = [r for r in fit_runs if Z[r]["whole"]["n"] >= N_MIN and "s0_ls" in Z[r]["whole"]]
    static_vs_rollout = dict(note="whole fit runs with >= 300 samples: static least-squares zero minus the zero the rollout fit gave that run "
                                  "(servo units); in degrees as the change of the wheel angle at servo 0.41 (right negative)",
                             fit_runs=off_runs, diff_servo=[float(x) for x in off], diff_angle_at_041_deg=[float(-np.degrees(sg * x)) for x in off],
                             mean_diff_angle_at_041_deg=float(-np.degrees(sg * np.mean(off))) if off else None)

    # ---- README check: the evaluation windows of evaluate.py, this replay code, 10 ms
    print("README check (2 s windows every 0.25 s, 10 ms) ...", flush=True)
    rcheck = readme_check(params, test_runs, D, s0_fixed, ins)
    for v, cmp in rcheck.items():
        worst = max((abs(x["diff"]) for k, x in cmp.items() if "diff" in x and not k.endswith(("yaw@0.5", "yaw@1.0", "yaw@2.0"))), default=0)
        worst_yaw = max((abs(x["diff"]) for k, x in cmp.items() if "diff" in x and k.endswith(("yaw@0.5", "yaw@1.0", "yaw@2.0"))), default=0)
        print(f"  {v}: max |diff| vs metrics.json (m/s, rad/s, m) {worst:.4f}, heading {worst_yaw:.3f} deg; grip pos@2 {cmp['grip/pos@2.0']['here']:.4f} vs {cmp['grip/pos@2.0']['metrics_json']:.4f},"
              f" slip pos@2 {cmp['slip/pos@2.0']['here']:.4f} vs {cmp['slip/pos@2.0']['metrics_json']:.4f}", flush=True)

    # ---- reset replays
    print("reset replays ...", flush=True)
    group_sets = dict(grip=[r for r in test_runs if C.kind_of(r) == "grip"], slip=[r for r in test_runs if C.kind_of(r) == "slip"],
                      zero_used=[r for r in test_runs if zeros_info[r]["used_static"]], zero_lo_used=[r for r in test_runs if zeros_info[r]["used_static_lo"]])
    res, paths, nwin = run_resets(params, test_runs, D, zeros, FIG_RUNS, group_sets)
    print("open-loop lap ...", flush=True)
    ol = run_open_loop(params, D, OPEN_LOOP_RUN, s0_fixed)
    ol_summary = {}
    for h, b in ol.items():
        tt = b["t"]; at = {}
        for tq in (1, 2, 5, 10, 20, 30, 40):
            if tq <= tt[-1]:
                i = int(np.searchsorted(tt, tq)); at[f"{tq}s"] = dict(pos=float(b["pos"][i]), head=float(b["head"][i]))
        at["end"] = dict(t=float(tt[-1]), pos=float(b["pos"][-1]), head=float(b["head"][-1]))
        i5 = tt <= 5.0
        ol_summary[str(h)] = dict(at=at, pos_max=float(b["pos"].max()), t_first_above_1m=float(tt[np.argmax(b["pos"] > 1.0)]) if (b["pos"] > 1.0).any() else None,
                                  pos_mean_first_5s=float(b["pos"][i5].mean()))

    # ---- figures
    print("figures ...", flush=True)
    fa, fb, fc = (os.path.join(args.out, n) for n in ("a_paths_reset5s.png", "b_pos_error_vs_window.png", "c_open_loop_lap.png"))
    problems = check_figure(fig_paths, fa, D, paths, res, FIG_RUNS)
    problems += check_figure(fig_error_vs_T, fb, res, zeros_info)
    problems += check_figure(fig_open_loop, fc, ol, OPEN_LOOP_RUN)
    for p in problems:
        print("  font:", p)

    # ---- numbers
    git = lambda *a: subprocess.run(["git", *a], cwd=C.HERE, capture_output=True, text=True).stdout.strip()
    t_end = datetime.datetime.now().astimezone()
    numbers = dict(
        meta=dict(script="sysid/replay_real_commands.py", git_head=git("rev-parse", "--short", "HEAD"), git_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                  script_git_status=git("status", "--porcelain", "--", "replay_real_commands.py") or "clean (committed)",
                  started=t_start.isoformat(timespec="seconds"), ended=t_end.isoformat(timespec="seconds"), runtime_s=round(time.time() - t0, 1),
                  python=sys.executable, numpy=np.__version__,
                  inputs=[PARAMS_FILE, ACT_FILE, METRICS_FILE, PAC_FILE, C2DO_FILE, os.path.join(C.PREP, "<run>.npz")]),
        setup=dict(test_runs=test_runs, groups=group_sets, steps_s=list(STEPS), window_lengths_s=list(T_LIST), history_s=HIST_S, min_speed=MIN_SPEED, frac_zero=FRAC,
                   n_min=N_MIN, n_min_lo=N_MIN_LO, servo_zero_model=s0_fixed, steer_gain_model=sg,
                   grids=dict(full="resets every T from t = 1 s, fixed zero", last80="resets every T from 20 % of the run duration"),
                   variants=dict(fixed="model servo_zero 0.439387", static=f"least squares of steering_static on the first 20 %, if >= {N_MIN} samples, else fixed",
                                 static_lo=f"same, if >= {N_MIN_LO} samples", insample="servo_zero + trim calibrated on the whole run by exp.py (reference, not out of sample)"),
                   metrics="end of window: position error of the IMU point [m], |heading error| [deg] (unwrapped); rms over the window of yaw rate [rad/s], vx, vy [m/s] "
                           "(IMU point, IMU axes). Pooled over windows: mean, p90; rms metrics pooled as rms. across_runs: per run mean (rms), then mean / std over runs."),
        checks=dict(loader_vs_data_RunSet_max_abs_diff=loader_diff, steering_static_per_run_reproduced=zcheck, readme_windows=rcheck,
                    numpy_step_note="the simulator builds SingleTrackModel with internal_dt = dt = 5 ms; the 10 ms run uses internal_dt = 10 ms"),
        zeros=zeros_info, static_vs_rollout_zero_fit_runs=static_vs_rollout, trim_spread=spread, trim_vs_turning=turning,
        windows=[dict(h=h, T=T, run=run, **v) for (h, T, run), v in nwin.items()],
        results={k: v for k, v in res.items()}, open_loop=dict(run=OPEN_LOOP_RUN, start="measured state at t = 1 s", steps=ol_summary),
        figure_problems=problems)
    with open(os.path.join(args.out, "numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=1, ensure_ascii=False)
    write_run_md(os.path.join(args.out, "run.md"), numbers, args)
    print(f"wrote {args.out}/numbers.json, run.md and 3 PNGs; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
