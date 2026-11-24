"""A0 latency from the 11-11 data by event alignment (plan-sim-realism 4.4-1 ii).

    ~/miniforge3/envs/imuchal/bin/python sysid/latency.py --out <results dir>

Input (read only): the converted bags ~/imu_odometry/data/real/1111/raw/<run>.npz (keys <topic>, <topic>_tb = bag
receive time, <topic>_th = header time; the drivers stamp the header on receipt, so header ~ receive time) and the
prepared runs in sysid/out/prep (vx for the event selection) + the fitted model sysid/out/final/pac_meas.pt.

What is measured (all times on the recorder's ROS clock):
  (a) cmd_erpm step (bag time of the command message, no header) -> first response of the VESC motor current and ERPM in
      `core` (header time). Hinge fits per event, plus a model-based estimate over whole runs: the open-loop VESC
      controller model of actuators.py on a 2 ms grid with the exact command times, delay scanned.
  (b) servo step (bag time) -> yaw-rate response of the MicroStrain gyro (header time). The same hinge detector is applied to the
      measured yaw rate and to the fitted model's prediction (pac_meas, measured wheel speed) with its fitted steering
      delay / lag and with zero delay, and the model's steering delay is scanned per event.
  (c) time offsets between the three IMUs (ms = MicroStrain 3DM-GX5-25 chassis IMU, lvx = Livox, vimu = VESC IMU) by least-squares alignment of the
      gyro z rate (header and bag times).
  (d) GLIM pose (gt 10 Hz, gtraw, gtimu) vs the MicroStrain gyro: the relative rotation between consecutive poses against the
      integrated gyro, shift scanned (header and bag times).
Not measurable here: the stack's scan -> command latency. The laps (slow/fast/very_fast/overshoot) were stack-driven
(mux = nav_1), but nav_1 is stamped at publish, so headers do not give it; donut/spin/launch were joystick-driven.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

RAW = os.path.expanduser("~/imu_odometry/data/real/1111/raw")


def runs_used():
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(RAW, "*.npz")) if not os.path.basename(f).startswith("damaged"))


def load_raw(run, keys):
    z = np.load(os.path.join(RAW, run + ".npz"))
    return {k: z[k] for k in keys if k in z.files}


# ----------------------------------------------------------------------------------------------- hinge fits
def hinge_fit(t, y, d_grid, power=1, trend=True):
    """y = a + b t + c * max(0, t - d)^power, least squares in (a, b, c) for every d of the grid. t relative to the event.
    Returns best d, c, the SSE curve and the SSE of the no-hinge fit."""
    sse = np.empty(len(d_grid)); cs = np.empty(len(d_grid))
    base = [np.ones_like(t)] + ([t] if trend else [])
    A0 = np.stack(base, 1)
    r0 = y - A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]
    for i, d in enumerate(d_grid):
        A = np.stack(base + [np.maximum(0.0, t - d) ** power], 1)
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = y - A @ co; sse[i] = e @ e; cs[i] = co[-1]
    j = int(np.argmin(sse))
    return float(d_grid[j]), float(cs[j]), sse, float(r0 @ r0)


def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(n=int(len(x)), median=float(q[2]), mean=float(x.mean()), p10=float(q[0]), p25=float(q[1]), p75=float(q[3]), p90=float(q[4]),
                sem_median=float(1.2533 * x.std() / np.sqrt(len(x))))


# ----------------------------------------------------------------------------------------------- (a) cmd_erpm -> core
def erpm_events(run, z):
    tc = z["cmd_erpm_tb"]; c = z["cmd_erpm"][:, 0]
    tk = z["core_th"]; tkb = z["core_tb"]; core = z["core"]
    erpm = -core[:, 0]                       # positive forward (prep.py)
    sgn = np.where(np.abs(core[:, 0]) > 100.0, np.sign(-core[:, 0]), np.where(np.abs(core[:, 1]) > 0.003, np.sign(core[:, 1]), 1.0))
    cur = core[:, 2] * sgn                   # forward-torque current
    ev = []
    dgrid = np.arange(-0.02, 0.0801, 0.0005)
    for i in range(1, len(c)):
        dc = c[i] - c[i - 1]
        if abs(dc) < 1500:
            continue
        t0 = tc[i]
        pre = (tc >= t0 - 0.12) & (tc < t0)
        if pre.sum() < 4 or np.ptp(c[pre]) > 300:
            continue
        if min(abs(c[i - 1]), abs(c[i])) < 1500 or np.sign(c[i - 1]) != np.sign(c[i]):
            continue                         # PI active before and after, no reversal
        post = (tc > t0) & (tc <= t0 + 0.06)
        if post.any() and np.max(np.abs(c[post] - c[i])) > 0.5 * abs(dc):
            continue                         # the step is held for at least 60 ms
        e_now = np.interp(t0, tk, erpm)
        if abs(e_now - c[i - 1]) > 1000:
            continue                         # VESC settled at the old setpoint
        t_end = t0 + min(0.10, 0.02 + abs(dc) / 25100.0)
        m = (tk >= t0 - 0.08) & (tk <= t_end)
        if m.sum() < 6:
            continue
        s = np.sign(dc) * np.sign(c[i])      # +1: more motoring current expected
        d_i, c_i, sse, sse0 = hinge_fit(tk[m] - t0, s * cur[m], dgrid, 1, trend=False)
        d_ib, *_ = hinge_fit(tkb[m] - t0, s * cur[m], dgrid, 1, trend=False)
        me = (tk >= t0 - 0.10) & (tk <= t0 + 0.12)
        d_e, c_e, sse_e, sse0_e = hinge_fit(tk[me] - t0, np.sign(dc) * erpm[me], dgrid, 2, trend=True)
        # two-sample onset: the core samples are phase locked ~4 ms after each command, so only the first two samples
        # after the step carry the onset. Ramp i = b * max(0, t - d) read either instantaneously at the sample time
        # or as the average over the interval since the previous sample (VESC 'average since last read').
        k1 = int(np.searchsorted(tk, t0)); kb = slice(max(0, k1 - 3), k1)
        two = {}
        if k1 + 1 < len(tk) and k1 >= 3:
            base = (s * cur[kb]).mean(); noise = (s * cur[kb]).std()
            t1, t2 = tk[k1] - t0, tk[k1 + 1] - t0; tp = tk[k1 - 1] - t0
            a1, a2 = s * cur[k1] - base, s * cur[k1 + 1] - base
            two = dict(t1=float(t1), t2=float(t2), di1=float(a1), di2=float(a2), noise=float(noise),
                       de2=float(np.sign(dc) * (erpm[k1 + 1] - erpm[k1])), de1=float(np.sign(dc) * (erpm[k1] - erpm[k1 - 1])),
                       de0=float(np.sign(dc) * (erpm[k1 - 1] - erpm[k1 - 2])))
            if a2 > 5.0:
                q = max(a1, 0.0) / a2
                dd = np.arange(-0.03, t1, 0.0001)
                inst = np.maximum(0, t1 - dd) / np.maximum(t2 - dd, 1e-9)
                two["d_inst"] = float(dd[np.argmin(np.abs(inst - q))])
                avg = lambda lo, hi: (np.maximum(0, hi - dd) ** 2 - np.maximum(0, lo - dd) ** 2) / (2 * (hi - lo))
                ra = avg(tp, t1) / np.maximum(avg(t1, t2), 1e-12)
                two["d_avg"] = float(dd[np.argmin(np.abs(ra - q))])
                two["slope_inst"] = float(a2 / max(t2 - two["d_inst"], 1e-3)); two["slope_avg"] = float(a2 / max(avg(t1, t2)[np.argmin(np.abs(ra - q))], 1e-4))
        ev.append(dict(run=run, t=float(t0), dc=float(dc), c0=float(c[i - 1]), d_cur=d_i, d_cur_bag=d_ib, slope_cur=c_i, gain_cur=float(1 - sse.min() / max(sse0, 1e-9)),
                       d_erpm=d_e, c_erpm=c_e, gain_erpm=float(1 - sse_e.min() / max(sse0_e, 1e-9)), **two))
    return ev


def current_semantics(runs, taus):
    """Which time does the reported VESC current describe? ERPM rate over each core interval [t_{k-1}, t_k] is regressed on
    the current interpolated at t_k - tau (plus a constant and the ERPM for friction), grip laps, |ERPM| > 2000.
    An average-since-last-read current gives the best fit at tau = 0, an instantaneous one at tau = half the interval."""
    X, Y, E = {tau: [] for tau in taus}, [], []
    for run in runs:
        if C.kind_of(run) != "grip":
            continue
        z = load_raw(run, ["core", "core_th"])
        tk = z["core_th"]; core = z["core"]; erpm = -core[:, 0]
        sgn = np.where(np.abs(core[:, 0]) > 100.0, np.sign(-core[:, 0]), 1.0); cur = core[:, 2] * sgn
        dt = np.diff(tk); rate = np.diff(erpm) / dt
        ok = (np.abs(erpm[1:]) > 2000) & (dt > 0.012) & (dt < 0.028)
        for tau in taus:
            X[tau].append(np.interp(tk[1:][ok] - tau, tk, cur))
        Y.append(rate[ok]); E.append(erpm[1:][ok])
    Y = np.concatenate(Y); E = np.concatenate(E); r2 = []
    for tau in taus:
        A = np.stack([np.ones_like(Y), np.concatenate(X[tau]), E], 1)
        co, *_ = np.linalg.lstsq(A, Y, rcond=None); e = Y - A @ co
        r2.append(float(1 - e.var() / Y.var()))
    j = int(np.argmax(r2))
    return dict(taus_ms=(np.asarray(taus) * 1e3).tolist(), r2=r2, best_tau_ms=float(taus[j] * 1e3), n=int(len(Y)))


def pid_grid(p, cmd, erpm, dt):
    """actuators.pid_sim on an arbitrary grid; cmd (nd, n) already delayed, erpm (n,). Returns the current (nd, n)."""
    R, _, Kp, Ki, Pd, Pb, Imax, Ireg, smin, Kp0, Pb0 = p
    nd, n = cmd.shape
    KE, RR, VN = 2.67e-4, 0.0287, 15.6
    sp = np.where(np.abs(cmd[:, 0]) < 1.0, 0.0, erpm[0]) * np.ones(nd); I = np.zeros(nd); out = np.zeros((nd, n))
    for j in range(n):
        sp = sp + np.clip(cmd[:, j] - sp, -R * dt, R * dt)
        e = sp - erpm[j]
        sg = np.sign(erpm[j] + 0.1 * sp + 1e-9)
        pd = sg * Kp * e
        sat = (pd > Pd) | (pd < -Pb)
        pd = np.clip(pd, -Pb, Pd)
        on = np.abs(sp) >= smin
        I = np.where(on, np.where(sat, I, np.clip(I + Ki * e * dt, -Imax, Imax)), 0.0)
        od = pd + sg * I
        duty = np.maximum(np.abs(KE * erpm[j] + RR * sg * od) / VN, 0.02)
        od = np.minimum(np.maximum(od, -Ireg / duty), Imax)
        od = np.where(on, od, np.clip(sg * Kp0 * e, -Pb0, Pd))
        out[:, j] = sg * od
    return out


def erpm_model_delay(runs, pid_p, delays, dt=0.002):
    """Whole-run delay of the open-loop controller model with exact command times. Two readings of the VESC current:
    instantaneous at the core header time, and averaged over the 20 ms before it (VESC 'average since last read')."""
    sse_i = np.zeros(len(delays)); sse_a = np.zeros(len(delays)); n_tot = 0
    for run in runs:
        z = load_raw(run, ["cmd_erpm", "cmd_erpm_tb", "core", "core_th"])
        tk = z["core_th"]; core = z["core"]
        erpm_k = -core[:, 0]
        sgn = np.where(np.abs(core[:, 0]) > 100.0, np.sign(-core[:, 0]), np.where(np.abs(core[:, 1]) > 0.003, np.sign(core[:, 1]), 1.0))
        cur_k = core[:, 2] * sgn
        tg = np.arange(tk[0], tk[-1], dt)
        erpm = np.interp(tg, tk, erpm_k)
        tc = z["cmd_erpm_tb"]; c = z["cmd_erpm"][:, 0]
        cmd = np.zeros((len(delays), len(tg)))
        for j, d in enumerate(delays):
            i = np.searchsorted(tc, tg - d, side="right") - 1
            cmd[j] = np.where(i >= 0, c[np.clip(i, 0, len(c) - 1)], 0.0)
        out = pid_grid(pid_p, cmd, erpm, dt)
        # score where the controller is active and the car moves
        ok = (np.abs(erpm_k) > 1500) & (tk > tg[0] + 0.5) & (tk < tg[-1] - 0.1)
        oi = np.stack([np.interp(tk[ok], tg, o) for o in out])
        cs = np.cumsum(out, 1) * dt
        oa = np.stack([(np.interp(tk[ok], tg, q) - np.interp(tk[ok] - 0.02, tg, q)) / 0.02 for q in cs])
        sse_i += ((oi - cur_k[ok]) ** 2).sum(1); sse_a += ((oa - cur_k[ok]) ** 2).sum(1); n_tot += ok.sum()
    rms_i = np.sqrt(sse_i / n_tot); rms_a = np.sqrt(sse_a / n_tot)
    return dict(delays_ms=(np.asarray(delays) * 1e3).tolist(), rms_inst=rms_i.tolist(), rms_avg20=rms_a.tolist(),
                best_inst_ms=float(delays[np.argmin(rms_i)] * 1e3), best_avg20_ms=float(delays[np.argmin(rms_a)] * 1e3), n_samples=int(n_tot))


# ----------------------------------------------------------------------------------------------- (b) servo -> yaw rate
def servo_events(run, z, prep):
    """A fast servo change (>= 0.04 servo units within 3 messages, ~40 ms) after 0.15 s of steady command, held for the
    next 0.1 s, at vx >= 1 m/s. t0 = bag time of the first message of the change."""
    ts = z["servo_tb"]; s = z["servo"][:, 0]
    t_abs = prep["t_abs"]; vx = prep["vx_i"]
    ev = []
    for i in range(1, len(s) - 3):
        if abs(s[i] - s[i - 1]) < 0.015:
            continue
        t0 = ts[i]
        pre = (ts >= t0 - 0.15) & (ts < t0)
        if pre.sum() < 5 or np.ptp(s[pre]) > 0.01:
            continue
        ds = s[i + 2] - s[i - 1]
        if abs(ds) < 0.04:
            continue
        hold = (ts > t0 + 0.045) & (ts <= t0 + 0.15)
        if hold.any() and np.max(np.abs(s[hold] - s[i + 2])) > 0.02:
            continue
        if t0 - 0.2 < t_abs[0] or t0 + 0.3 > t_abs[-1]:
            continue
        v0 = float(np.interp(t0, t_abs, vx))
        if v0 < 1.0:
            continue
        ev.append(dict(run=run, t=float(t0), ds=float(ds), ds_first=float(s[i] - s[i - 1]), s0=float(s[i - 1]), vx=v0, kind=C.kind_of(run)))
    return ev


def servo_hinge(t, y, t0, ds):
    m = (t >= t0 - 0.10) & (t <= t0 + 0.14)
    d, c, sse, sse0 = hinge_fit(t[m] - t0, np.sign(ds) * y[m], np.arange(0.0, 0.1301, 0.001), 1, trend=True)
    return d, c, float(1 - sse.min() / max(sse0, 1e-9))


def set_p(p, v):
    import torch
    x = (v - p.lo) / (p.hi - p.lo)
    with torch.no_grad():
        p.raw.copy_(torch.log(torch.tensor(x)) - torch.log1p(-torch.tensor(x)))


def servo_model(events, delays):
    """Model yaw-rate prediction around each servo event (pac_meas, measured wheel speed, run trim 0 on held-out runs).
    Returns dict: 'fit' hinge readings with the fitted delay/lag, 'zero' with delay 0 / lag 5 ms, and the per-event delay
    scan (rmse of r over [t0, t0 + 0.25 s] for each delay; lag kept at its fitted value)."""
    import torch
    import fit as F
    from data import RunSet
    torch.set_num_threads(8)
    runs = sorted(set(e["run"] for e in events))
    rs = RunSet(runs)
    m, d = F.load_model(os.path.join(C.OUT, "final", "pac_meas.pt"))
    fit_runs = d["extra"]["fit_runs"]; all_runs = d["extra"]["runs"]
    with torch.no_grad():
        for i, r in enumerate(all_runs):
            if r not in fit_runs:
                m.trim[i] = 0.0
    # model trims are indexed by the model's run list
    rid_map = {r: all_runs.index(r) for r in runs}
    t_abs0 = {r: float(C.load(r)["t_abs"][0]) for r in runs}
    n_hist, H, pre = 50, 40, 8                      # history 0.5 s, horizon 0.4 s, rollout starts 80 ms before the event
    starts, rids, conds, t0s = [], [], [], []
    for e in events:
        k = int(np.ceil((e["t"] - t_abs0[e["run"]]) / 0.01))      # first grid sample at / after the command
        st = rs.off[e["run"]] + k - pre - n_hist
        if k - pre - n_hist < 0 or k + H > rs.len[e["run"]]:
            st = -1
        starts.append(st); rids.append(rid_map[e["run"]]); conds.append(["unsuffixed", "normal", "slick"].index(C.cond_of(e["run"]))); t0s.append(e["t"])
    ok = np.array(starts) >= 0
    w = dict(start=torch.as_tensor(np.array(starts)[ok]), cond=torch.as_tensor(np.array(conds)[ok]), rid=torch.as_tensor(np.array(rids)[ok]), H=H, n_hist=n_hist)
    b = rs.batch(w)
    # rs.batch puts rs-indices in rid; the model needs its own run index for the trim
    b["rid"] = w["rid"]
    tgrid = b["t0"].numpy()[:, None] + 0.01 * np.arange(H + 1)[None]
    abs0 = np.array([t_abs0[r] for r, o in zip([e["run"] for e in events], ok) if o])
    tgrid = tgrid + abs0[:, None]
    t0v = np.array(t0s)[ok]; dsv = np.array([e["ds"] for e in events])[ok]
    td0, ts0 = float(m.tau_d()), float(m.tau_s())
    out = {}
    with torch.no_grad():
        r_fit = m.rollout(b, "meas")["r"].numpy()
        set_p(m.tau_d, 1e-4); set_p(m.tau_s, 0.0051)
        r_zero = m.rollout(b, "meas")["r"].numpy()
        set_p(m.tau_s, ts0)
        scan = []
        for dl in delays:
            set_p(m.tau_d, max(dl, 1e-4))
            scan.append(m.rollout(b, "meas")["r"].numpy())
        set_p(m.tau_d, td0)
    out["t_grid"] = tgrid; out["r_fit"] = r_fit; out["r_zero"] = r_zero; out["scan"] = np.stack(scan); out["ok"] = ok
    out["tau_d"] = td0; out["tau_s"] = ts0; out["t0"] = t0v; out["ds"] = dsv
    return out


# ----------------------------------------------------------------------------------------------- (c) IMU offsets
def align_shift(ta, ya, tb, yb, shifts):
    """Best shift s such that yb(t + s) ~ k * ya(t) (least squares in k), on ya's samples in the overlap.
    Positive s: the same motion appears LATER in b's time stamps."""
    sse = np.empty(len(shifts))
    m = (ta > tb[0] + 0.1) & (ta < tb[-1] - 0.1)
    t = ta[m]; y = ya[m]
    for i, s in enumerate(shifts):
        x = np.interp(t + s, tb, yb)
        k = (x @ y) / (y @ y); e = x - k * y; sse[i] = e @ e
    j = int(np.argmin(sse))
    if 0 < j < len(shifts) - 1:                  # parabolic refinement
        a, b_, c = sse[j - 1], sse[j], sse[j + 1]; den = a - 2 * b_ + c
        frac = 0.5 * (a - c) / den if den > 0 else 0.0
        s_best = shifts[j] + frac * (shifts[1] - shifts[0])
    else:
        s_best = shifts[j]
    x = np.interp(t + s_best, tb, yb); k = (x @ y) / (y @ y)
    return float(s_best), float(k), float(np.sqrt(sse[j] / len(t)))


def imu_offsets(run):
    z = load_raw(run, ["ms", "ms_th", "ms_tb", "lvx", "lvx_th", "lvx_tb", "vimu", "vimu_th", "vimu_tb"])
    shifts = np.arange(-0.04, 0.0401, 0.0002)
    res = {}
    # band-limit the yaw rate to the motion (zero phase, so no shift): 0.2-20 Hz
    b, a = butter(2, [0.2 / 100, 20.0 / 100], btype="band")
    ref = {}
    for k in ("ms", "lvx", "vimu"):
        for tk in ("th", "tb"):
            t = z[f"{k}_{tk}"]; keep = np.r_[True, np.diff(t) > 1e-5]
            g = z[k][keep, 5]; t = t[keep]
            tu = np.arange(t[0], t[-1], 0.005); gu = filtfilt(b, a, np.interp(tu, t, g))
            ref[(k, tk)] = (tu, gu)
    for other in ("lvx", "vimu"):
        for tk in ("th", "tb"):
            ta, ya = ref[("ms", tk)]; tb_, yb = ref[(other, tk)]
            s, kk, rms = align_shift(ta, ya, tb_, yb, shifts)
            res[f"{other}_vs_ms_{tk}"] = dict(shift_ms=s * 1e3, scale=kk, rms=rms)
    return res


# ----------------------------------------------------------------------------------------------- (d) GLIM vs gyro
def glim_offsets(run):
    z = load_raw(run, ["ms", "ms_th", "ms_tb", "gt", "gt_th", "gt_tb", "gtraw", "gtraw_th", "gtraw_tb", "gtimu", "gtimu_th", "gtimu_tb"])
    t_ms = z["ms_th"]; keep = np.r_[True, np.diff(t_ms) > 1e-5]; t_ms = t_ms[keep]; w = z["ms"][keep, 3:6]
    # integrated gyro as a rotation is overkill for 0.1 s steps: compare rotation vectors of consecutive poses (IMU frame)
    W = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t_ms)[:, None], 0)])
    shifts = np.arange(-0.06, 0.1801, 0.0005)
    res = {}
    for key in ("gt", "gtraw", "gtimu"):
        if key not in z:
            continue
        for tk in ("th", "tb"):
            t = z[f"{key}_{tk}"]; q = z[key][:, 3:7]
            keep = np.r_[True, np.diff(t) > 1e-4]; t = t[keep]; q = q[keep]
            Rq = Rotation.from_quat(q)
            # relative rotation in the body frame over every pair (k-1, k) of a 0.1 s spacing
            step = max(1, int(round(0.1 / np.median(np.diff(t)))))
            dR = (Rq[:-step].inv() * Rq[step:]).as_rotvec()
            ta, tb_ = t[:-step], t[step:]
            m = (ta > t_ms[0] + 0.3) & (tb_ < t_ms[-1] - 0.3) & (np.linalg.norm(dR, axis=1) < 1.0)
            shifts_k = np.arange(0.0, 0.2001, 0.0005) if tk == "tb" else shifts   # GLIM's bag time is ~120 ms late
            sse = []
            for s in shifts_k:
                g = np.stack([np.interp(tb_[m] - s, t_ms, W[:, i]) - np.interp(ta[m] - s, t_ms, W[:, i]) for i in range(3)], 1)
                e = dR[m] - g; sse.append(np.sum(e * e))
            sse = np.array(sse); j = int(np.argmin(sse))
            if 0 < j < len(sse) - 1:
                a, b_, c = sse[j - 1], sse[j], sse[j + 1]; den = a - 2 * b_ + c
                sb = shifts_k[j] + (0.5 * (a - c) / den if den > 0 else 0.0) * (shifts_k[1] - shifts_k[0])
            else:
                sb = shifts_k[j]
            res[f"{key}_{tk}"] = dict(shift_ms=float(sb * 1e3), rms_rad=float(np.sqrt(sse[j] / m.sum() / 3)), n=int(m.sum()),
                                      rate_hz=float(1 / np.median(np.diff(t))))
    return res


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--skip_model", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = runs_used()
    R = dict(runs=runs)
    # (a)
    evs = []
    for run in runs:
        z = load_raw(run, ["cmd_erpm", "cmd_erpm_tb", "core", "core_th", "core_tb"])
        evs += erpm_events(run, z)
    good = [e for e in evs if e["gain_cur"] > 0.5 and e["slope_cur"] > 0]
    tw = [e for e in evs if "d_inst" in e]
    R["a_erpm_two_sample"] = dict(n=len(tw), t1_ms=stats([1e3 * e["t1"] for e in tw]), t2_ms=stats([1e3 * e["t2"] for e in tw]),
                                  di1_A=stats([e["di1"] for e in tw]), di2_A=stats([e["di2"] for e in tw]), noise_A=stats([e["noise"] for e in tw]),
                                  d_inst_ms=stats([1e3 * e["d_inst"] for e in tw]), d_avg_ms=stats([1e3 * e["d_avg"] for e in tw]),
                                  slope_inst_A_per_s=stats([e["slope_inst"] for e in tw]), slope_avg_A_per_s=stats([e["slope_avg"] for e in tw]),
                                  de0=stats([e["de0"] for e in tw]), de1=stats([e["de1"] for e in tw]), de2=stats([e["de2"] for e in tw]))
    R["a_current_semantics"] = current_semantics(runs, np.arange(-0.02, 0.0301, 0.001))
    print("(a) semantics", R["a_current_semantics"]["best_tau_ms"], flush=True)
    R["a_erpm_events"] = dict(n_events=len(evs), n_good=len(good),
                              d_cur_ms=stats([1e3 * e["d_cur"] for e in good]), d_cur_bag_ms=stats([1e3 * e["d_cur_bag"] for e in good]),
                              d_erpm_ms=stats([1e3 * e["d_erpm"] for e in good if e["gain_erpm"] > 0.5 and e["c_erpm"] > 0]),
                              slope_cur_A_per_s=stats([e["slope_cur"] for e in good]),
                              up=stats([1e3 * e["d_cur"] for e in good if e["dc"] * np.sign(e["c0"]) > 0]),
                              down=stats([1e3 * e["d_cur"] for e in good if e["dc"] * np.sign(e["c0"]) < 0]))
    json.dump(evs, open(os.path.join(a.out, "latency_erpm_events.json"), "w"))
    act = json.load(open(os.path.join(C.OUT, "actuators.json")))["vesc_pid"]
    pid_p = [act[k] for k in ("ramp", "delay", "kp", "ki", "p_lim_drive", "p_lim_brake", "i_max", "i_regen", "s_min", "kp_off", "p_lim_off")]
    R["a_erpm_model"] = erpm_model_delay(runs, pid_p, np.arange(-0.02, 0.0401, 0.002))
    R["a_erpm_model"]["note"] = "open-loop controller of actuators.py (fitted with delay %.1f ms on the 10 ms ZOH grid), exact command bag times, 2 ms grid" % (act["delay"] * 1e3)
    print("(a)", json.dumps(R["a_erpm_events"]["d_cur_ms"]), json.dumps(R["a_erpm_events"]["d_erpm_ms"]), R["a_erpm_model"]["best_inst_ms"], R["a_erpm_model"]["best_avg20_ms"], flush=True)
    # (b)
    sev = []
    for run in runs:
        z = load_raw(run, ["servo", "servo_tb", "ms", "ms_th"])
        p = C.load(run)
        es = servo_events(run, z, p)
        tg = z["ms_th"]; gz = z["ms"][:, 5]
        for e in es:
            d, c, g = servo_hinge(tg, gz, e["t"], e["ds"])
            e.update(d_meas=d, c_meas=c, gain_meas=g)
        sev += es
    R["b_servo_events"] = dict(n_events=len(sev))
    if not a.skip_model and sev:
        delays = np.arange(0.0, 0.1201, 0.005)
        M = servo_model(sev, delays)
        okidx = np.where(M["ok"])[0]
        for j, i in enumerate(okidx):
            e = sev[i]; tgr = M["t_grid"][j]
            e["d_model_fit"], _, e["gain_model_fit"] = servo_hinge(tgr, M["r_fit"][j], e["t"], e["ds"])
            e["d_model_zero"], _, e["gain_model_zero"] = servo_hinge(tgr, M["r_zero"][j], e["t"], e["ds"])
            # delay scan: rmse of the measured yaw rate (gyro interpolated on the model grid) over [t0, t0 + 0.25]
            z = load_raw(e["run"], ["ms", "ms_th"])
            rm = np.interp(tgr, z["ms_th"], z["ms"][:, 5])
            mm = (tgr >= e["t"]) & (tgr <= e["t"] + 0.25)
            bias = np.mean(rm[tgr < e["t"]] - M["r_fit"][j][tgr < e["t"]]) if (tgr < e["t"]).any() else 0.0
            rms = np.sqrt(np.mean((M["scan"][:, j][:, mm] - (rm[mm] - bias)) ** 2, 1))
            e["d_scan"] = float(delays[int(np.argmin(rms))]); e["scan_rms"] = rms.tolist()
        R["b_model"] = dict(tau_d_ms=M["tau_d"] * 1e3, tau_s_ms=M["tau_s"] * 1e3, delays_ms=(delays * 1e3).tolist())
    gs = [e for e in sev if e.get("gain_meas", 0) > 0.5 and e.get("c_meas", 0) > 0]
    R["b_servo_events"].update(
        n_good=len(gs),
        d_meas_ms=stats([1e3 * e["d_meas"] for e in gs]),
        d_model_fit_ms=stats([1e3 * e["d_model_fit"] for e in gs if "d_model_fit" in e]),
        d_model_zero_ms=stats([1e3 * e["d_model_zero"] for e in gs if "d_model_zero" in e]),
        d_meas_minus_model_fit_ms=stats([1e3 * (e["d_meas"] - e["d_model_fit"]) for e in gs if "d_model_fit" in e]),
        d_scan_ms=stats([1e3 * e["d_scan"] for e in gs if "d_scan" in e]),
        vx=stats([e["vx"] for e in gs]),
        by_kind={k: dict(d_meas_ms=stats([1e3 * e["d_meas"] for e in gs if e["kind"] == k]),
                         d_model_fit_ms=stats([1e3 * e["d_model_fit"] for e in gs if e["kind"] == k and "d_model_fit" in e]),
                         d_scan_ms=stats([1e3 * e["d_scan"] for e in gs if e["kind"] == k and "d_scan" in e])) for k in ("grip", "slip")})
    if "b_model" in R:
        allscan = np.array([e["scan_rms"] for e in gs if "scan_rms" in e])
        if len(allscan):
            R["b_model"]["scan_rms_mean"] = allscan.mean(0).tolist()
            R["b_model"]["d_scan_pooled_ms"] = float(R["b_model"]["delays_ms"][int(np.argmin(allscan.mean(0)))])
    json.dump(sev, open(os.path.join(a.out, "latency_servo_events.json"), "w"))
    print("(b)", json.dumps(R["b_servo_events"]), flush=True)
    # (c), (d)
    ch = {e["run"]: e for e in json.load(open(os.path.expanduser("~/imu_odometry/data/real/1111/check.json")))}
    per = {}
    for run in runs:
        per[run] = dict(imu=imu_offsets(run), glim=glim_offsets(run),
                        check_json=dict(lvx=ch[run]["lag_lvx_ms"]["lag_ms"], vimu=ch[run]["lag_vimu_ms"]["lag_ms"], gt=ch[run]["lag_gt_ms"]["lag_ms"],
                                        gt_bag=ch[run]["lag_gt_bagtime_ms"]["lag_ms"]))
        print(run, json.dumps({k: round(v["shift_ms"], 2) for k, v in per[run]["imu"].items()}), json.dumps({k: round(v["shift_ms"], 1) for k, v in per[run]["glim"].items()}), flush=True)
    R["c_imu"] = {k: stats([per[r]["imu"][k]["shift_ms"] for r in runs]) for k in per[runs[0]]["imu"]}
    R["d_glim"] = {k: stats([per[r]["glim"][k]["shift_ms"] for r in runs if k in per[r]["glim"]]) for k in per[runs[0]]["glim"]}
    R["check_json"] = {k: stats([per[r]["check_json"][k] for r in runs]) for k in ("lvx", "vimu", "gt", "gt_bag")}
    R["per_run"] = per
    json.dump(R, open(os.path.join(a.out, "latency.json"), "w"), indent=1)
    figures(a.out, R, evs, sev)


def figures(out, R, evs, sev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    tw = [e for e in evs if "d_inst" in e]
    bins = np.arange(-20, 25, 1.0)
    ax[0, 0].hist([1e3 * e["d_inst"] for e in tw], bins=bins, color="#4a7ab5", alpha=0.8, label="current read as instantaneous")
    ax[0, 0].hist([1e3 * e["d_avg"] for e in tw], bins=bins, histtype="step", lw=2, color="#c0504d", label="current read as 20 ms average")
    ax[0, 0].axvline(np.median([1e3 * e["t1"] for e in tw]), color="k", ls=":", label="first core sample after the command")
    ax[0, 0].set_xlabel("cmd_erpm step (bag time) -> current onset, two-sample estimate [ms]"); ax[0, 0].set_ylabel("events"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("(a) drive command -> VESC current (%d steps)" % len(tw))
    M = R["a_erpm_model"]
    ax[0, 1].plot(M["delays_ms"], M["rms_inst"], "o-", label="model current, instantaneous"); ax[0, 1].plot(M["delays_ms"], M["rms_avg20"], "s-", label="model current, 20 ms average")
    ax[0, 1].set_xlabel("command delay in the VESC model [ms]"); ax[0, 1].set_ylabel("current rms error [A]"); ax[0, 1].legend(); ax[0, 1].set_title("(a) whole-run model delay")
    gs = [e for e in sev if e.get("gain_meas", 0) > 0.5 and e.get("c_meas", 0) > 0]
    bins = np.arange(0, 131, 5)
    ax[1, 0].hist([1e3 * e["d_meas"] for e in gs], bins=bins, color="#4a7ab5", alpha=0.8, label="measured yaw rate")
    ax[1, 0].hist([1e3 * e["d_model_fit"] for e in gs if "d_model_fit" in e], bins=bins, histtype="step", lw=2, color="#c0504d", label="model, fitted delay+lag")
    ax[1, 0].hist([1e3 * e["d_model_zero"] for e in gs if "d_model_zero" in e], bins=bins, histtype="step", lw=2, color="#7f7f7f", label="model, no delay")
    ax[1, 0].set_xlabel("servo step (bag time) -> yaw-rate onset (hinge) [ms]"); ax[1, 0].legend(); ax[1, 0].set_title("(b) steering command -> yaw rate")
    if "b_model" in R and "scan_rms_mean" in R["b_model"]:
        ax[1, 1].plot(R["b_model"]["delays_ms"], R["b_model"]["scan_rms_mean"], "o-")
        ax[1, 1].axvline(R["b_model"]["tau_d_ms"], color="k", ls="--", label="fitted delay %.0f ms" % R["b_model"]["tau_d_ms"])
        ax[1, 1].set_xlabel("steering delay in the model [ms] (lag fixed %.0f ms)" % R["b_model"]["tau_s_ms"]); ax[1, 1].set_ylabel("yaw-rate rms over 0.25 s [rad/s]")
        ax[1, 1].legend(); ax[1, 1].set_title("(b) per-event delay scan, mean over events")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_latency_commands.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    runs = R["runs"]
    for k, c in (("lvx_vs_ms_th", "#4a7ab5"), ("vimu_vs_ms_th", "#c0504d")):
        ax[0].plot([R["per_run"][r]["imu"][k]["shift_ms"] for r in runs], "o", color=c, label=k)
    ax[0].plot([R["per_run"][r]["check_json"]["lvx"] for r in runs], "x", color="#4a7ab5", label="check.json lvx")
    ax[0].plot([R["per_run"][r]["check_json"]["vimu"] for r in runs], "x", color="#c0504d", label="check.json vimu")
    ax[0].set_xticks(range(len(runs))); ax[0].set_xticklabels(runs, rotation=90, fontsize=6); ax[0].set_ylabel("shift [ms] (+: later than the MicroStrain)"); ax[0].legend(fontsize=7)
    ax[0].set_title("(c) IMU gyro alignment, header time")
    for k, c in (("gt_th", "#4a7ab5"), ("gtimu_th", "#9bbb59")):
        ax[1].plot([R["per_run"][r]["glim"].get(k, {}).get("shift_ms", np.nan) for r in runs], "o", color=c, label=k)
    ax[1].set_xticks(range(len(runs))); ax[1].set_xticklabels(runs, rotation=90, fontsize=6); ax[1].set_ylabel("shift [ms] (+: GLIM stamp later than gyro)"); ax[1].legend(fontsize=7)
    ax[1].set_title("(d) GLIM pose vs MicroStrain gyro, header time")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_latency_sensors.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
