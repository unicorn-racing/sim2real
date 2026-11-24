"""Can the VESC alone (motor current + wheel speed) tell when the wheels lose grip?  Test on the real-car runs.

    cd sysid && ~/miniforge3/envs/imuchal/bin/python slip_from_current.py [--out DIR] [--fc HZ] [--no-fig]

Detector (VESC signals only; 100 Hz grid, zero-phase 2nd-order Butterworth low-pass at --fc, applied with filtfilt):
    v_w   = ERPM / (ERPM per m/s of the tire set)          a_w = d v_w / dt (central difference)
    i_acc = i - (c0 + c1 v_w + c2 v_w^2)                    drive fit when a_w > 0, brake fit when a_w < 0
    m_app = eta * F_A * i_acc / a_w          for a_w > 0   (power flows to the wheels: wheel force = eta F_A i)
          = F_A * i_acc / (eta * a_w)        for a_w < 0   (power flows back: wheel force = F_A i / eta)
    slip is flagged where |a_w| > a_th and m_app < m_th.
With grip m_app ~ m_eff = 5.2-5.4 kg (that is how F_A, eta and c0..c2 were identified, out/actuators.json);
with freely spinning wheels ~ k m = 0.103 * 4.8 kg = 0.5 kg (k: out/vehicle_params.json).
The 1/eta when braking makes the brake side give m_eff with grip: the brake slope of the regression is m_eff*eta/F_A.

Ground truth (evaluation only, never used by the detector):
    v_x  = longitudinal velocity of the car's centre line in the car axes, from the RTS-smoothed GLIM velocity of the
           IMU point (`vx_i`, `vy_i`) with the identified IMU axis yaw and lever arm removed (vehicle_params.json imu);
    dv   = v_w - v_x and s = dv / max(|v_x|, 0.5), both speeds zero-phase low-passed at 5 Hz (fixed, independent of --fc);
    slip = |dv| > 0.3 m/s (also 0.15 and 0.5).
The VESC header stamps are put on their regular 50 Hz grid first (robust line fit; the stamps jitter by ~1 ms around a
regular clock), the VESC samples are linearly interpolated to 100 Hz and then filtered.

Reads only the repo: out/prep/<run>.npz (built by prep.py from the raw runs), out/actuators.json, out/vehicle_params.json.
Runs: launch_*, spin_*, donut_*, laps (slow_*, fast_*, very_fast_*, overshoot_*). damaged_* and grip_low_1 are not used.
Writes <out>/numbers.json, fig_a_timeseries.png, fig_b_distributions.png, fig_c_roc.png and run.md.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True          # importing common must not leave __pycache__ files in the repo

import numpy as np
from scipy.signal import butter, csd, filtfilt, lfilter, lfilter_zi, welch
from scipy.stats import rankdata, spearmanr

import common as C
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

OUT_DEFAULT = s2r_paths.results("2026-11-14-slip-from-current")   # $SIM2REAL_RESULTS/...
FS = 100.0
DT = 1.0 / FS
FC_DEFAULT = 2.0             # detector low-pass [Hz]; chosen from cutoff_evidence() and the --fc sweep (numbers.json: cutoff_evidence, sweep_fc)
FC_TRUTH = 5.0               # ground-truth low-pass [Hz] for v_w and v_x (fixed)
A_TH = 1.0                   # |a_w| threshold [m/s^2]
M_TH = 2.5                   # apparent-mass threshold [kg]
M_TH2 = 4.0                  # second operating point (slick tires sit above 2.5 kg, see the floor in physics_floor())
SLIP_THS = (0.15, 0.3, 0.5)  # truth thresholds on |dv| [m/s]
SLIP_MAIN = 0.3
EDGE = 0.25                  # [s] dropped at both ends of every run (filter start-up; the runs start at rest)
V_REV = -0.2                 # samples with v_w below this (wheels turning backwards, 0.9 % of samples) are not used
FC_SWEEP = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0)
ATH_SWEEP = (0.5, 1.0, 2.0, 3.0)
MTH_SWEEP = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
SHIFTS = (-0.03, 0.03)       # [s] VESC samples taken this much earlier than stamped (+) / later (-): truth alignment check
LAUNCH_CMD = 15000.0         # [ERPM] a command step above this is a launch
TYPES = {"launch": ("launch",), "spin": ("spin",), "donut": ("donut",), "lap": ("slow", "fast", "very_fast", "overshoot")}
LAP_SEQS = ("slow", "fast", "very_fast", "overshoot")
COND_LABEL = {"unsuffixed": "종이테이프", "normal": "normal", "slick": "slick"}
TYPE_LABEL = {"launch": "출발 (launch)", "spin": "스핀 (spin)", "donut": "도넛 (donut)", "lap": "주행 랩"}

# dataviz reference palette (light): categorical slots in fixed order, text ink, chrome
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COND_COLOR = {"unsuffixed": BLUE, "normal": ORANGE, "slick": AQUA}


def run_type(run):
    s = C.seq_of(run)
    return next((k for k, v in TYPES.items() if s in v), None)


# ----------------------------------------------------------------------------------------------------------------------
# parameters and signals
# ----------------------------------------------------------------------------------------------------------------------
def params():
    J = json.load(open(os.path.join(C.OUT, "actuators.json")))
    V = json.load(open(os.path.join(C.OUT, "vehicle_params.json")))
    P = dict(k=V["model"]["drivetrain"]["wheel_inertia_over_m"], imu=V["model"]["imu"], mass=V["model"]["geometry"]["mass"],
             ramp_erpm_per_s=J["vesc_pid"]["ramp"], tire={})
    for c in C.CONDS:
        x = J["current_vs_accel"][c]; tv = V["model"]["tire"]["conditions"][c]
        P["tire"][c] = dict(
            erpm_per_mps=J["erpm_per_mps"][c]["median"], F_A=x["F_em_N_per_A"], eta=x["eta"], m_eff=x["m_eff"],
            drive=[x["drive"][q] for q in ("c0", "c1", "c2")], brake=[x["brake"][q] for q in ("c0", "c1", "c2")],
            slope_drive=x["drive"]["A_per_mps2"], slope_brake=x["brake"]["A_per_mps2"],
            mu_plateau=0.5 * (tv["front"]["mu_at_slip_1"] + tv["rear"]["mu_at_slip_1"]),
            kx=tv["kx"], bcd=0.5 * (tv["front"]["stiffness_BCD"] + tv["rear"]["stiffness_BCD"]))
    return P


def regular_times(t):
    """The VESC is polled on a regular 50 Hz clock; the header stamps jitter around it (interval std ~1 ms, lag-1
    autocorrelation -0.5, the 10-step interval spread equals the 1-step spread). Robust line fit stamp = a + b k."""
    dt = np.diff(t); T = np.median(dt)
    # a dropped sample shows as an interval near 2T; a late stamp as ~1.5T followed by ~0.5T (not a gap: count it as 1)
    k = np.r_[0, np.cumsum(np.where(dt > 1.75 * T, np.round(dt / T), 1.0))]
    A = np.c_[np.ones_like(t), k]; co = np.linalg.lstsq(A, t, rcond=None)[0]
    for _ in range(3):
        res = t - A @ co; m = np.abs(res) < max(5 * res.std(), 2e-3)
        co = np.linalg.lstsq(A[m], t[m], rcond=None)[0]
    tr = A @ co; res = t - tr
    return tr, dict(period_ms=float(co[1] * 1e3), resid_rms_ms=float(res.std() * 1e3), resid_max_ms=float(np.abs(res).max() * 1e3),
                    n_missing=int(k[-1] + 1 - len(t)))


def lp(x, fc, fs, causal=False):
    b, a = butter(2, fc / (0.5 * fs))
    if causal:
        return lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])[0]
    return filtfilt(b, a, x, padtype="odd", padlen=min(len(x) - 1, int(3 * fs / fc)))


class Run:
    """Raw signals of one prepared run: VESC samples (50 Hz, regularised stamps) and ground truth (200 Hz)."""

    def __init__(self, run, P):
        d = C.load(run)
        self.run, self.cond, self.type, self.seq = run, C.cond_of(run), run_type(run), C.seq_of(run)
        tp = P["tire"][self.cond]; core = d["core"]
        self.tc, self.stamp = regular_times(d["core_t"])
        # forward-torque current exactly as prep.py: the VESC current is "directional", times the sign of the rotation
        sgn = np.where(np.abs(core[:, 0]) > 100.0, np.sign(-core[:, 0]), np.where(np.abs(core[:, 1]) > 0.003, np.sign(core[:, 1]), 1.0))
        self.vw50 = -core[:, 0] / tp["erpm_per_mps"]; self.i50 = core[:, 2] * sgn
        im = P["imu"]; ce, se = np.cos(im["axis_yaw"]), np.sin(im["axis_yaw"]); r = d["r"]
        vxa = d["vx_i"] * ce - d["vy_i"] * se; vya = d["vx_i"] * se + d["vy_i"] * ce         # IMU axes -> car axes
        self.t200, self.r200 = d["t"], r
        self.vx200 = vxa + r * im["y_left_of_cg"]                                             # centre line (inverse of
        self.vy200 = vya - r * im["x_ahead_of_cg"]                                            # single_track_model.imu_velocity)
        self.vx_imu200 = d["vx_i"]
        self.cmd200 = d["cmd_erpm"]
        t0, t1 = max(self.tc[0], self.t200[0]), min(self.tc[-1], self.t200[-1])
        self.t = np.arange(np.ceil(t0 * FS), np.floor(t1 * FS) + 1) / FS


def signals(R, P, fc, causal=False, shift=0.0, a_th=A_TH):
    """100 Hz detector signals and ground truth of one run. shift > 0: VESC samples moved earlier by `shift` seconds."""
    tp = P["tire"][R.cond]; t = R.t
    vw_raw = np.interp(t, R.tc - shift, R.vw50); i_raw = np.interp(t, R.tc - shift, R.i50)
    vw = lp(vw_raw, fc, FS, causal); i = lp(i_raw, fc, FS, causal)
    aw = np.diff(vw, prepend=vw[0]) / DT if causal else np.gradient(vw, DT)
    drive = aw > 0
    cc = np.where(drive[:, None], np.array(tp["drive"])[None, :], np.array(tp["brake"])[None, :])
    i_res = cc[:, 0] + cc[:, 1] * vw + cc[:, 2] * vw ** 2
    i_acc = i - i_res
    with np.errstate(divide="ignore", invalid="ignore"):
        m_app = np.where(drive, tp["eta"], 1.0 / tp["eta"]) * tp["F_A"] * i_acc / aw
    # ground truth (fixed 5 Hz zero-phase for both speeds)
    vw_t = lp(vw_raw, FC_TRUTH, FS)
    vx_t = np.interp(t, R.t200, lp(R.vx200, FC_TRUTH, 200.0))
    dv = vw_t - vx_t; s = dv / np.maximum(np.abs(vx_t), 0.5)
    vx_imu_t = np.interp(t, R.t200, lp(R.vx_imu200, FC_TRUTH, 200.0))
    # GT body acceleration at the detector's bandwidth (physics check only): a_x = dvx/dt - r vy
    ax = np.interp(t, R.t200, np.gradient(lp(R.vx200, fc, 200.0), R.t200) - lp(R.r200, fc, 200.0) * lp(R.vy200, fc, 200.0))
    k = P["k"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m_pred = tp["m_eff"] * (k + ax / aw) / (1 + k)
    ev = (t >= t[0] + EDGE) & (t <= t[-1] - EDGE)
    base = ev & (vw > V_REV)
    moving = (vx_t > 0.3) | (vw_t > 0.3)
    cmd = np.interp(t, R.t200, R.cmd200)
    growing = (np.sign(dv) * np.gradient(dv, DT) > 1.0) & (np.abs(dv) > 0.15)        # diagnostic truth, see growth_truth_auc
    return dict(t=t, vw=vw, aw=aw, i=i, i_res=i_res, i_acc=i_acc, m_app=m_app, vw_t=vw_t, vx_t=vx_t, vx_imu_t=vx_imu_t,
                dv=dv, s=s, ax=ax, m_pred=m_pred, ev=ev, base=base, moving=moving & ev, valid=base & (np.abs(aw) > a_th), cmd=cmd,
                growing=growing)


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def auc(score, y):
    """ROC AUC (Mann-Whitney, ties counted half). score: higher = more slip-like."""
    n1 = int(y.sum()); n0 = int(len(y) - n1)
    if n1 < 10 or n0 < 10:
        return None
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(score, y):
    o = np.argsort(-score, kind="mergesort"); ys, ss = y[o], score[o]
    tp, fp = np.cumsum(ys), np.cumsum(~ys); keep = np.r_[ss[1:] != ss[:-1], True]
    return np.r_[0.0, fp[keep] / max(1, (~y).sum())], np.r_[0.0, tp[keep] / max(1, y.sum())]


def segments(mask, merge=0):
    """Inclusive [start, end] index pairs of the True runs of mask; runs separated by <= merge False samples are joined."""
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    s, e = idx[::2], idx[1::2] - 1
    out = []
    for a, b in zip(s, e):
        if out and a - out[-1][1] - 1 <= merge:
            out[-1][1] = b
        else:
            out.append([int(a), int(b)])
    return out


def det_stats(m, y, m_th=M_TH, m_th2=M_TH2):
    n1 = int(y.sum()); n0 = int(len(y) - n1)
    out = dict(n=int(len(y)), n_slip=n1, n_grip=n0, auc=auc(-m, y))
    for nm, th in (("", m_th), ("_m4", m_th2)):
        f = m < th; tp = int((f & y).sum()); fp = int((f & ~y).sum())
        out["precision" + nm] = tp / (tp + fp) if tp + fp else None
        out["recall" + nm] = tp / n1 if n1 else None
        out["fpr" + nm] = fp / n0 if n0 else None
    out["m_app_median_slip"] = float(np.median(m[y])) if n1 else None
    out["m_app_median_grip"] = float(np.median(m[~y])) if n0 else None
    return out


def concat(rows, Rs):
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    for nm, f in (("cond", lambda R: R.cond), ("type", lambda R: R.type), ("seq", lambda R: R.seq), ("run", lambda R: R.run)):
        cat[nm] = np.concatenate([np.full(len(r["t"]), f(R)) for r, R in zip(rows, Rs)])
    return cat


def detection_tables(cat, slip_th, m_th=M_TH):
    """AUC, precision / recall at m_th (and 4 kg) for driving / braking, pooled and per tire set / run type."""
    v = cat["valid"]; y_all = np.abs(cat["dv"]) > slip_th
    out = {}
    for dname, dm in (("drive", cat["aw"] > 0), ("brake", cat["aw"] < 0), ("both", np.ones(len(v), bool))):
        T = {}
        sel = v & dm
        T["all"] = det_stats(cat["m_app"][sel], y_all[sel], m_th)
        T["by_tire"] = {c: det_stats(cat["m_app"][sel & (cat["cond"] == c)], y_all[sel & (cat["cond"] == c)], m_th) for c in C.CONDS}
        T["by_type"] = {ty: det_stats(cat["m_app"][sel & (cat["type"] == ty)], y_all[sel & (cat["type"] == ty)], m_th) for ty in TYPES}
        T["by_type_tire"] = {ty: {c: det_stats(cat["m_app"][sel & (cat["type"] == ty) & (cat["cond"] == c)],
                                               y_all[sel & (cat["type"] == ty) & (cat["cond"] == c)], m_th) for c in C.CONDS} for ty in TYPES}
        out[dname] = T
    return out


def coverage(cat, slip_th=SLIP_MAIN):
    """Share of the true-slip time in which the detector can say anything at all (|a_w| > a_th)."""
    y = (np.abs(cat["dv"]) > slip_th) & cat["base"]
    out = {}
    for ty in TYPES:
        out[ty] = {}
        for c in C.CONDS + ["all"]:
            m = y & (cat["type"] == ty) & ((cat["cond"] == c) if c != "all" else True)
            out[ty][c] = dict(slip_s=float(m.sum() * DT), share_with_abs_aw_above_th=float((m & cat["valid"]).sum() / m.sum()) if m.sum() else None)
    return out


def false_alarms(rows, Rs, m_th=M_TH, slip_th=SLIP_MAIN, merge_s=0.2, pad_s=0.2):
    """Detector firings on the laps. A firing = run of flagged samples (gaps <= merge_s joined). It is false if the truth
    |dv| stays below slip_th within the firing +- pad_s (and 'false_vs_0.15' if it also stays below 0.15)."""
    acc = {}
    for S, R in zip(rows, Rs):
        if R.type != "lap":
            continue
        for dname, dm in (("drive", S["aw"] > 0), ("brake", S["aw"] < 0), ("both", np.ones(len(S["t"]), bool))):
            flag = S["valid"] & dm & (S["m_app"] < m_th)
            n_fire = n_false = n_false015 = 0; dur = 0.0
            for a, b in segments(flag, int(merge_s * FS)):
                n_fire += 1; dur += (b - a + 1) * DT
                w = slice(max(0, a - int(pad_s * FS)), b + int(pad_s * FS) + 1); mx = np.abs(S["dv"][w]).max()
                n_false += mx <= slip_th; n_false015 += mx <= 0.15
            for key in (("all", "all"), (R.seq, "all"), ("all", R.cond), (R.seq, R.cond)):
                e = acc.setdefault(dname, {}).setdefault(key, dict(minutes=0.0, fires=0, false=0, false015=0, flagged_s=0.0))
                e["minutes"] += S["moving"].sum() * DT / 60; e["fires"] += n_fire; e["false"] += n_false; e["false015"] += n_false015; e["flagged_s"] += dur
    out = {}
    for dname, D in acc.items():
        out[dname] = {}
        for (seq, c), e in D.items():
            out[dname].setdefault(seq, {})[c] = dict(driving_min=round(e["minutes"], 3), fires=e["fires"], fires_per_min=e["fires"] / e["minutes"],
                                                     false_alarms=e["false"], false_alarms_per_min=e["false"] / e["minutes"],
                                                     false_alarms_vs_015_per_min=e["false015"] / e["minutes"], flagged_share=e["flagged_s"] / 60 / e["minutes"])
    return out


def truth_events(S, R, slip_th=SLIP_MAIN):
    """Truth slip events: |dv| > slip_th for >= 50 ms (same-sign gaps < 0.1 s joined). Onset = first sample above slip_th;
    onset015 = start of the |dv| > 0.15 stretch that leads into it. Context from the (recorded) command: 'launch' = spin
    starting <= 1.5 s after a command step above 15,000 ERPM, 'brake' = negative slip <= 1.5 s after the command fell to 0."""
    t, dv, cmd = S["t"], S["dv"], S["cmd"]
    up = t[1:][(cmd[1:] >= LAUNCH_CMD) & (cmd[:-1] < LAUNCH_CMD)]
    kd = np.flatnonzero((cmd[1:] < 1000.0) & (cmd[:-1] >= 1000.0)) + 1                    # command released ...
    down = t[[k for k in kd if cmd[max(0, k - 10):k].max() > LAUNCH_CMD]]                # ... from a launch-level command
    ev = []
    for sign in (1, -1):
        for a, b in segments((sign * dv > slip_th) & S["ev"], int(0.1 * FS)):
            if (b - a + 1) * DT < 0.05:
                continue
            j = a
            while j > 0 and sign * dv[j - 1] > 0.15:
                j -= 1
            t_on = t[a]
            ctx, t_cmd = "other", None
            if sign > 0 and np.any((up >= t_on - 1.5) & (up <= t_on + 0.1)):
                ctx, t_cmd = "launch", float(up[(up >= t_on - 1.5) & (up <= t_on + 0.1)][-1])
            if sign < 0 and np.any((down >= t_on - 1.5) & (down <= t_on + 0.1)):
                ctx, t_cmd = "brake", float(down[(down >= t_on - 1.5) & (down <= t_on + 0.1)][-1])
            ev.append(dict(i0=a, i1=b, j015=j, sign=sign, t_on=float(t_on), t_on015=float(t[j]), t_end=float(t[b]), ctx=ctx, t_cmd=t_cmd,
                           peak_dv=float(dv[a + np.argmax(sign * dv[a:b + 1])])))
    return sorted(ev, key=lambda e: e["t_on"])


def event_delays(S, events, m_th, pre_s=0.3):
    """First flagged sample (same direction as the slip: spin <-> a_w > 0, lock-up <-> a_w < 0) between the command that
    caused the event (launch step / release; else onset - pre_s) and the end of the event. Negative delay = the detector
    fired before |dv| reached the threshold (m_app sees the wheel outrun the body before the slip has built up)."""
    out = []
    for e in events:
        t = S["t"]; dm = np.sign(S["aw"]) == e["sign"]
        flag = S["valid"] & dm & (S["m_app"] < m_th)
        t0 = e["t_cmd"] if e["t_cmd"] is not None else e["t_on"] - pre_s
        w = np.flatnonzero(flag & (t >= t0) & (t <= e["t_end"]))
        ins = S["valid"] & dm & (t >= e["t_on"]) & (t <= e["t_end"])
        tf = float(t[w[0]]) if len(w) else None
        out.append(dict(e, detected=bool(len(w)), delay_s=tf - e["t_on"] if len(w) else None,
                        delay015_s=tf - e["t_on015"] if len(w) else None,
                        onset_after_cmd_s=e["t_on"] - e["t_cmd"] if e["t_cmd"] is not None else None,
                        flag_after_cmd_s=tf - e["t_cmd"] if (len(w) and e["t_cmd"] is not None) else None,
                        m_app_median=float(np.median(S["m_app"][ins])) if ins.sum() else None,
                        m_pred_median=float(np.median(S["m_pred"][ins])) if ins.sum() else None,
                        valid_share=float(ins.sum() / max(1, e["i1"] - e["i0"] + 1))))
    return out


def summarize_delays(D):
    d = [x["delay_s"] for x in D if x["detected"]]; d15 = [x["delay015_s"] for x in D if x["detected"]]
    mm = [x["m_app_median"] for x in D if x["m_app_median"] is not None]
    oc = [x["onset_after_cmd_s"] for x in D if x["onset_after_cmd_s"] is not None]
    fcm = [x["flag_after_cmd_s"] for x in D if x["flag_after_cmd_s"] is not None]
    pct = lambda a, q: float(np.percentile(a, q)) if a else None
    return dict(n_events=len(D), n_detected=len(d), detected_share=len(d) / len(D) if D else None,
                delay_median_s=pct(d, 50), delay_p10_s=pct(d, 10), delay_p90_s=pct(d, 90), delay_min_s=min(d) if d else None, delay_max_s=max(d) if d else None,
                delay015_median_s=pct(d15, 50), onset_after_cmd_median_s=pct(oc, 50), flag_after_cmd_median_s=pct(fcm, 50),
                m_app_median_in_event=pct(mm, 50))


def launch_delay_tables(rows, Rs, m_th):
    out = {}
    for ctx in ("launch", "brake"):
        out[ctx] = {}
        for c in C.CONDS + ["all"]:
            D = []
            for S, R in zip(rows, Rs):
                if R.type != "launch" or (c != "all" and R.cond != c):
                    continue
                D += [dict(x, run=R.run) for x in event_delays(S, [e for e in truth_events(S, R) if e["ctx"] == ctx], m_th)]
            out[ctx][c] = dict(summarize_delays(D), events=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()
                                                             if k in ("run", "t_cmd", "t_on", "t_on015", "t_end", "peak_dv", "detected", "delay_s", "delay015_s",
                                                                      "onset_after_cmd_s", "flag_after_cmd_s", "m_app_median", "m_pred_median", "valid_share")} for x in D])
    return out


def physics_floor(P):
    """Lowest m_app a ramp-limited wheel spin can produce: the VESC ramps the setpoint at `ramp` ERPM/s, so a_w <= a_ramp,
    while the car still gets mu g. m_app = m_eff (k + a_x / a_w) / (1 + k) >= m_eff (k + mu g / a_ramp) / (1 + k)."""
    out = {}
    for c in C.CONDS:
        tp = P["tire"][c]; a_ramp = P["ramp_erpm_per_s"] / tp["erpm_per_mps"]; mug = tp["mu_plateau"] * C.G
        out[c] = dict(a_ramp_mps2=a_ramp, mu_plateau=tp["mu_plateau"], mu_g_mps2=mug, ratio_ax_over_aw=mug / a_ramp,
                      m_floor_kg=tp["m_eff"] * (P["k"] + mug / a_ramp) / (1 + P["k"]) if mug < a_ramp else None,
                      note="mu g > a_ramp: the ramp cannot outrun the tires, no ramp-limited spin" if mug >= a_ramp else "")
    out["k_m_kg"] = P["k"] * P["mass"]
    return out


def physics_check(cat, slip_th=SLIP_MAIN):
    """m_app (current) against m_pred = m_eff (k + a_x / a_w) / (1 + k) (ground-truth a_x): does the current measure
    what the mechanics says it should?"""
    out = {}
    y = np.abs(cat["dv"]) > slip_th
    for c in C.CONDS:
        for dname, dm in (("drive", cat["aw"] > 0), ("brake", cat["aw"] < 0)):
            sel = cat["valid"] & dm & (cat["cond"] == c) & np.isfinite(cat["m_pred"])
            a, b = cat["m_app"][sel], cat["m_pred"][sel]
            ok = (b > 0.05) & (b < 50)
            out.setdefault(c, {})[dname] = dict(
                n=int(sel.sum()), spearman=float(spearmanr(a, b)[0]) if sel.sum() > 20 else None,
                median_ratio_m_app_over_m_pred=float(np.median(a[ok] / b[ok])) if ok.sum() else None,
                slip=dict(m_app_median=float(np.median(a[y[sel]])) if y[sel].sum() else None, m_pred_median=float(np.median(b[y[sel]])) if y[sel].sum() else None),
                grip=dict(m_app_median=float(np.median(a[~y[sel]])) if (~y[sel]).sum() else None, m_pred_median=float(np.median(b[~y[sel]])) if (~y[sel]).sum() else None))
    return out


def cutoff_evidence(Rs, P):
    """What the 50 Hz VESC signals contain, by frequency, on the grip laps (slow / fast / very_fast), raw samples on the
    regularised stamps: coherence current vs a_w, the apparent mass |H| = eta F_A |S_ai / S_aa| (H1, biased low by noise in
    a_w) and eta F_A S_ii / |S_ia| (H2, biased high by noise in i); coherence with the ground truth (v_w vs v_x, i vs a_x).
    With grip the tire couples wheel and body through its slip stiffness like a damper: a_x = a_w / (1 + j w / w_c),
    w_c = g kx BCD / v, so even with grip the motor sees less than m_eff above f_c = w_c / 2 pi."""
    NP, fs = 100, 50.0
    freqs = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0)
    out = {}
    for c in C.CONDS:
        A = dict(aa=0, ii=0, ai=0, vv=0, xx=0, vx=0, gg=0, ig=0)
        n = 0
        for R in Rs:
            if R.cond != c or R.seq not in ("slow", "fast", "very_fast"):
                continue
            aw = np.gradient(R.vw50, R.tc)
            vx = np.interp(R.tc, R.t200, lp(R.vx200, 20.0, 200.0)); axg = np.gradient(vx, R.tc)
            mov = np.convolve((R.vw50 > 0.8).astype(float), np.ones(25) / 25, "same") > 0.99
            for a, b in segments(mov):
                if b - a + 1 < 2 * NP:
                    continue
                sl = slice(a, b + 1); w = b - a + 1; n += w
                kw = dict(fs=fs, nperseg=NP, detrend="linear")
                f, p = welch(aw[sl], **kw); A["aa"] = A["aa"] + p * w
                _, p = welch(R.i50[sl], **kw); A["ii"] = A["ii"] + p * w
                _, p = csd(aw[sl], R.i50[sl], **kw); A["ai"] = A["ai"] + p * w
                _, p = welch(R.vw50[sl], **kw); A["vv"] = A["vv"] + p * w
                _, p = welch(vx[sl], **kw); A["xx"] = A["xx"] + p * w
                _, p = csd(R.vw50[sl], vx[sl], **kw); A["vx"] = A["vx"] + p * w
                _, p = welch(axg[sl], **kw); A["gg"] = A["gg"] + p * w
                _, p = csd(R.i50[sl], axg[sl], **kw); A["ig"] = A["ig"] + p * w
        tp = P["tire"][c]; g = tp["eta"] * tp["F_A"]
        coh_ia = np.abs(A["ai"]) ** 2 / (A["aa"] * A["ii"]); coh_vx = np.abs(A["vx"]) ** 2 / (A["vv"] * A["xx"])
        coh_ig = np.abs(A["ig"]) ** 2 / (A["ii"] * A["gg"])
        H1 = g * np.abs(A["ai"]) / A["aa"]; H2 = g * A["ii"] / np.abs(A["ai"])
        idx = [int(np.argmin(np.abs(f - q))) for q in freqs]
        wc = C.G * tp["kx"] * tp["bcd"]
        out[c] = dict(freq_hz=[float(f[i]) for i in idx], coherence_current_vs_aw=[round(float(coh_ia[i]), 3) for i in idx],
                      m_app_H1_kg=[round(float(H1[i]), 2) for i in idx], m_app_H2_kg=[round(float(H2[i]), 2) for i in idx],
                      coherence_vw_vs_vx_gt=[round(float(coh_vx[i]), 3) for i in idx], coherence_current_vs_ax_gt=[round(float(coh_ig[i]), 3) for i in idx],
                      tire_corner_hz_at_3mps=wc / (2 * np.pi * 3.0), tire_corner_hz_at_5mps=wc / (2 * np.pi * 5.0), n_samples_50hz=n,
                      m_eff_kg=tp["m_eff"])
    return out


def lap_grip_m_app(cat, slip_th=SLIP_MAIN):
    """Median (and 10th percentile) m_app on the laps where the truth says grip: drops when the cutoff passes f_c."""
    sel = cat["valid"] & (cat["type"] == "lap") & (np.abs(cat["dv"]) <= slip_th)
    out = {}
    for dname, dm in (("drive", cat["aw"] > 0), ("brake", cat["aw"] < 0)):
        m = cat["m_app"][sel & dm]
        out[dname] = dict(median=float(np.median(m)), p10=float(np.percentile(m, 10)), share_below_m_th=float((m < M_TH).mean()))
    return out


def accel_error_grip_laps(rows, Rs, P):
    """rms of (a_w - a_x) and of (current-based acceleration - a_x) against the ground truth on the grip laps
    (slow / fast / very_fast, |dv| < 0.15 m/s, v_x > 1 m/s). Current-based: eta^(+-1) F_A i_acc / m_eff."""
    out = {}
    for c in C.CONDS:
        e_w, e_i, a = [], [], []
        for S, R in zip(rows, Rs):
            if R.cond != c or R.seq not in ("slow", "fast", "very_fast"):
                continue
            tp = P["tire"][c]; m = S["ev"] & (np.abs(S["dv"]) < 0.15) & (S["vx_t"] > 1.0)
            ai = np.where(S["aw"] > 0, tp["eta"], 1.0 / tp["eta"]) * tp["F_A"] * S["i_acc"] / tp["m_eff"]
            e_w.append((S["aw"] - S["ax"])[m]); e_i.append((ai - S["ax"])[m]); a.append(S["ax"][m])
        rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
        out[c] = dict(rms_aw_minus_ax=rms(e_w), rms_current_accel_minus_ax=rms(e_i), rms_ax=rms(a))
    return out


def calibration_clean_grip(cat, P):
    """m_app where the ground truth says clean grip (|dv| < 0.1 m/s and |a_x - a_w| < 0.25 m/s^2): should be m_eff."""
    out = {}
    for c in C.CONDS:
        for dname, dm in (("drive", cat["aw"] > 0), ("brake", cat["aw"] < 0)):
            sel = cat["valid"] & dm & (cat["cond"] == c) & (np.abs(cat["dv"]) < 0.1) & (np.abs(cat["ax"] - cat["aw"]) < 0.25)
            m = cat["m_app"][sel]
            out.setdefault(c, {})[dname] = dict(n=int(sel.sum()), median=float(np.median(m)), p25=float(np.percentile(m, 25)),
                                                p75=float(np.percentile(m, 75)), m_eff=P["tire"][c]["m_eff"])
    return out


def growth_truth_auc(cat, rate=1.0, min_dv=0.15):
    """Diagnostic truth 'slip growing': sign(dv) d(dv)/dt > rate [m/s^2] and |dv| > min_dv. m_app compares the wheel and
    the body acceleration, i.e. it sees d(dv)/dt, not dv; this tests that reading."""
    g = cat["growing"]
    out = {}
    for dname, dm in (("drive", cat["aw"] > 0), ("brake", cat["aw"] < 0)):
        sel = cat["valid"] & dm
        out[dname] = dict(all=dict(auc=auc(-cat["m_app"][sel], g[sel]), n_pos=int(g[sel].sum()), n=int(sel.sum())),
                          by_type={ty: auc(-cat["m_app"][sel & (cat["type"] == ty)], g[sel & (cat["type"] == ty)]) for ty in TYPES},
                          by_tire={c: auc(-cat["m_app"][sel & (cat["cond"] == c)], g[sel & (cat["cond"] == c)]) for c in C.CONDS})
    out["definition"] = f"sign(dv) * d(dv)/dt > {rate} m/s^2 and |dv| > {min_dv} m/s"
    return out


def lap_slip_vs_lateral(rows, Rs, slip_th=SLIP_MAIN):
    """Laps: share of driving samples with |dv| > slip_th (and with dv > +slip_th, wheels faster) per |a_y| = |v_x r| band."""
    bands = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 30))
    out = {}
    for c in C.CONDS:
        dv, ay = [], []
        for S, R in zip(rows, Rs):
            if R.type == "lap" and R.cond == c:
                m = S["base"] & S["moving"]
                dv.append(S["dv"][m]); ay.append(np.abs(S["vx_t"] * np.interp(S["t"], R.t200, lp(R.r200, FC_TRUTH, 200.0)))[m])
        dv, ay = np.concatenate(dv), np.concatenate(ay)
        out[c] = [dict(ay_band_mps2=list(b), n=int(((ay >= b[0]) & (ay < b[1])).sum()),
                       share_slip=float((np.abs(dv[(ay >= b[0]) & (ay < b[1])]) > slip_th).mean()),
                       share_wheel_faster=float((dv[(ay >= b[0]) & (ay < b[1])] > slip_th).mean())) for b in bands if ((ay >= b[0]) & (ay < b[1])).sum() > 50]
    return out


def summary_row(cat, rows, Rs, fc, P=None):
    T = detection_tables(cat, SLIP_MAIN)
    FA = false_alarms(rows, Rs)
    L = launch_delay_tables(rows, Rs, M_TH)
    L4 = launch_delay_tables(rows, Rs, M_TH2)
    out = dict(fc_hz=fc,
               auc_drive=T["drive"]["all"]["auc"], auc_brake=T["brake"]["all"]["auc"],
               recall_drive=T["drive"]["all"]["recall"], precision_drive=T["drive"]["all"]["precision"],
               recall_brake=T["brake"]["all"]["recall"], precision_brake=T["brake"]["all"]["precision"],
               auc_drive_by_tire={c: T["drive"]["by_tire"][c]["auc"] for c in C.CONDS},
               auc_brake_by_tire={c: T["brake"]["by_tire"][c]["auc"] for c in C.CONDS},
               auc_drive_by_type={ty: T["drive"]["by_type"][ty]["auc"] for ty in TYPES},
               auc_brake_by_type={ty: T["brake"]["by_type"][ty]["auc"] for ty in TYPES},
               auc_slip_growing=dict(drive=growth_truth_auc(cat)["drive"]["all"]["auc"], brake=growth_truth_auc(cat)["brake"]["all"]["auc"]),
               laps_fires_per_min=FA["both"]["all"]["all"]["fires_per_min"], laps_false_alarms_per_min=FA["both"]["all"]["all"]["false_alarms_per_min"],
               lap_grip_m_app=lap_grip_m_app(cat),
               launch_detected_share=L["launch"]["all"]["detected_share"], launch_delay_median_s=L["launch"]["all"]["delay_median_s"],
               launch_detected_share_m4={c: L4["launch"][c]["detected_share"] for c in C.CONDS + ["all"]},
               launch_delay_median_s_m4={c: L4["launch"][c]["delay_median_s"] for c in C.CONDS + ["all"]})
    if P is not None:
        out["accel_error_grip_laps"] = accel_error_grip_laps(rows, Rs, P)
    return out


def per_run_table(rows, Rs):
    out = {}
    for S, R in zip(rows, Rs):
        y = np.abs(S["dv"]) > SLIP_MAIN; e = {}
        for dname, dm in (("drive", S["aw"] > 0), ("brake", S["aw"] < 0)):
            sel = S["valid"] & dm
            st = det_stats(S["m_app"][sel], y[sel])
            e[dname] = {k: st[k] for k in ("n", "n_slip", "auc", "precision", "recall", "m_app_median_slip", "m_app_median_grip")}
        flag = S["valid"] & (S["m_app"] < M_TH)
        mins = S["moving"].sum() * DT / 60
        out[R.run] = dict(type=R.type, tire=R.cond, driving_min=round(mins, 3), slip_s=float((y & S["base"]).sum() * DT),
                          fires_per_min=len(segments(flag, int(0.2 * FS))) / mins if mins else None,
                          stamp=R.stamp, **e)
    return out


def vesc_vs_truth_lag(Rs, P):
    """Diagnostic only: regression dv = c + e v - tau a_x + a_x v / (g K) on straight grip-lap samples, per tire set.
    A clean timing offset would give one tau for all tire sets; it does not (README-style check)."""
    out = {}
    for c in C.CONDS:
        X, Y = [], []
        for R in Rs:
            if R.cond != c or R.seq not in ("slow", "fast", "very_fast"):
                continue
            S = signals(R, P, FC_TRUTH)
            ax = np.gradient(S["vx_t"], DT); r = np.interp(S["t"], R.t200, R.r200)
            m = S["ev"] & (S["vx_t"] > 1.0) & (np.abs(r) < 0.5) & (np.abs(S["dv"]) < 0.5) & (np.abs(ax) > 0.3)
            X.append(np.c_[np.ones(m.sum()), S["vx_t"][m], ax[m], ax[m] * S["vx_t"][m]]); Y.append(S["dv"][m])
        X, Y = np.concatenate(X), np.concatenate(Y)
        co = np.linalg.lstsq(X, Y, rcond=None)[0]
        out[c] = dict(tau_ms=float(-co[2] * 1e3), a_v_coef_s_per_m=float(co[3]), n=int(len(Y)), rms_m_s=float((Y - X @ co).std()))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        # NanumGothic has no U+2212 (minus) and no sub/superscripts: DejaVu Sans supplies missing glyphs, math via mathtext
        "font.family": ["NanumGothic", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
        "font.size": 12, "text.color": INK,
        "axes.titlesize": 13.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 9,
        "axes.labelsize": 12, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.frameon": False, "legend.fontsize": 11, "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def shade_slip(ax, S, t0, t1, slip_th=SLIP_MAIN):
    m = (np.abs(S["dv"]) > slip_th) & (S["t"] >= t0) & (S["t"] <= t1)
    for a, b in segments(m):
        ax.axvspan(S["t"][a] - t0, S["t"][b] - t0, color=ORANGE, alpha=0.13, lw=0, zorder=0)


def fig_timeseries(path, panels, P):
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(2, len(panels), figsize=(17, 7.6), dpi=170, sharex="col", layout="constrained",
                            gridspec_kw=dict(height_ratios=[1, 1.15]))
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.04, hspace=0.03)
    for j, (title, S, R, t0, t1) in enumerate(panels):
        tp = P["tire"][R.cond]; w = (S["t"] >= t0) & (S["t"] <= t1); tt = S["t"][w] - t0
        ax = axs[0, j]
        shade_slip(ax, S, t0, t1)
        ax.plot(tt, S["vx_t"][w], color=INK2, lw=1.6, label="차체 속도 $v_x$ (정답, GLIM)", zorder=3)
        ax.plot(tt, S["vw_t"][w], color=BLUE, lw=1.8, label="바퀴 속도 $v_w$ (VESC)", zorder=4)
        ax.set_title(title)
        ax.set_ylabel("속도 [m/s]")
        ax = axs[1, j]
        shade_slip(ax, S, t0, t1)
        m = S["m_app"].copy(); m[~S["valid"]] = np.nan
        lo, hi = 0.1, 60.0
        mm = np.clip(m[w], lo, hi)
        ax.scatter(tt, mm, s=4, color=BLUE, linewidths=0, zorder=4, rasterized=True)
        ax.axhline(tp["m_eff"], color=INK2, lw=1.1, zorder=2)
        ax.axhline(P["k"] * P["mass"], color=MUTED, lw=1.1, zorder=2)
        ax.axhline(M_TH, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.set_yscale("log"); ax.set_ylim(lo * 0.8, hi * 1.25)
        ax.set_yticks([0.1, 0.5, 1, 2.5, 5, 10, 50], ["≤0.1", "0.5", "1", "2.5", "5", "10", "≥50"])
        ax.minorticks_off()
        ax.set_xlabel(f"시간 [s] (구간 시작 {t0:g} s 기준)")
        if j == 0:
            ax.set_ylabel(r"겉보기 질량 $m_\mathrm{app}$ [kg]")
        axs[0, j].set_xlim(0, t1 - t0)
    meffs = [P["tire"][R.cond]["m_eff"] for _, _, R, _, _ in panels]
    hd = [Line2D([], [], color=BLUE, lw=1.8, label="바퀴 속도 $v_w$ (VESC ERPM)"), Line2D([], [], color=INK2, lw=1.6, label="차체 속도 $v_x$ (정답)"),
          Patch(color=ORANGE, alpha=0.25, lw=0, label=f"실제 슬립 $|v_w - v_x|$ > {SLIP_MAIN:g} m/s"),
          Line2D([], [], ls="", marker="o", ms=4, color=BLUE, label=f"$m_\\mathrm{{app}}$ (|$a_w$| > {A_TH:g} m/s$^2$ 인 샘플, 음수는 ≤0.1 줄)"),
          Line2D([], [], color=INK2, lw=1.1, label=f"그립일 때 $m_\\mathrm{{eff}}$ ({min(meffs):.2f}–{max(meffs):.2f} kg)"),
          Line2D([], [], color=MUTED, lw=1.1, label=f"바퀴만 헛돌 때 $k\\,m$ ({P['k'] * P['mass']:.2f} kg)"),
          Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 3)), label=f"임계값 $m_\\mathrm{{th}}$ = {M_TH:g} kg")]
    fig.legend(handles=hd, loc="outside upper center", ncol=4, handletextpad=0.5, columnspacing=1.6, labelcolor=INK2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_distributions(path, cat, P, T):
    plt = style()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.2), dpi=170, sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.04, hspace=0.06)
    edges = np.r_[0.06, np.geomspace(0.1, 60, 46)]
    y = np.abs(cat["dv"]) > SLIP_MAIN
    for i, (dname, dm, dl) in enumerate((("drive", cat["aw"] > 0, "가속 ($a_w$ > 0)"), ("brake", cat["aw"] < 0, "감속 ($a_w$ < 0)"))):
        for j, c in enumerate(C.CONDS):
            ax = axs[i, j]; sel = cat["valid"] & dm & (cat["cond"] == c)
            hs = {}
            for cls, col, lab in ((~y, MUTED, "그립"), (y, ORANGE, "슬립")):
                m = np.clip(cat["m_app"][sel & cls], 0.07, 59.0)
                if len(m):
                    h, _ = np.histogram(m, edges); hs[col] = h / len(m)
            # the first bin collects m_app <= 0.1 kg incl. all negative values (current against the wheel acceleration);
            # it can be far taller than the rest, so the axis is scaled to the other bins and the bin is labelled
            top = max(h[1:].max() for h in hs.values()) * 1.45
            for col, h in hs.items():
                hc = np.minimum(h, top * 0.93)
                ax.stairs(hc, edges, color=col, lw=1.8, fill=False, zorder=3 if col == ORANGE else 2)
                ax.stairs(hc, edges, color=col, alpha=0.10, fill=True, lw=0, zorder=1)
            if max(h[0] for h in hs.values()) > top * 0.93:                     # break mark on a clipped first bar
                for dy in (0.0, 0.035):
                    ax.plot([0.058, 0.103], [top * (0.80 + dy), top * (0.84 + dy)], color="white", lw=2.6, zorder=5, solid_capstyle="butt")
            under = "\n".join(f"{'슬립' if col == ORANGE else '그립'} {h[0] * 100:.0f}%" for col, h in sorted(hs.items(), key=lambda kv: kv[0] != ORANGE))
            ax.text(0.066, top * 0.97, f"≤0.1 칸\n{under}", ha="left", va="bottom", fontsize=10, color=INK2, linespacing=1.25, zorder=6)
            tp = P["tire"][c]
            ax.axvline(tp["m_eff"], color=INK2, lw=1.1, zorder=4); ax.axvline(P["k"] * P["mass"], color=MUTED, lw=1.1, zorder=4)
            ax.axvline(M_TH, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=4)
            ax.set_xscale("log"); ax.set_xlim(0.06, 60)
            ax.set_xticks([0.1, 0.5, 1, 2.5, 5, 10, 50], ["≤0.1", "0.5", "1", "2.5", "5", "10", "≥50"]); ax.minorticks_off()
            ax.set_ylim(0, top * 1.42)
            st = T["slip_0.3"][dname]["by_tire"][c]
            a_txt = f"{st['auc']:.2f}" if st["auc"] is not None else "–"
            ax.text(0.98, 0.97, f"AUC {a_txt}\n슬립 {st['n_slip']:,}\n그립 {st['n_grip']:,}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10.5, color=INK2, linespacing=1.35, zorder=6)
            ax.set_title(f"{COND_LABEL[c]} 타이어, {dl}")
            if j == 0:
                ax.set_ylabel("샘플 비율 (계급별)")
            if i == 1:
                ax.set_xlabel(r"겉보기 질량 $m_\mathrm{app}$ [kg] (로그 축, ≤0.1 칸에 음수 포함)")
    hd = [Patch(facecolor=MUTED, alpha=0.35, edgecolor=MUTED, label=f"그립 샘플 (|$v_w - v_x$| ≤ {SLIP_MAIN:g} m/s)"),
          Patch(facecolor=ORANGE, alpha=0.35, edgecolor=ORANGE, label=f"슬립 샘플 (|$v_w - v_x$| > {SLIP_MAIN:g} m/s)"),
          Line2D([], [], color=INK2, lw=1.1, label=r"$m_\mathrm{eff}$ (그립일 때)"), Line2D([], [], color=MUTED, lw=1.1, label=r"$k\,m$ (헛돌 때)"),
          Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 3)), label=f"임계값 {M_TH:g} kg")]
    fig.legend(handles=hd, loc="outside upper center", ncol=5, handletextpad=0.5, columnspacing=1.5, labelcolor=INK2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_roc(path, cat, T):
    plt = style()
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), dpi=170, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.06)
    y = np.abs(cat["dv"]) > SLIP_MAIN
    for ax, (dname, dm, dl) in zip(axs, (("drive", cat["aw"] > 0, "가속 ($a_w$ > 0)"), ("brake", cat["aw"] < 0, "감속 ($a_w$ < 0)"))):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0, zorder=1)
        for c, col, lab in [(c, COND_COLOR[c], f"{COND_LABEL[c]} 타이어") for c in C.CONDS] + [("all", INK, "전체")]:
            sel = cat["valid"] & dm & ((cat["cond"] == c) if c != "all" else True)
            sc, yy = -cat["m_app"][sel], y[sel]
            if yy.sum() < 10:
                continue
            fpr, tpr = roc_curve(sc, yy)
            st = T["slip_0.3"][dname]["by_tire"][c] if c != "all" else T["slip_0.3"][dname]["all"]
            ax.plot(fpr, tpr, color=col, lw=2.0 if c != "all" else 2.4, solid_capstyle="round", zorder=3 if c != "all" else 4,
                    label=f"{lab}  AUC {st['auc']:.2f}  (슬립 {st['n_slip']:,})")
            for th, mk in ((M_TH, "o"), (M_TH2, "s")):
                f = sc > -th                                                   # m_app < th, as in det_stats
                ax.plot(((f & ~yy).sum() / (~yy).sum()), ((f & yy).sum() / yy.sum()), ls="", marker=mk, ms=8, color=col, mec="white", mew=1.6, zorder=5)
        # reference: the same scores against the diagnostic truth "slip growing" (all tire sets)
        sel = cat["valid"] & dm; g = cat["growing"][sel]
        fpr, tpr = roc_curve(-cat["m_app"][sel], g)
        ax.plot(fpr, tpr, color=MUTED, lw=1.6, ls=(0, (5, 3)), zorder=2,
                label=f"참고: 정답을 '슬립 증가 중'으로 (전체)  AUC {auc(-cat['m_app'][sel], g):.2f}")
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="오경보율 (그립 샘플 중 슬립으로 판정한 비율)", ylabel="검출률 (슬립 샘플 중 검출한 비율)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"ROC, {dl}")
        ax.legend(loc="lower right", handlelength=1.6, labelcolor=INK2)
        ax.text(0.03, 0.97, f"● $m_\\mathrm{{app}}$ < {M_TH:g} kg    ■ $m_\\mathrm{{app}}$ < {M_TH2:g} kg", transform=ax.transAxes,
                ha="left", va="top", fontsize=10.5, color=INK2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=C.HERE, capture_output=True, text=True).stdout.strip()
    except Exception as e:      # noqa: BLE001
        return f"unknown ({e})"


def rnd(x, n=4):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--fc", type=float, default=FC_DEFAULT, help="detector low-pass cutoff [Hz]")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()
    t_start = datetime.datetime.now().astimezone(); wall = time.time()

    P = params()
    runs = [r for r in C.all_runs() if run_type(r) is not None]
    print(f"{len(runs)} runs:", " ".join(runs), flush=True)
    Rs = [Run(r, P) for r in runs]

    # --- what is in the signals, and the detector cutoff
    CE = cutoff_evidence(Rs, P)
    for c in C.CONDS:
        x = CE[c]
        print(f"\n[{c}] grip laps, by frequency {x['freq_hz']}\n  coh(i,a_w) {x['coherence_current_vs_aw']}\n  m_app H1  {x['m_app_H1_kg']}\n  m_app H2  {x['m_app_H2_kg']}"
              f"\n  coh(v_w,v_x GT) {x['coherence_vw_vs_vx_gt']}\n  coh(i,a_x GT) {x['coherence_current_vs_ax_gt']}"
              f"\n  tire corner f_c {x['tire_corner_hz_at_3mps']:.1f} Hz at 3 m/s, {x['tire_corner_hz_at_5mps']:.1f} Hz at 5 m/s, m_eff {x['m_eff_kg']:.2f}")
    sweep_fc = []
    for fc in FC_SWEEP:
        rows = [signals(R, P, fc) for R in Rs]; cat = concat(rows, Rs)
        sweep_fc.append(summary_row(cat, rows, Rs, fc, P))
        s = sweep_fc[-1]
        ew = " ".join("%.2f" % v["rms_aw_minus_ax"] for v in s["accel_error_grip_laps"].values())
        ei = " ".join("%.2f" % v["rms_current_accel_minus_ax"] for v in s["accel_error_grip_laps"].values())
        print(f"fc {fc:4.1f} Hz: AUC drive {s['auc_drive']:.3f} brake {s['auc_brake']:.3f} (growing {s['auc_slip_growing']['drive']:.3f}/{s['auc_slip_growing']['brake']:.3f})"
              f" | @2.5 kg drive P {s['precision_drive']:.2f} R {s['recall_drive']:.2f}"
              f" brake P {s['precision_brake']:.2f} R {s['recall_brake']:.2f} | laps fires {s['laps_fires_per_min']:.2f}/min false {s['laps_false_alarms_per_min']:.2f}/min"
              f" | lap grip m_app median drive {s['lap_grip_m_app']['drive']['median']:.2f} brake {s['lap_grip_m_app']['brake']['median']:.2f}"
              f" | launches detected {s['launch_detected_share']:.2f} (4 kg: {s['launch_detected_share_m4']['all']:.2f})"
              f" | a_w err {ew} current err {ei}", flush=True)

    # --- main configuration
    fc = args.fc
    rows = [signals(R, P, fc) for R in Rs]; cat = concat(rows, Rs)
    T = {f"slip_{th:g}": detection_tables(cat, th) for th in SLIP_THS}
    COV = {f"slip_{th:g}": coverage(cat, th) for th in SLIP_THS}
    FA = {f"m_th_{M_TH:g}": false_alarms(rows, Rs, M_TH), f"m_th_{M_TH2:g}": false_alarms(rows, Rs, M_TH2)}
    LD = {f"m_th_{M_TH:g}": launch_delay_tables(rows, Rs, M_TH), f"m_th_{M_TH2:g}": launch_delay_tables(rows, Rs, M_TH2)}
    PH = dict(floor=physics_floor(P), m_app_vs_m_pred=physics_check(cat), calibration_clean_grip=calibration_clean_grip(cat, P),
              auc_vs_slip_growing_truth=growth_truth_auc(cat))
    LAT = lap_slip_vs_lateral(rows, Rs)
    # operating points over m_th (pooled over all runs, and the laps' firing rates)
    sweep_mth = []
    for th in MTH_SWEEP:
        Tm = detection_tables(cat, SLIP_MAIN, th); Fm = false_alarms(rows, Rs, th)
        Lm = launch_delay_tables(rows, Rs, th)
        sweep_mth.append(dict(m_th=th, **{f"{d}_{q}": Tm[d]["all"][q] for d in ("drive", "brake") for q in ("precision", "recall", "fpr")},
                              recall_drive_by_tire={c: Tm["drive"]["by_tire"][c]["recall"] for c in C.CONDS},
                              laps_fires_per_min=Fm["both"]["all"]["all"]["fires_per_min"], laps_false_alarms_per_min=Fm["both"]["all"]["all"]["false_alarms_per_min"],
                              launch_detected_share={c: Lm["launch"][c]["detected_share"] for c in C.CONDS + ["all"]},
                              launch_delay_median_s={c: Lm["launch"][c]["delay_median_s"] for c in C.CONDS + ["all"]}))
    # sensitivity: |a_w| threshold
    sweep_ath = []
    for at in ATH_SWEEP:
        rows_a = [signals(R, P, fc, a_th=at) for R in Rs]; cat_a = concat(rows_a, Rs)
        s = summary_row(cat_a, rows_a, Rs, fc); s["a_th"] = at
        T_a = detection_tables(cat_a, SLIP_MAIN)
        s["n_valid_drive"], s["n_valid_brake"] = T_a["drive"]["all"]["n"], T_a["brake"]["all"]["n"]
        s["coverage_launch"] = coverage(cat_a)["launch"]["all"]["share_with_abs_aw_above_th"]
        sweep_ath.append(s)
    # sensitivity: causal filter (what a detector on the car would see) and VESC-vs-truth time alignment
    rows_c = [signals(R, P, fc, causal=True) for R in Rs]; cat_c = concat(rows_c, Rs)
    causal = dict(summary_row(cat_c, rows_c, Rs, fc), launch_delays={f"m_th_{M_TH:g}": launch_delay_tables(rows_c, Rs, M_TH)["launch"],
                                                                      f"m_th_{M_TH2:g}": launch_delay_tables(rows_c, Rs, M_TH2)["launch"]})
    for k in ("launch_delays",):
        for kk in causal[k]:
            for c in causal[k][kk]:
                causal[k][kk][c].pop("events", None)
    shifts = {}
    for sh in SHIFTS:
        rows_s = [signals(R, P, fc, shift=sh) for R in Rs]; cat_s = concat(rows_s, Rs)
        L = launch_delay_tables(rows_s, Rs, M_TH)
        shifts[f"{sh * 1e3:+.0f}ms"] = dict(summary_row(cat_s, rows_s, Rs, fc), launch_by_tire={c: {k: L["launch"][c][k] for k in ("n_events", "detected_share", "delay_median_s")}
                                                                                               for c in C.CONDS})
    # truth with the raw IMU-point vx_i instead of the centre line (how much the lever-arm correction matters)
    d_imu = np.abs(cat["vw_t"] - cat["vx_imu_t"]) > SLIP_MAIN; d_cl = np.abs(cat["dv"]) > SLIP_MAIN
    truth_vx_imu = dict(label_flips_share=float((d_imu != d_cl)[cat["base"]].mean()),
                        auc_drive=auc(-cat["m_app"][cat["valid"] & (cat["aw"] > 0)], d_imu[cat["valid"] & (cat["aw"] > 0)]),
                        auc_brake=auc(-cat["m_app"][cat["valid"] & (cat["aw"] < 0)], d_imu[cat["valid"] & (cat["aw"] < 0)]))
    LAG = vesc_vs_truth_lag(Rs, P)
    PR = per_run_table(rows, Rs)

    # --- print the main numbers
    print(f"\n=== main: fc {fc} Hz, |a_w| > {A_TH} m/s^2, m_th {M_TH} kg, truth |dv| > {SLIP_MAIN} m/s")
    for dname in ("drive", "brake"):
        X = T["slip_0.3"][dname]
        f = lambda s: f"AUC {s['auc'] if s['auc'] is None else round(s['auc'], 3)} P {None if s['precision'] is None else round(s['precision'], 2)} R {None if s['recall'] is None else round(s['recall'], 2)} (slip {s['n_slip']}/{s['n']})"
        print(f"[{dname}] all: {f(X['all'])}")
        for c in C.CONDS:
            print(f"   tire {c:10s}: {f(X['by_tire'][c])}")
        for ty in TYPES:
            print(f"   type {ty:10s}: {f(X['by_type'][ty])} | " + " | ".join(f"{c[:4]} {f(X['by_type_tire'][ty][c])}" for c in C.CONDS))
    print("physics floor:", {c: (None if PH['floor'][c]['m_floor_kg'] is None else round(PH['floor'][c]['m_floor_kg'], 2)) for c in C.CONDS})
    for c in C.CONDS:
        print(f"m_app vs m_pred {c}: {rnd(PH['m_app_vs_m_pred'][c], 3)}")
        print(f"   clean-grip calibration {c}: {rnd(PH['calibration_clean_grip'][c], 3)}")
    print("AUC vs slip-growing truth:", rnd({k: v for k, v in PH["auc_vs_slip_growing_truth"].items()}, 3))
    print("lap slip vs |a_y|:", rnd(LAT, 2))
    for th_key in T:
        print(f"{th_key}: drive AUC {T[th_key]['drive']['all']['auc']:.3f} brake AUC {T[th_key]['brake']['all']['auc']:.3f}")
    for key, F in FA.items():
        print(f"laps {key}: " + ", ".join(f"{seq} {F['both'][seq]['all']['fires_per_min']:.2f} fires/min ({F['both'][seq]['all']['false_alarms_per_min']:.2f} false)"
                                          for seq in ("all",) + LAP_SEQS if seq in F["both"]))
    for key, L in LD.items():
        for ctx in ("launch", "brake"):
            print(f"delays {key} {ctx}: " + " | ".join(f"{c}: {L[ctx][c]['n_detected']}/{L[ctx][c]['n_events']} median {L[ctx][c]['delay_median_s']}" for c in C.CONDS + ["all"]))
    print("causal:", rnd({k: v for k, v in causal.items() if k != "launch_delays"}, 3))
    print("causal delays:", rnd({kk: {c: (v["n_detected"], v["n_events"], v["delay_median_s"]) for c, v in vv.items()} for kk, vv in causal["launch_delays"].items()}, 3))
    print("shifts:", rnd({k: (v["auc_drive"], v["auc_brake"], v["launch_detected_share"], v["launch_delay_median_s"]) for k, v in shifts.items()}, 3))
    print("truth with vx_i:", rnd(truth_vx_imu, 3)); print("lag regression:", rnd(LAG, 3))

    # --- numbers.json
    os.makedirs(args.out, exist_ok=True)
    numbers = dict(
        about="Wheel-slip detection from the VESC alone (motor current + ERPM) on the real 1/10 car runs; sysid/slip_from_current.py. "
              "m_app = eta^(+1 drive / -1 brake) * F_A * i_acc / a_w, i_acc = i - (c0 + c1 v_w + c2 v_w^2) (drive fit if a_w > 0, brake fit if a_w < 0). "
              "Ground truth only for evaluation: dv = v_w - v_x (centre-line v_x from GLIM/RTS), slip = |dv| > 0.3 m/s.",
        detector=dict(fs_hz=FS, lowpass="2nd-order Butterworth, filtfilt (zero phase)", fc_hz=fc, a_w="central difference of the filtered v_w",
                      vesc_stamps="robust line fit on the 50 Hz poll grid, then linear interpolation to 100 Hz", a_th_mps2=A_TH, m_th_kg=M_TH, m_th2_kg=M_TH2,
                      eta_rule="eta when a_w > 0, 1/eta when a_w < 0", excluded=f"first/last {EDGE} s of each run; v_w < {V_REV} m/s (reverse rotation)"),
        truth=dict(v_x="vx at the car centre line in the car axes (vehicle_params.json imu: axis_yaw, y_left_of_cg removed)", fc_hz=FC_TRUTH,
                   slip_thresholds_mps=list(SLIP_THS), main_mps=SLIP_MAIN, s="dv / max(|v_x|, 0.5)"),
        parameters=P,
        inputs=[os.path.join(C.PREP, "<run>.npz"), os.path.join(C.OUT, "actuators.json"), os.path.join(C.OUT, "vehicle_params.json")],
        runs={ty: [r for r in runs if run_type(r) == ty] for ty in TYPES},
        cutoff_evidence=CE, sweep_fc=sweep_fc,
        physics=PH,
        detection=T, coverage=COV, false_alarms_laps=FA, launch_delays=LD, sweep_m_th=sweep_mth, sweep_a_th=sweep_ath,
        causal_filter=causal, vesc_time_shift=shifts, truth_with_imu_point_vx=truth_vx_imu, vesc_vs_truth_lag_regression=LAG,
        lap_slip_vs_lateral_accel=LAT, per_run=PR)
    with open(os.path.join(args.out, "numbers.json"), "w") as fh:
        json.dump(rnd(numbers), fh, indent=1, ensure_ascii=False)

    # --- figures
    figs = []
    if not args.no_fig:
        idx = {R.run: i for i, R in enumerate(Rs)}
        # windows in run time [s]: launch_1 stops before the reverse drive at 12.3 s
        pick = [("① 출발 launch_1 (종이테이프)", "launch_1", 0.25, 12.25), ("② 스핀 spin_slick_2 (slick)", "spin_slick_2", 0.25, 16.25),
                ("③ 주행 랩 fast_normal_2 (normal)", "fast_normal_2", 10.0, 28.0)]
        panels = [(ttl, rows[idx[r]], Rs[idx[r]], a, b) for ttl, r, a, b in pick]
        figs = [os.path.join(args.out, n) for n in ("fig_a_timeseries.png", "fig_b_distributions.png", "fig_c_roc.png")]
        fig_timeseries(figs[0], panels, P)
        fig_distributions(figs[1], cat, P, T)
        fig_roc(figs[2], cat, T)
        print("wrote", *figs)

    # --- run.md
    t_end = datetime.datetime.now().astimezone()
    cmd = " ".join([os.path.basename(sys.executable) if False else sys.executable] + [os.path.basename(sys.argv[0])] + sys.argv[1:])
    md = f"""# Run: slip detection from motor current + wheel speed

* Command (from `{C.HERE}`): `{cmd}`
* Python: `{sys.executable}` ({sys.version.split()[0]})
* Code: `{C.HERE}/slip_from_current.py`, repo `sim2real` at `git rev-parse --short HEAD` = `{git_head()}`.
  **The script is not committed** (new file, uncommitted at the time of this run); the commit is the base it ran on.
* Start: {t_start.isoformat(timespec='seconds')}  End: {t_end.isoformat(timespec='seconds')}  ({time.time() - wall:.0f} s)
* Inputs (read only): `{C.PREP}/<run>.npz` ({len(runs)} runs, built by `prep.py` from `~/imu_odometry/data/real/1111/raw`),
  `{C.OUT}/actuators.json`, `{C.OUT}/vehicle_params.json`.
* Runs: {", ".join(runs)}. Not used: damaged_1/2 (never), grip_low_1 (not in the requested set).
* Settings: 100 Hz, zero-phase Butterworth (order 2, filtfilt) at {fc:g} Hz for the detector, {FC_TRUTH:g} Hz for the truth;
  |a_w| > {A_TH:g} m/s^2; m_th = {M_TH:g} kg (second operating point {M_TH2:g} kg); truth |v_w - v_x| > {SLIP_MAIN:g} m/s (also 0.15, 0.5).
* Outputs: `numbers.json`, {", ".join(f"`{os.path.basename(f)}`" for f in figs)}, this file.
"""
    with open(os.path.join(args.out, "run.md"), "w") as fh:
        fh.write(md)
    print("wrote", os.path.join(args.out, "numbers.json"), "and run.md")


if __name__ == "__main__":
    main()
