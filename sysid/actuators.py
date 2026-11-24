"""Actuator identification that does not need the vehicle model (static / open-loop analyses).

    ~/miniforge3/envs/imuchal/bin/python sysid/actuators.py        ->  sysid/out/actuators.json

1. ERPM per (m/s) for each condition (free rolling: straight, low acceleration, low slip).
2. VESC speed controller, open loop: (cmd_erpm, measured ERPM) -> motor current. Structure found from the data:
       setpoint ramp (ERPM/s)  ->  P (limited separately for drive / brake) + I (frozen while P is saturated)
       -> total limit, battery-regen limit i >= -I_regen / duty; below a minimum |setpoint| the PI is off and a weak
       P-brake acts.
3. Electrical power balance v_in * i_in = a * ERPM * i + b * i^2 + c  ->  electromagnetic thrust per ampere.
4. Motor current vs longitudinal acceleration on low-slip samples -> thrust per ampere over the effective mass,
   drive / brake asymmetry (driveline efficiency) and from both a MASS estimate.
5. Static steering map from quasi-kinematic samples (reference for the rollout fit) and the per-run steering zero.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

import common as C

DT = 0.01
KC0 = {"unsuffixed": 3060.0, "normal": 3172.0, "slick": 3508.0}
PID_NAMES = ["ramp", "delay", "kp", "ki", "p_lim_drive", "p_lim_brake", "i_max", "i_regen", "s_min", "kp_off", "p_lim_off"]
PID_P0 = np.array([25000.0, 0.02, 0.02, 0.010, 64.0, 42.0, 100.0, 8.0, 900.0, 0.009, 25.0])
PID_LO = np.array([15000, 0.0, 0.002, 0.0, 20, 5, 60, 1, 0, 0.0, 0]); PID_HI = np.array([40000, 0.1, 0.08, 0.1, 110, 110, 110, 60, 3000, 0.05, 80])
DUTY_KE, DUTY_R, V_NOM = 2.67e-4, 0.0287, 15.6      # duty * v_in = KE * erpm + R * i  (refit below)


def erpm_gain(runs):
    out = {}
    for run in runs:
        d = C.load(run); t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; ax = np.gradient(vx, t)
        m = (np.abs(ax) < 0.7) & (np.abs(r) < 0.1) & (vx > 1.0) & (np.abs(d["vy_i"]) < 0.15)
        if m.sum() > 100:
            out[run] = dict(k=float(np.median(d["erpm"][m] / vx[m])), n=int(m.sum()))
    res = {}
    for c in C.CONDS:
        ks = np.array([v["k"] for r, v in out.items() if C.cond_of(r) == c and C.kind_of(r) == "grip"])
        res[c] = dict(median=float(np.median(ks)), min=float(ks.min()), max=float(ks.max()), n_runs=int(len(ks)))
    return res, out


def pack(runs):
    D = {}
    for r in runs:
        d = C.load(r); sl = slice(0, None, 2)
        D[r] = dict(t=d["t"][sl], cmd=d["cmd_erpm"][sl], erpm=d["erpm"][sl], cur=d["cur"][sl])
    n = max(len(D[r]["t"]) for r in runs); B = {}
    for k in ("cmd", "erpm", "cur"):
        A = np.zeros((len(runs), n))
        for i, r in enumerate(runs):
            A[i, :len(D[r][k])] = D[r][k]; A[i, len(D[r][k]):] = D[r][k][-1]
        B[k] = A
    M = np.zeros((len(runs), n), bool)
    for i, r in enumerate(runs):
        M[i, :len(D[r]["t"])] = True
    B["mask"] = M; B["t"] = [D[r]["t"] for r in runs]
    return B


def pid_sim(p, B):
    """Open-loop controller model, vectorised over runs. Returns current (forward torque current), setpoint, I term."""
    R, delay, Kp, Ki, Pd, Pb, Imax, Ireg, smin, Kp0, Pb0 = p
    cmd, erpm = B["cmd"], B["erpm"]; nr, n = cmd.shape
    k = np.arange(n) - delay / DT; k0 = np.clip(np.floor(k), 0, n - 1).astype(int); w = np.clip(k - k0, 0, 1); k1 = np.clip(k0 + 1, 0, n - 1)
    cd = cmd[:, k0] * (1 - w) + cmd[:, k1] * w
    sp = np.where(np.abs(cd[:, 0]) < 1.0, 0.0, erpm[:, 0]); I = np.zeros(nr)
    out = np.zeros((nr, n)); S = np.zeros((nr, n)); II = np.zeros((nr, n))
    for j in range(n):
        sp = sp + np.clip(cd[:, j] - sp, -R * DT, R * DT)
        e = sp - erpm[:, j]
        sg = np.sign(erpm[:, j] + 0.1 * sp + 1e-9)          # rotation direction (setpoint direction at standstill)
        pd = sg * Kp * e                                      # P term as "motoring" current
        sat = (pd > Pd) | (pd < -Pb)
        pd = np.clip(pd, -Pb, Pd)
        on = np.abs(sp) >= smin
        I = np.where(on, np.where(sat, I, np.clip(I + Ki * e * DT, -Imax, Imax)), 0.0)
        od = pd + sg * I
        duty = np.maximum(np.abs(DUTY_KE * erpm[:, j] + DUTY_R * sg * od) / V_NOM, 0.02)
        od = np.minimum(np.maximum(od, -Ireg / duty), Imax)
        od = np.where(on, od, np.clip(sg * Kp0 * e, -Pb0, Pd))
        out[:, j] = sg * od; S[:, j] = sp; II[:, j] = I
    return out, S, II


def fit_pid(runs, p0=PID_P0):
    B = pack(runs)

    def resid(p):
        o, _, _ = pid_sim(p, B)
        return (o - B["cur"])[B["mask"]][::2]
    sol = least_squares(resid, p0, bounds=(PID_LO, PID_HI), x_scale=[1000, 0.01, 0.005, 0.005, 5, 5, 5, 2, 200, 0.005, 5], diff_step=2e-2, loss="soft_l1", f_scale=5.0)
    return sol.x


def pid_rms(p, runs):
    B = pack(runs); o, _, _ = pid_sim(p, B); e = o - B["cur"]
    return {r: float(np.sqrt(np.mean(e[i][B["mask"][i]] ** 2))) for i, r in enumerate(runs)}


def electrical(runs):
    rows = []
    for run in runs:
        d = C.load(run); core = d["core"]
        rows.append(np.c_[-core[:, 0], core[:, 2], core[:, 3], core[:, 4], core[:, 1]])
    erpm, im, iin, vin, duty = np.concatenate(rows).T
    m = (erpm > 3000) & (im > 5)
    A = np.c_[erpm * im, im ** 2, np.ones(len(im))]; co = np.linalg.lstsq(A[m], (vin * iin)[m], rcond=None)[0]; res = (vin * iin)[m] - A[m] @ co
    m2 = erpm > 2000
    A2 = np.c_[erpm, im, np.ones(len(im))]; co2 = np.linalg.lstsq(A2[m2], (duty * vin)[m2], rcond=None)[0]
    return dict(power_W_per_erpm_A=float(co[0]), i2r_ohm=float(co[1]), p0_W=float(co[2]), power_fit_rms_W=float(res.std()), power_fit_R2=float(1 - res.var() / (vin * iin)[m].var()),
                duty_V_per_erpm=float(co2[0]), duty_V_per_A=float(co2[1]), duty_V0=float(co2[2]), v_in_median=float(np.median(vin)))


def current_vs_accel(runs, kc, a_em):
    """i = c_a * a + c0 + c1 v + c2 v^2 on low-slip, nearly straight samples; separately for drive and brake."""
    b, a = butter(2, 5.0 / 100.0)
    S = {c: [] for c in C.CONDS}; per_run = {}
    for run in runs:
        d = C.load(run); t = d["t"]; vx = d["vx_i"]; vy = d["vy_i"]; r = d["r_lp"]; c = C.cond_of(run); vw = d["erpm"] / kc[c]
        ax = np.gradient(filtfilt(b, a, vx), t) - r * vy; cur = filtfilt(b, a, d["cur"])
        m = (vx > 0.8) & (np.abs(r) < 0.4) & (np.abs(vw - vx) < 0.25) & (np.abs(vy) < 0.15)
        X = np.c_[ax, cur, vx][m]; S[c].append(X); per_run[run] = X
    out = {}
    for c in C.CONDS:
        X = np.concatenate(S[c]); ax, cur, vx = X.T
        A = np.c_[ax, np.ones(len(ax)), vx, vx ** 2]
        res = {}
        for nm, mm in (("all", np.ones(len(ax), bool)), ("drive", ax > 0.5), ("brake", ax < -0.5)):
            co = np.linalg.lstsq(A[mm], cur[mm], rcond=None)[0]; e = cur[mm] - A[mm] @ co
            res[nm] = dict(A_per_mps2=float(co[0]), c0=float(co[1]), c1=float(co[2]), c2=float(co[3]), rms_A=float(e.std()), n=int(mm.sum()))
        F_em = a_em * kc[c]                                     # N per A (electromagnetic, before driveline losses)
        md, mb = F_em * res["drive"]["A_per_mps2"], F_em * res["brake"]["A_per_mps2"]     # (m+mw)/eta and (m+mw)*eta
        res.update(F_em_N_per_A=float(F_em), m_eff_over_eta=float(md), m_eff_times_eta=float(mb), m_eff=float(np.sqrt(md * mb)), eta=float(np.sqrt(mb / md)))
        out[c] = res
    return out


def steering_static(runs, kc, L=0.33, lag=0.08, gain=1.47):
    per_run = {}; S = {c: [] for c in C.CONDS}
    for run in runs:
        d = C.load(run); t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; sv = np.interp(t - lag, t, d["servo"]); vw = d["erpm"] / kc[C.cond_of(run)]
        ay = vx * r; ax = np.gradient(vx, t)
        m = (vx > 0.8) & (np.abs(ay) < 0.8) & (np.abs(ax) < 1.0) & (np.abs(vw - vx) < 0.15) & (np.abs(d["vy_i"]) < 0.25)
        if m.sum() < 300:
            continue
        y = np.arctan(L * r[m] / vx[m]); S[C.cond_of(run)].append(np.c_[sv[m], y])
        per_run[run] = dict(s0=float(np.median(sv[m] - y / gain)), n=int(m.sum()))
    out = {}
    for c in C.CONDS:
        X = np.concatenate(S[c]); A = np.c_[X[:, 0], np.ones(len(X))]; co = np.linalg.lstsq(A, X[:, 1], rcond=None)[0]; e = X[:, 1] - A @ co
        out[c] = dict(gain_rad_per_unit=float(co[0]), s0=float(-co[1] / co[0]), rms_deg=float(np.degrees(e.std())), n=int(len(X)))
    return out, per_run


def main():
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    fit_runs, test_runs = C.split_runs(runs)
    res = {}
    res["erpm_per_mps"], per_run_k = erpm_gain(runs)
    kc = {c: res["erpm_per_mps"][c]["median"] for c in C.CONDS}
    print("ERPM per m/s:", {c: round(kc[c], 1) for c in kc})
    res["electrical"] = electrical(runs); print("electrical:", res["electrical"])
    res["current_vs_accel"] = current_vs_accel(runs, kc, res["electrical"]["power_W_per_erpm_A"])
    for c in C.CONDS:
        x = res["current_vs_accel"][c]
        print(f"  {c:10s} drive {x['drive']['A_per_mps2']:.2f} A/(m/s2), brake {x['brake']['A_per_mps2']:.2f} -> m_eff {x['m_eff']:.2f} kg, eta {x['eta']:.3f}")
    res["steering_static"], res["steering_zero_per_run"] = steering_static(runs, kc)
    print("steering static:", res["steering_static"])
    # --- speed controller
    p = fit_pid(fit_runs)
    res["vesc_pid"] = dict(zip(PID_NAMES, p.tolist()))
    rf, rt = pid_rms(p, fit_runs), pid_rms(p, test_runs)
    res["vesc_pid_rms_A"] = dict(fit=rf, test=rt, fit_mean=float(np.mean(list(rf.values()))), test_mean=float(np.mean(list(rt.values()))))
    print("VESC controller:", {k: round(v, 5) for k, v in res["vesc_pid"].items()})
    print("  current rms [A] fit runs:", {k: round(v, 1) for k, v in rf.items()}); print("  test runs:", {k: round(v, 1) for k, v in rt.items()})
    # uncertainty: refit on bootstrap resamples of the runs (all runs, with replacement)
    if "--boot" in sys.argv:
        rng = np.random.default_rng(0); bs = []
        for i in range(12):
            rr = list(rng.choice(runs, len(runs)))
            bs.append(fit_pid(rr, p)); print("  boot", i, np.round(bs[-1], 4), flush=True)
        bs = np.array(bs)
        res["vesc_pid_boot_std"] = dict(zip(PID_NAMES, bs.std(0).tolist()))
        print("  bootstrap std:", {k: round(v, 5) for k, v in res["vesc_pid_boot_std"].items()})
    json.dump(res, open(os.path.join(C.OUT, "actuators.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
