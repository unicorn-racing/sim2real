"""Export the fitted model: out/vehicle_params.yaml (f1tenth-gym format + full Pacejka/actuator set) and a numerical
check that the pure-numpy reference implementation (single_track_model.py) reproduces the PyTorch rollouts.

    ~/miniforge3/envs/imuchal/bin/python sysid/export.py [out/final/pac_cmd.pt]
"""
import datetime
import json
import os
import sys

import numpy as np
import torch
import yaml

import common as C
import fit as F
from data import DT, RunSet
from model import CONDS, K_ERPM, K_REF
from single_track_model import SingleTrackModel

V_NOM, DUTY_KE, DUTY_R = 15.6, 2.67e-4, 0.0287
SERVO_MIN, SERVO_MAX = 0.101, 0.719        # range the stack can command: 0.41 +- 0.6 rad * 0.5153 (joy_max_steer)


def f(x, n=6):
    return float(np.round(float(x), n))


def model_to_params(m, mass, act=None, unc=None, metrics=None):
    c = m.cfg; S = m.summary()
    L = c["L"]; lf = L * c["lf_frac"]; lr = L - lf
    pc = c["per_cond"] == "all"
    g = lambda k, i: S[k][i] if isinstance(S[k], list) else S[k]
    tire = {}
    for i, cond in enumerate(CONDS):
        j = i if pc else 0
        mu_s = S["mu_scale"][i] if c["per_cond"] == "mu" else 1.0
        ax = {}
        for a in ("f", "r"):
            Cs, Cc, D, E = g("Cs" + a, j), g("C" + a, j), g("D" + a, j) * mu_s, g("E" + a, j)
            B = Cs / (Cc * D)
            mf = lambda sl: float(D * np.sin(Cc * np.arctan(B * sl - E * (B * sl - np.arctan(B * sl)))))
            ax[a] = dict(B=f(B), C=f(Cc), D=f(D), E=f(E), stiffness_BCD=f(Cs), mu_at_5deg=f(mf(np.tan(np.radians(5))), 3), mu_at_10deg=f(mf(np.tan(np.radians(10))), 3),
                         mu_at_20deg=f(mf(np.tan(np.radians(20))), 3), mu_at_slip_1=f(mf(1.0), 3))
        tire[cond] = dict(front=ax["f"], rear=ax["r"], kx=f(g("kx", j)))
        if c["relax"]:
            tire[cond]["relaxation_length"] = f(g("sig_rel", j))
        if c["yaw_drag"]:
            tire[cond]["yaw_drag"] = f(g("yawdrag", j))
    kerpm = {cond: f(K_ERPM[cond] * S["kerpm_scale"][i], 2) for i, cond in enumerate(CONDS)}
    steer = dict(servo_zero=({cond: f(S["s0"][i]) for i, cond in enumerate(CONDS)} if isinstance(S["s0"], list) else f(S["s0"])),
                 gain=f(S["sg"]), cubic=f(S["sc3"]), delay=f(S["tau_d"]), lag=f(S["tau_s"]), servo_min=SERVO_MIN, servo_max=SERVO_MAX)
    if c["steer_rate"]:
        steer["rate_limit"] = f(S["s_rate"])
    drv = dict(ramp_erpm_per_s=f(S["dr_ramp"], 1), delay=f(S["dr_delay"]), kp=f(S["dr_kp"]), ki=f(S["dr_ki"]), p_limit_drive=f(S["dr_plim"], 2), p_limit_brake=f(S["dr_pbrk"], 2),
               i_max=f(S["dr_imax"], 2), i_regen_battery=f(S["dr_regen"], 2), min_erpm=f(S["dr_smin"], 1), kp_off=f(S["dr_kp0"]), p_limit_off=f(S["dr_pb0"], 2),
               thrust_per_amp_over_m=f(S["dr_kf"]), brake_gain_ratio=f(S["dr_kbr"]), wheel_inertia_over_m=f(S["dr_mw"]), friction_coulomb_over_m=f(S["dr_f0"]),
               friction_viscous_over_m=f(S["dr_f1"]), duty_V_per_erpm=DUTY_KE, duty_V_per_A=DUTY_R, v_nominal=V_NOM)
    model = dict(
        conditions=list(CONDS),
        geometry=dict(wheelbase=f(L), lf=f(lf), lr=f(lr), h_cg=f(S["h"]), mass=f(mass, 3), Iz=f(S["k2"] * mass, 5), Iz_over_m=f(S["k2"]),
                      tau_load_transfer=c["tau_lt"], aero_drag_over_m=f(c["cd"])),
        imu=dict(x_ahead_of_cg=f(S["x_i"]), y_left_of_cg=f(S["y_i"]), axis_yaw=f(S["eps"]), x_ahead_of_rear_axle=f(S["x_i"] + lr)),
        ackermann=dict(speed_to_erpm_gain=C.SPEED_TO_ERPM_GAIN, steering_angle_to_servo_gain=C.SERVO_GAIN, steering_angle_to_servo_offset=C.SERVO_OFFSET),
        erpm_per_mps=kerpm, steering=steer,
        tire=dict(type=c["tire"], v_eps=c["v_eps"], front_drive_coupling=f(S["gamma"]), **({"open_diff_a0": f(S["a0"])} if c.get("diff_open") else {}), conditions=tire),
        drivetrain=drv)
    # --- f1tenth-gym dynamics.yaml format, one block per condition (the gym model has linear tires: mu * C_S is the
    #     normalised cornering stiffness; mu is set to the mean peak friction of the two axles)
    gym = {}
    s0 = S["s0"] if not isinstance(S["s0"], list) else float(np.mean(S["s0"]))
    for cond in CONDS:
        t = tire[cond]; mu = 0.5 * (t["front"]["D"] + t["rear"]["D"])
        kr = kerpm[cond] / K_REF
        a_drive = (S["dr_kf"] * kr * S["dr_plim"] - S["dr_f0"] * kr) / (1.0 + S["dr_mw"] * kr * kr)   # motor-limited launch acceleration
        a_drive = min(a_drive, S["dr_ramp"] / kerpm[cond])                                # ... and the setpoint ramp of the speed loop
        s_lo = S["sg"] * (SERVO_MIN - s0) + S["sc3"] * (SERVO_MIN - s0) ** 3; s_hi = S["sg"] * (SERVO_MAX - s0) + S["sc3"] * (SERVO_MAX - s0) ** 3
        sv = S["sg"] * S["s_rate"] if c["steer_rate"] else 3.2
        v_free = 0.95 * V_NOM / DUTY_KE / kerpm[cond]; v_sw = (0.95 * V_NOM - DUTY_R * S["dr_plim"]) / DUTY_KE / kerpm[cond]
        gym[cond] = dict(mu=f(mu, 4), C_Sf=f(t["front"]["stiffness_BCD"] / mu, 4), C_Sr=f(t["rear"]["stiffness_BCD"] / mu, 4), lf=f(lf, 5), lr=f(lr, 5), h=f(S["h"], 4),
                         m=f(mass, 3), I=f(S["k2"] * mass, 5), s_min=f(s_lo, 4), s_max=f(s_hi, 4), sv_min=f(-sv, 3), sv_max=f(sv, 3), v_switch=f(v_sw, 2),
                         a_max=f(min(a_drive, mu * 9.81), 3), v_min=-5.0, v_max=f(v_free, 2), width=0.2032, length=0.58)
    # what the real car does with an Ackermann command of the stack (vesc.yaml gains) -> use this to correct the commands
    # if the plain f1tenth-gym model (block above) is kept: delta_real = a * delta_cmd + b, v_real = c * v_cmd
    cmdmap = dict(steer_scale=f(S["sg"] * C.SERVO_GAIN, 4), steer_offset_rad=f(S["sg"] * (C.SERVO_OFFSET - s0), 4),
                  speed_scale={cond: f(C.SPEED_TO_ERPM_GAIN / kerpm[cond], 4) for cond in CONDS},
                  note="delta_real = steer_scale * delta_cmd + steer_offset_rad ; v_wheel_real = speed_scale * v_cmd (steady state)")
    out = dict(
        meta=dict(car="SRX_R_1", dataset="Learning_based_io 2026-11-11 (real car, 40 runs)", created=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                  fit="multi-step rollout (1 s) of a dynamic single-track model, fit on run index 1, evaluated on run index >= 2",
                  conditions="unsuffixed / normal / slick are the dataset's run-name suffixes; each is a tire set (see tire_sets). "
                             "The sets differ in friction AND in ERPM-per-speed (wheel rolling radius).",
                  tire_sets=dict(source="stated by the user on 2026-11-12",
                                 unsuffixed="tires covered with paper tape to make them as slippery as possible (alias: taped)",
                                 normal="the tires with the best grip",
                                 slick="slippery, but more grip than the taped tires"),
                  units="SI; angles rad; servo in [0,1]; ERPM positive forward; forces per unit mass (m/s^2) inside the model",
                  mass_note="mass is not identifiable from motion; the value is an estimate from the motor current (see README). "
                            "The user confirmed on 2026-11-12 that the car weighs 4.8 kg."),
        f1tenth_gym=gym,
        f1tenth_gym_notes=[
            "same keys as stack_master/config/SIM/dynamics.yaml; one block per tire set",
            "the gym model has linear tires: mu * C_Sf and mu * C_Sr are the fitted small-slip stiffnesses, mu the mean peak friction; it cannot saturate",
            "h is the fitted effective load-transfer height, not the CG height",
            "m is the estimate from the motor current (not weighed); I = (Iz/m) * m",
            "s_min / s_max: wheel angle at the servo limits 0.101 / 0.719 that the stack can command",
            "sv_min / sv_max: the steering rate limit is not identified (not binding in the data); the real actuator is about 55 ms delay + 10 ms lag",
            "a_max = min(motor-limited launch acceleration, setpoint ramp of the speed loop, mu * g); v_switch and v_max are extrapolated from the back-EMF constant (no data above 7.7 m/s)",
            "apply ackermann_command_to_real to the commands: without it steering and speed are wrong by more than any tire parameter matters"],
        ackermann_command_to_real=cmdmap, model=model)
    if act:
        out["actuator_analysis"] = act
    if unc:
        out["uncertainty"] = unc
    if metrics:
        out["heldout_metrics"] = metrics
    return out


@torch.no_grad()
def check_numpy(m, params, n_win=6, H=150):
    """Run the numpy model over the same windows as the torch model (command mode) and report the largest difference."""
    runs = ["fast_normal_2", "spin_2", "launch_slick_2"]
    rs = RunSet(runs); w = rs.windows(runs, H, 100, 180)
    worst = {}
    for cond in CONDS:
        sel = torch.where(w["cond"] == CONDS.index(cond))[0][:n_win]
        if len(sel) == 0:
            continue
        b = rs.batch(w, sel)
        if "rid" in b:
            b["rid"] = torch.zeros_like(b["rid"])            # no per-run trim in the comparison
        keep = m.trim.detach().clone(); m.trim.zero_()
        out = m.rollout(b, "cmd"); m.trim.copy_(keep)
        n_hist = b["n_hist"]; car = SingleTrackModel(params, cond)
        for i in range(len(sel)):
            servo = b["servo"][i].numpy(); cmd = b["cmd"][i].numpy(); erpm = b["erpm"][i].numpy(); cur = b["cur"][i].numpy()
            # replay the history exactly like the torch rollout: steering filter + controller on the measured erpm
            s = car.init_state(servo=servo[0], erpm=erpm[0])
            s["sp"] = 0.0 if abs(cmd[0]) < 1.0 else erpm[0]; s["integ"] = 0.0
            s["cmd_buf"][:] = cmd[0]
            d = car.d
            for k in range(n_hist):
                sb = np.roll(s["servo_buf"], -1); sb[-1] = servo[k]; cb = np.roll(s["cmd_buf"], -1); cb[-1] = cmd[k]
                u = car._delayed(sb, car.tau_d, DT)
                st = (1.0 - np.exp(-DT / car.tau_s)) * (u - s["servo_f"])
                if car.s_rate is not None:
                    st = np.clip(st, -car.s_rate * DT, car.s_rate * DT)
                s["servo_f"] = s["servo_f"] + st; s["delta"] = car.steer_map(s["servo_f"])
                _, s["sp"], s["integ"] = car._pid(car._delayed(cb, d["delay"] + DT, DT), erpm[k], s["sp"], s["integ"], DT)
                s["servo_buf"], s["cmd_buf"] = sb, cb
            # integrator from the measured current, state from the measurement (as in the torch rollout)
            e0 = s["sp"] - erpm[n_hist]; sg0 = np.sign(erpm[n_hist] + 0.1 * s["sp"] + 1e-9)
            pm0 = np.clip(sg0 * d["kp"] * e0, -d["p_limit_brake"], d["p_limit_drive"])
            s["integ"] = float(np.clip(sg0 * (sg0 * cur[n_hist] - pm0), -d["i_max"], d["i_max"])) if abs(s["sp"]) >= d["min_erpm"] else 0.0
            s["vw"] = erpm[n_hist] / car.kerpm
            s = car.state_from_imu(s, float(b["vxm0"][i]), float(b["vym0"][i]), float(b["r0"][i])); s["a_lt"] = float(b["ax0"][i]); s["a_lat"] = float(b["ay0"][i])
            # the torch rollout uses the steering sequence of the full window: delta at n_hist comes from the filter state
            pred = []
            for k in range(n_hist, n_hist + H):
                pred.append(car.imu_velocity(s) + (s["r"], s["vw"]))
                s = car.step(s, (cmd[k], servo[k]), DT)
            pred = np.array(pred)
            ref = np.stack([out["vxm"][i, :H].numpy(), out["vym"][i, :H].numpy(), out["r"][i, :H].numpy(), out["vw"][i, :H].numpy()], 1)
            dmax = np.abs(pred - ref).max(0)
            worst[cond] = np.maximum(worst.get(cond, 0), dmax)
    return {k: dict(zip(["vx", "vy", "r", "vw"], [float(x) for x in v])) for k, v in worst.items()}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(C.OUT, "final", "pac_cmd.pt")
    m, d = F.load_model(path)
    act = json.load(open(os.path.join(C.OUT, "actuators.json"))) if os.path.exists(os.path.join(C.OUT, "actuators.json")) else None
    S = m.summary()
    # mass: effective mass from motor current vs acceleration (drive and brake slopes, EM thrust constant from the power
    # balance) minus the rotating inertia identified in the command-mode fit
    m_eff = float(np.mean([act["current_vs_accel"][c]["m_eff"] for c in CONDS])) if act else 5.3
    mass = m_eff / (1.0 + S["dr_mw"])
    act_small = None
    if act:
        act_small = dict(erpm_per_mps=act["erpm_per_mps"], electrical=act["electrical"],
                         mass_estimate=dict(m_eff_kg={c: act["current_vs_accel"][c]["m_eff"] for c in CONDS}, driveline_efficiency={c: act["current_vs_accel"][c]["eta"] for c in CONDS},
                                            m_eff_mean_kg=m_eff, rotating_inertia_fraction=S["dr_mw"], mass_kg=mass),
                         vesc_pid_open_loop=act["vesc_pid"], vesc_pid_boot_std=act.get("vesc_pid_boot_std"), steering_static=act["steering_static"])
    unc = json.load(open(os.path.join(C.OUT, "uncertainty.json"))) if os.path.exists(os.path.join(C.OUT, "uncertainty.json")) else None
    P = model_to_params(m, mass, act_small, unc)
    chk = check_numpy(m, P)
    P["meta"]["numpy_vs_torch_max_abs_diff_1p5s"] = chk
    print("numpy reference vs torch rollout, max |diff| over 1.5 s windows:", json.dumps(chk, indent=1))
    yaml.safe_dump(json.loads(json.dumps(P)), open(os.path.join(C.OUT, "vehicle_params.yaml"), "w"), sort_keys=False, default_flow_style=None, width=140)
    json.dump(P, open(os.path.join(C.OUT, "vehicle_params.json"), "w"), indent=1)
    print("wrote", os.path.join(C.OUT, "vehicle_params.yaml"))


if __name__ == "__main__":
    main()
