"""Export the 2026-11-23 model (steering + tires as before, drivetrain from the separate layer A2) with intervals and
randomization ranges: sysid/out/vehicle_params_v2.yaml (new file; vehicle_params.yaml is not touched).

    python sysid/export_v2.py --model <results>/layers/F_main/model.pt --results <results dir>

Same layout as vehicle_params.yaml (`model`, `f1tenth_gym`, ...; read by single_track_model.py), plus
`uncertainty_v2` (bootstrap per parameter), `latency` (A0) and `randomization` (explicit knobs; full file in the results).
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import export as E  # noqa: E402
import fit as F  # noqa: E402
from model import CONDS  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

MASS_WEIGHED = 4.8      # user, 2026-11-12


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=os.path.join(C.OUT, "vehicle_params_v2.yaml"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; this script only writes a new file")
    m, d = F.load_model(a.model)
    act = json.load(open(os.path.join(C.OUT, "actuators.json")))
    act_small = dict(erpm_per_mps=act["erpm_per_mps"], electrical=act["electrical"], vesc_pid_open_loop=act["vesc_pid"], steering_static=act["steering_static"])
    P = E.model_to_params(m, MASS_WEIGHED, act_small, None)
    P["meta"]["created"] = "2026-11-23"
    P["meta"]["version"] = "v2"
    P["meta"]["what_changed_vs_v1"] = (
        "steering, tires, chassis, IMU geometry: identical to v1 (the c2_do fit, reproduced bit for bit). Drivetrain: fitted as a separate layer "
        "(A2: VESC loop + wheel equation driven by the MEASURED tire reaction, loss on wheel speed and motor current) instead of on top of the tire "
        "model. Held-out wheel speed 0.038 vs 0.052 m/s (grip), current 2.3 vs 2.5 A; body vx 0.070 vs 0.060 m/s (grip), slip yaw rate 0.387 vs 0.360 "
        "rad/s (the v1 drivetrain partly absorbed tire-model error). mass = weighed 4.8 kg (v1: 4.801 from the current).")
    P["meta"]["mass_note"] = ("mass = 4.8 kg weighed by the user. NOTE: this drivetrain has wheel_inertia_over_m %.3f; with the motor-current m_eff of 5.3 kg "
                              "that would mean 4.2 kg. kf and mw trade off (only kf/(1+mw) = %.4f is well determined); see randomization.explicit."
                              "wheel_inertia_and_thrust." % (m.summary()["dr_mw"], m.summary()["dr_kf"] / (1 + m.summary()["dr_mw"])))
    P["meta"]["source_model"] = s2r_paths.portable(a.model)      # ${SIM2REAL_RESULTS}/... when inside it
    P["meta"]["results"] = s2r_paths.portable(a.results)
    chk = E.check_numpy(m, P)
    P["meta"]["numpy_vs_torch_max_abs_diff_1p5s"] = chk
    boot = json.load(open(os.path.join(a.results, "bootstrap.json")))
    rnd = yaml.safe_load(open(os.path.join(a.results, "randomization.yaml")))
    P["uncertainty_v2"] = dict(
        how=f"{boot['n_boot']} of {boot['n_files']} bootstrap refits (runs resampled within tire set x grip/slip; screened: {boot.get('require_run') or 'none'}); "
            "identified = bootstrap cv < 0.1 and local Fisher sd(log) < 0.3",
        parameters={k: dict(value=s["value"], boot_mean=s["boot_mean"], boot_sd=s["boot_std"], ci95=s["ci95"],
                            identified=rnd["parameters"][k]["identified"] if k in rnd["parameters"] else None) for k, s in boot["stats"].items()})
    lat = json.load(open(os.path.join(a.results, "latency.json")))
    P["latency"] = dict(
        steering_command_to_yaw_onset_ms=lat["b_servo_events"]["d_meas_ms"]["median"],
        steering_model_same_detector_ms=lat["b_servo_events"]["d_model_fit_ms"]["median"],
        drive_command_to_current_onset_ms=dict(instantaneous=lat["a_erpm_two_sample"]["d_inst_ms"]["median"], averaged=lat["a_erpm_two_sample"]["d_avg_ms"]["median"]),
        vesc_state_rate_hz=50, vesc_state_phase_after_command_ms=4.2,
        imu_offsets_header_ms=dict(livox_vs_microstrain=lat["c_imu"]["lvx_vs_ms_th"]["median"], vesc_imu_vs_microstrain=lat["c_imu"]["vimu_vs_ms_th"]["median"]),
        glim_header_minus_motion_ms=lat["d_glim"]["gt_th"]["median"], glim_bag_minus_motion_ms=lat["d_glim"]["gt_tb"]["median"])
    P["randomization"] = dict(file=os.path.join(s2r_paths.portable(a.results), "randomization.yaml"), explicit=rnd["explicit"], how_to_sample=rnd["how_to_sample"])
    yaml.safe_dump(json.loads(json.dumps(P)), open(a.out, "w"), sort_keys=False, default_flow_style=None, width=140)
    print("numpy vs torch:", json.dumps(chk)); print("wrote", a.out)


if __name__ == "__main__":
    main()
