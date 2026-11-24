"""Straight-line check of the per-episode steering zero offset (``RacingSimCfg.steer_zero_std_deg``).

Many cars on flat ground (no map) get a zero steering command at a constant speed. Each car draws
its own zero offset at the reset, so each drives a circle; its steady yaw rate is compared with the
kinematic one, ``v * tan(offset_total) / L``. Expect a straight line through 0; its slope is below 1
where the car itself is not kinematic (the single_track model understeers at speed: the json has
the model's linear-tire prediction; the physx steering joints yield a little to the tire load, the
json has the wheel angle reached). ``offset_total`` is the drawn offset plus, in
``single_track`` mode, the bias of the command conversion: the servo command for a zero angle
minus the model's servo zero, times the model's gain (``--conversion car``: 0.41 against 0.4394,
2.46 deg right; ``identified``: 0). ``L`` is 0.344 m for ``physx`` (the USD) and the model's
0.33 m for ``single_track``. The expected value is computed here from the parameter file, not
from the simulator code.

The script fits the measured steady yaw rate against the expected one over the cars and writes a
json. ``--plot`` draws one figure from several of those files without starting the simulator.
``--driver`` checks the single_track side alone (numpy model, no simulator): zero offsets leave the
driver as it was bit for bit, and an offset moves the settled wheel angle by exactly itself.
``--f110-digest`` condenses ``f110_demo.py --trace ...`` console logs into one json (sha256 of the
trace lines to compare runs, the time the ego car first comes back to its start, the summary).

    python scripts/check_steer_zero.py --dynamics physx --out physx.json
    python scripts/check_steer_zero.py --dynamics single_track --conversion car --out st_car.json
    python scripts/check_steer_zero.py --plot physx.json st_car.json --png straight_line.png
    python scripts/check_steer_zero.py --driver [--json driver.json]
    python scripts/check_steer_zero.py --f110-digest digest.json run_a.log run_b.log ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _fit(x, y) -> dict:
    """Least squares ``y = slope * x + intercept`` and the residuals."""
    import numpy as np

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    d = y - x
    if np.ptp(x) == 0.0:                 # e.g. --std-deg 0: every car expects the same value, nothing to fit
        nan = float("nan")
        return {
            "slope": nan, "intercept": nan, "slope_through_origin": nan, "r2": nan, "resid_rms_after_fit": nan,
            "rms_measured_minus_expected": float(np.sqrt(np.mean(d ** 2))),
            "mean_measured_minus_expected": float(np.mean(d)),
            "max_abs_measured_minus_expected": float(np.max(np.abs(d))), "std_expected": 0.0,
        }
    slope, intercept = np.polyfit(x, y, 1)
    res = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "slope": float(slope), "intercept": float(intercept),
        "slope_through_origin": float(np.dot(x, y) / np.dot(x, x)),
        "r2": 1.0 - float(np.sum(res ** 2)) / ss_tot if ss_tot > 0 else float("nan"),
        "resid_rms_after_fit": float(np.sqrt(np.mean(res ** 2))),
        "rms_measured_minus_expected": float(np.sqrt(np.mean(d ** 2))),
        "mean_measured_minus_expected": float(np.mean(d)),
        "max_abs_measured_minus_expected": float(np.max(np.abs(d))),
        "std_expected": float(np.std(x)),
    }


# ---------------------------------------------------------------------------------------------- plot
def plot(paths: list[str], png: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    surface, ink, ink2, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"
    runs = [json.load(open(p)) for p in paths]
    fig, axes = plt.subplots(2, len(runs), figsize=(4.6 * len(runs), 7.4), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.6]}, facecolor=surface)
    for k, r in enumerate(runs):
        e = np.asarray(r["yaw_rate_expected"])
        m = np.asarray(r["yaw_rate_measured"])
        f = r["fit"]
        ax = axes[0, k]
        lo, hi = float(min(e.min(), m.min())), float(max(e.max(), m.max()))
        pad = 0.08 * (hi - lo)
        xs = np.array([lo - pad, hi + pad])
        ax.plot(xs, xs, color=muted, lw=1.2, ls=(0, (4, 3)), label="measured = expected", zorder=1)
        ax.plot(xs, f["slope"] * xs + f["intercept"], color=orange, lw=2, label=f"fit: slope {f['slope']:.3f}", zorder=2)
        ax.scatter(e, m, s=34, color=blue, edgecolor=surface, linewidth=1.2, label=f"{r['num_envs']} cars", zorder=3)
        name = r["dynamics"] + (f", --conversion {r['conversion']}" if r["dynamics"] == "single_track" else "")
        ax.set_title(name, color=ink, fontsize=11, loc="left")
        wa = r["fit_measured_wheel_angle_vs_offset_total"]
        lt = r.get("linear_tire_understeer")
        ax.text(0.02, 0.98,
                f"L = {r['wheelbase_m']:.3f} m, bias {r['bias_deg']:+.2f} deg, v = {np.mean(r['v_mps']):.2f} m/s\n"
                f"slope {f['slope']:.3f}, intercept {f['intercept'] * 1e3:+.2f} mrad/s\n"
                f"rms(measured - expected) {f['rms_measured_minus_expected'] * 1e3:.1f} mrad/s\n"
                f"rms after fit {f['resid_rms_after_fit'] * 1e3:.2f} mrad/s, R$^2$ {f['r2']:.5f}\n"
                f"wheel angle reached / target: slope {wa['slope']:.3f}"
                + (f"\nmodel's tires, linearised, predict slope {lt['predicted_slope']:.3f}" if lt else ""),
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=ink2, zorder=4,
                bbox={"facecolor": surface, "edgecolor": "none", "alpha": 0.9, "pad": 2.0})
        ax.set_xlabel("expected  v tan(offset_total) / L  [rad/s]", color=ink2, fontsize=9)
        ax.set_ylabel("measured steady yaw rate [rad/s]", color=ink2, fontsize=9)
        ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=ink2)
        ax2 = axes[1, k]
        off = np.asarray(r["offset_deg"])
        ax2.axhline(0.0, color=muted, lw=1.0)
        ax2.scatter(off, (m - e) * 1e3, s=30, color=blue, edgecolor=surface, linewidth=1.2, zorder=3)
        ax2.set_xlabel("drawn offset [deg, + = left]", color=ink2, fontsize=9)
        ax2.set_ylabel("measured - expected [mrad/s]", color=ink2, fontsize=9)
        for a in (ax, ax2):
            a.set_facecolor(surface)
            a.grid(True, color=grid, lw=0.8)
            a.set_axisbelow(True)
            a.tick_params(colors=muted, labelsize=8, labelcolor=ink2)
            for s in a.spines.values():
                s.set_color("#c3c2b7")
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
    r0 = runs[0]
    fig.suptitle(
        f"Steering zero offset, straight-line check: zero steering command, {r0['speed_cmd']:g} m/s\n"
        f"{r0['num_envs']} cars, offsets ~ N({r0['mean_deg']:g}, {r0['std_deg']:g} deg) clipped at 3 std, seed {r0['seed']}",
        color=ink, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(png, dpi=130, facecolor=surface)
    print(f"[check_steer_zero] wrote {png}")


# ---------------------------------------------------------------------------------------------- driver
def driver_checks() -> dict:
    """The per-car steering zero of ``SingleTrackDriver`` on the numpy model alone."""
    import numpy as np
    import torch
    import yaml

    from unicorn_sim.sim.single_track import DEFAULT_PARAMS_FILE, SingleTrackDriver

    with open(DEFAULT_PARAMS_FILE) as f:
        params = yaml.safe_load(f)
    dt = 0.005

    def make(conv: str, n: int) -> SingleTrackDriver:
        return SingleTrackDriver(n, "cpu", dict(params, _tire="normal", _conversion=conv), dt=dt)

    def drive(d: SingleTrackDriver, offsets, steer: float, speed: float, steps: int = 400) -> SingleTrackDriver:
        n = len(offsets)
        d.reset(torch.arange(n), torch.zeros(n, 3), steer_zero_offset=np.asarray(offsets, dtype=np.float64))
        for _ in range(steps):
            d.step(torch.full((n,), speed), torch.full((n,), steer), dt)
        return d

    out: dict = {}
    # 1. Zero offsets: the same states as the driver before the option, whose reset filled the state
    #    from init_state at the pose and whose step called the model with its scalar zero.
    poses = torch.tensor([[1.0, 2.0, 0.3], [0.0, 0.0, 0.0], [-1.0, 0.5, -2.0]])
    for conv in ("car", "identified"):
        new, ref = make(conv, 3), make(conv, 3)
        m, s = ref.model, ref.state

        def ref_reset(ids, pose):
            p = pose.numpy().astype(np.float64)
            fresh = m.init_state(n=len(ids), x=0.0, y=0.0, yaw=0.0)
            fresh["x"] = p[:, 0] + ref.lr * np.cos(p[:, 2])
            fresh["y"] = p[:, 1] + ref.lr * np.sin(p[:, 2])
            fresh["yaw"] = p[:, 2].copy()
            for key, value in fresh.items():
                if key != "t":
                    if value.ndim == 1:
                        s[key][ids] = value
                    else:
                        s[key][:, ids] = value

        new.reset(torch.arange(3), poses, steer_zero_offset=np.zeros(3))
        ref_reset(np.arange(3), poses)
        for k in range(600):
            v = torch.full((3,), 3.0)
            delta = torch.as_tensor(0.2 * np.sin(0.01 * k + np.arange(3)), dtype=torch.float32)
            new.step(v, delta, dt)
            s = m.step(s, m.from_ackermann(v.numpy().astype(np.float64), delta.numpy().astype(np.float64)), dt)
            if k == 300:
                new.reset(torch.tensor([1]), poses[1:2], steer_zero_offset=np.zeros(1))
                ref_reset(np.array([1]), poses[1:2])
        same = all(np.array_equal(new.state[key], s[key]) for key in s)
        out[f"zero_offset_bit_identical_{conv}"] = bool(same)
    # 2. Settled wheel angle at a zero command = conversion bias + offset (also the model zero is restored).
    m = make("car", 1).model
    bias = m.sg * (0.41 - m.s0)
    offs = np.radians([-1.2, -0.4, 0.0, 0.3, 1.2])
    out["car_conversion_bias_deg"] = math.degrees(bias)
    for conv, b in (("car", bias), ("identified", 0.0)):
        d = drive(make(conv, len(offs)), offs, 0.0, 3.0)
        out[f"max_abs_wheel_angle_error_rad_{conv}"] = float(np.abs(d.state["delta"] - (b + offs)).max())
        out[f"model_zero_restored_after_step_{conv}"] = bool(isinstance(d.model.s0, float) and d.model.s0 == m.s0)
    # 3. A partial reset keeps the other cars' zeros; a reset car starts straight at its own zero.
    d = make("identified", 4)
    d.reset(torch.arange(4), torch.zeros(4, 3), steer_zero_offset=np.radians([0.1, 0.2, 0.3, 0.4]))
    before = d.servo_zero.copy()
    d.reset(torch.tensor([2]), torch.zeros(1, 3), steer_zero_offset=np.radians([-0.5]))
    out["partial_reset_keeps_others"] = bool(np.array_equal(d.servo_zero[[0, 1, 3]], before[[0, 1, 3]]))
    out["reset_car_straight_at_own_zero"] = bool(
        d.state["delta"][2] == 0.0 and d.state["servo_f"][2] == d.servo_zero[2]
        and np.all(d.state["servo_buf"][:, 2] == d.servo_zero[2])
    )
    # 4. A steering command adds to the offset (identified conversion: angle = command + offset).
    offs3 = np.radians([-1.0, 0.0, 1.0])
    d = drive(make("identified", 3), offs3, 0.1, 1.0)
    cmd = float(np.float32(0.1))                       # the command reaches the model as float32
    out["max_abs_error_steered_rad"] = float(np.abs(d.state["delta"] - (cmd + offs3)).max())
    # 5. The servo limits act on the command, so at full lock the wheel angle is the limit angle + offset.
    d = drive(make("identified", 3), offs3, -0.6, 1.0)
    lim = m.sg * (m.servo_min - m.s0)
    out["full_lock_deg"] = np.round(np.degrees(d.state["delta"]), 4).tolist()
    out["full_lock_expected_deg"] = np.round(np.degrees(lim + offs3), 4).tolist()
    out["max_abs_error_full_lock_rad"] = float(np.abs(d.state["delta"] - (lim + offs3)).max())
    ok = (out["zero_offset_bit_identical_car"] and out["zero_offset_bit_identical_identified"]
          and out["partial_reset_keeps_others"] and out["reset_car_straight_at_own_zero"]
          and out["model_zero_restored_after_step_car"] and out["model_zero_restored_after_step_identified"]
          and max(out[k] for k in out if k.startswith("max_abs")) < 1e-9)
    out["all_ok"] = bool(ok)
    return out


# ---------------------------------------------------------------------------------------------- f110 logs
def f110_digest(logs: list[str], start_radius: float = 1.0) -> dict:
    """Per ``f110_demo.py`` log: hash of the ``[trace]`` / ``[f110] t=`` lines, ego return time, summary."""
    import hashlib
    import re

    pat = re.compile(r"^\[trace\] t=\s*([-\d.]+) pose=\(\s*([-\d.]+),\s*([-\d.]+),")
    out = {}
    for path in logs:
        lines = open(path).read().splitlines()
        trace = [ln for ln in lines if ln.startswith("[trace]") or ln.startswith("[f110] t=")]
        rows = [tuple(float(g) for g in m.groups()) for m in map(pat.match, lines) if m]
        summary = next((json.loads(ln[len("[f110] "):]) for ln in reversed(lines) if ln.startswith("[f110] {")), None)
        back = None
        if rows:
            x0, y0 = rows[0][1], rows[0][2]
            left = False
            for t, x, y in rows:
                d = math.hypot(x - x0, y - y0)
                left = left or d > start_radius
                if left and d < start_radius:
                    back = t
                    break
        out[os.path.splitext(os.path.basename(path))[0]] = {
            "trace_lines": sum(ln.startswith("[trace]") for ln in trace),
            "trace_sha256": hashlib.sha256("\n".join(trace).encode()).hexdigest(),
            "first_return_to_start_s": back,
            "note": "first trace sample (every 0.1 s) back within start_radius of the start after leaving it",
            "summary": summary,
        }
    return out


if "--f110-digest" in sys.argv:
    p = argparse.ArgumentParser()
    p.add_argument("--f110-digest", required=True, metavar="OUT_JSON")
    p.add_argument("logs", nargs="+")
    a = p.parse_args()
    with open(a.f110_digest, "w") as f:
        json.dump(f110_digest(a.logs), f, indent=1)
    print(f"[check_steer_zero] wrote {a.f110_digest}")
    sys.exit(0)

if "--plot" in sys.argv:
    p = argparse.ArgumentParser()
    p.add_argument("--plot", nargs="+", required=True, help="json files written by this script")
    p.add_argument("--png", required=True)
    a = p.parse_args()
    plot(a.plot, a.png)
    sys.exit(0)

if "--driver" in sys.argv:
    p = argparse.ArgumentParser()
    p.add_argument("--driver", action="store_true")
    p.add_argument("--json", default="", help="also write the results here")
    a = p.parse_args()
    res = driver_checks()
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(0 if res["all_ok"] else 1)

# ---------------------------------------------------------------------------------------------- run
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dynamics", default="physx", choices=["physx", "single_track"])
parser.add_argument("--tire", default="normal", help="single_track: tire set")
parser.add_argument("--conversion", default="car", help="single_track: car, identified or 'a,b,c'")
parser.add_argument("--vehicle-params", default="", help="single_track: parameter yaml (default sysid/out/vehicle_params.yaml)")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--std-deg", type=float, default=0.4, help="steer_zero_std_deg")
parser.add_argument("--mean-deg", type=float, default=0.0, help="steer_zero_mean_deg")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--speed", type=float, default=3.0, help="speed command [m/s]")
parser.add_argument("--seconds", type=float, default=8.0, help="simulated time [s]")
parser.add_argument("--settle", type=float, default=3.0, help="the steady window starts here [s]")
parser.add_argument("--out", required=True, help="json to write")
add_launcher_args(parser)
args = parser.parse_args()
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from unicorn_sim.sim.f110_env import F110IsaacEnv  # noqa: E402
from unicorn_sim.sim.single_track import DEFAULT_PARAMS_FILE  # noqa: E402
from unicorn_sim.vehicles import UNICORN_5 as car  # noqa: E402


def _bias_and_wheelbase(params: dict | None) -> tuple[float, float]:
    """Wheel angle at a zero steering command without any offset [rad], and the wheelbase [m]."""
    if params is None:
        return 0.0, car.WHEELBASE
    m = params["model"]
    st = m["steering"]
    s0 = st["servo_zero"] if not isinstance(st["servo_zero"], dict) else st["servo_zero"][args.tire]
    if args.conversion == "car":
        offset = m["ackermann"]["steering_angle_to_servo_offset"]
    elif args.conversion == "identified":
        offset = s0
    else:
        offset = float(args.conversion.split(",")[2])
    servo = min(max(offset, st.get("servo_min", 0.0)), st.get("servo_max", 1.0))
    return st["gain"] * (servo - s0), m["geometry"]["wheelbase"]


def _linear_tire_understeer(params: dict | None, condition: str | None) -> tuple[float, float] | None:
    """Understeer gradient of the single-track model with its tires linearised [rad per m/s^2],
    and the speed ``v_eps`` [m/s] of its slip normalisation.

    Axle cornering stiffness per unit mass = static load per unit mass * ``stiffness_BCD``; with
    loads g*lr/L and g*lf/L the gradient reduces to K = (1/BCD_front - 1/BCD_rear) / g. The model's
    lateral slip is v_y / sqrt(v^2 + v_eps^2), not v_y / v, which lowers the stiffness by
    v / sqrt(v^2 + v_eps^2). The steady yaw rate is then v * delta / (L + K v sqrt(v^2 + v_eps^2))
    instead of the kinematic v * delta / L.
    """
    if params is None:
        return None
    tire = params["model"]["tire"]
    tc = tire["conditions"][condition]
    k = (1.0 / tc["front"]["stiffness_BCD"] - 1.0 / tc["rear"]["stiffness_BCD"]) / 9.80665
    return k, float(tire.get("v_eps", 0.0))


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    params = None
    extra = {}
    if args.dynamics == "single_track":
        with open(args.vehicle_params or DEFAULT_PARAMS_FILE) as f:
            params = yaml.safe_load(f)
        extra["single_track_params"] = dict(params, _tire=args.tire, _conversion=args.conversion)
    bias, wheelbase = _bias_and_wheelbase(params)
    wall0 = time.perf_counter()
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        env = F110IsaacEnv(sim, "", num_agents=args.num_envs, timestep=0.01, sensors=(), dynamics=args.dynamics,
                           seed=args.seed, steer_zero_std_deg=args.std_deg, steer_zero_mean_deg=args.mean_deg, **extra)
        sim.reset()
        obs, _, _, info = env.reset()
        # the tire set's key in the parameter file ("taped" -> "unsuffixed"), as the driver resolved it
        condition = env.sim._single_track.condition if params else None
        k_us = _linear_tire_understeer(params, condition)
        offset_deg = np.asarray(info["steer_zero_offset_deg"], dtype=np.float64)
        attr_deg = np.degrees(env.sim.steer_zero_offset.cpu().numpy().astype(np.float64))
        n_steps = int(round(args.seconds / env.timestep))
        action = np.tile(np.array([[0.0, args.speed]], dtype=np.float32), (args.num_envs, 1))
        t, yaw, vx, wz, steer = [], [], [], [], []
        info_same = True
        for _ in range(n_steps):
            obs, _, _, info = env.step(action)
            info_same &= bool(np.array_equal(info["steer_zero_offset_deg"], offset_deg))
            t.append(env.current_time)
            yaw.append(obs["poses_theta"].astype(np.float64))
            vx.append(obs["linear_vels_x"].astype(np.float64))
            wz.append(obs["ang_vels_z"].astype(np.float64))
            steer.append(env.sim.steer_angle().cpu().numpy().astype(np.float64))
        t = np.asarray(t)
        yaw = np.unwrap(np.asarray(yaw), axis=0)
        vx, wz, steer = np.asarray(vx), np.asarray(wz), np.asarray(steer)

        w = t >= args.settle
        tw = t[w]
        r_meas = np.array([np.polyfit(tw, yaw[w, i], 1)[0] for i in range(args.num_envs)])
        half = len(tw) // 2
        r_first = np.array([np.polyfit(tw[:half], yaw[w, i][:half], 1)[0] for i in range(args.num_envs)])
        r_second = np.array([np.polyfit(tw[half:], yaw[w, i][half:], 1)[0] for i in range(args.num_envs)])
        v = vx[w].mean(axis=0)
        delta_meas = steer[w].mean(axis=0)
        total = np.radians(offset_deg) + bias
        r_exp = v * np.tan(total) / wheelbase
        r_kin_meas_angle = v * np.tan(delta_meas) / wheelbase
        dev = offset_deg - args.mean_deg
        order = np.argsort(offset_deg)
        show = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
        every = max(1, int(round(0.05 / env.timestep)))
        out = {
            "command": "python " + " ".join([os.path.relpath(__file__, os.getcwd())] + sys.argv[1:]),
            "dynamics": args.dynamics, "tire": args.tire if params else None, "conversion": args.conversion if params else None,
            "num_envs": args.num_envs, "std_deg": args.std_deg, "mean_deg": args.mean_deg, "seed": args.seed,
            "speed_cmd": args.speed, "seconds": args.seconds, "settle_s": args.settle, "device": args.device,
            "wheelbase_m": wheelbase, "bias_deg": math.degrees(bias),
            "checks": {
                "info_equals_attribute": bool(np.allclose(offset_deg, attr_deg, atol=1e-5)),
                "info_constant_over_episode": info_same,
                "all_within_3_std": bool(np.all(np.abs(dev) <= 3.0 * args.std_deg + 1e-9)),
                "drawn_mean_deg": float(offset_deg.mean()), "drawn_std_deg": float(offset_deg.std(ddof=1)),
                "drawn_min_deg": float(offset_deg.min()), "drawn_max_deg": float(offset_deg.max()),
                "max_abs_yaw_rate_change_first_vs_second_half": float(np.max(np.abs(r_second - r_first))),
            },
            "fit": _fit(r_exp, r_meas),
            "linear_tire_understeer": None if k_us is None else {
                "K_rad_per_mps2": k_us[0], "v_eps_mps": k_us[1],
                "predicted_slope": float(np.mean(wheelbase / (wheelbase + k_us[0] * v * np.sqrt(v ** 2 + k_us[1] ** 2)))),
                "predicted_slope_without_v_eps": float(np.mean(wheelbase / (wheelbase + k_us[0] * v ** 2))),
                "note": "slope of measured vs kinematic yaw rate that the model's tires predict when linearised: "
                        "L / (L + K v sqrt(v^2 + v_eps^2)); without the slip normalisation L / (L + K v^2)",
            },
            "fit_measured_wheel_angle_vs_offset_total": _fit(total, delta_meas),
            "fit_yaw_rate_vs_kinematic_from_measured_wheel_angle": _fit(r_kin_meas_angle, r_meas),
            "offset_deg": offset_deg.tolist(), "offset_total_deg": np.degrees(total).tolist(),
            "v_mps": v.tolist(), "wheel_angle_measured_deg": np.degrees(delta_meas).tolist(),
            "yaw_rate_measured": r_meas.tolist(), "yaw_rate_expected": r_exp.tolist(),
            "yaw_rate_mean_wz": wz[w].mean(axis=0).tolist(),
            "series": {"env_ids": show, "t": t[::every].round(3).tolist(),
                       "wz": [wz[::every, i].round(5).tolist() for i in show],
                       "vx": [vx[::every, i].round(4).tolist() for i in show]},
            "wall_seconds": time.perf_counter() - wall0,
        }
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        fit = out["fit"]
        print(f"[check_steer_zero] {args.dynamics} conversion={out['conversion']} L={wheelbase} bias={math.degrees(bias):+.3f} deg "
              f"v={v.mean():.3f} m/s: slope {fit['slope']:.4f} intercept {fit['intercept']:+.5f} rad/s "
              f"rms(meas-exp) {fit['rms_measured_minus_expected']:.5f} rad/s, rms after fit {fit['resid_rms_after_fit']:.5f}, "
              f"R2 {fit['r2']:.5f}; checks {out['checks']}", flush=True)
        print(f"[check_steer_zero] wrote {args.out}", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
