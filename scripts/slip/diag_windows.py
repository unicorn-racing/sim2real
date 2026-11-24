"""Per-window traces of O3 (physx_tires) and the fitted numpy model on the same harness windows (2026-11-23, stream S4).

For each selected window (harness protocol, e.g. w2, runs donut_normal_2, spin_normal_2) both backends start from the same
measured state and get the same recorded commands, exactly as in `scripts/validate/run_validate.py`. Written per window:

* truth (IMU point, IMU axes) and the rear-axle state from GLIM / IMU (`windows.imu_to_rear`): x, y, yaw, vx, vy, r, vw;
* numpy model: rear-axle state, wheel angle, per-axle loads, slips (sx, sy), forces per unit mass, kx (open-diff), vw;
* O3 (with --isaac): rear-axle state, wheel angle (bicycle), per physics step: per-wheel Fz, Fx, Fy (wheel frame), hub
  ground velocity (vwx, vwy), wheel circumferential speed, steering joint angles, chassis roll / pitch.

    python scripts/slip/diag_windows.py --out OUT/diag.npz --runs donut_normal_2 [--isaac --device cuda:0 --tire-options ...]

numpy only (no --isaac) runs with any python that has numpy + pyyaml.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "validate"))

import numpy as np  # noqa: E402

import windows as W  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", default="w2")
    p.add_argument("--runs", default="donut_normal_2,spin_normal_2")
    p.add_argument("--max-windows", type=int, default=0)
    p.add_argument("--params", default=W.PARAMS_FILE)
    p.add_argument("--isaac", action="store_true", help="also run O3 (physx_tires)")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--suspension", default="real")
    p.add_argument("--chassis", default="dw")
    p.add_argument("--tire-options", default="")
    p.add_argument("--sim-options", default="", help="RacingSimCfg extra fields k=v (e.g. steer_actuator=fitted)")
    p.add_argument("--heading-legacy", action="store_true")
    if "--isaac" in sys.argv:
        from isaaclab.app import add_launcher_args
        add_launcher_args(p)
    return p.parse_args()


def kv(s):
    out = {}
    for item in filter(None, s.split(",")):
        k, v = item.split("=")
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def numpy_traces(params, ws, idx_all, dt):
    """Fitted model over the windows (one batch per tire set) with its internals."""
    from backends import NumpyBackend, model_out
    out = {}
    nb = NumpyBackend(params, dt=dt)
    H = int(round(ws.protocol.H_s / dt))
    for cond in sorted(set(ws.cond[idx_all].tolist())):
        idx = idx_all[ws.cond[idx_all] == cond]
        b = W.make_batch(ws, idx, params, dt)
        nb.reset(b)
        car = nb.car
        rec = {k: [] for k in ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta", "fzf", "fzr", "sxf", "syf", "sxr", "syr", "fyf", "fyr",
                               "fxf", "fxr", "kx", "a_lat", "a_lt")}

        def grab(s):
            o = model_out(car, s)
            for k in ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta"):
                rec[k].append(getattr(o, k))
            lf, lr, L, G = car.lf, car.lr, car.L, 9.80665
            fzf = np.maximum((G * lr - s["a_lt"] * car.h) / L, 0.05 * G); fzr = np.maximum((G * lf + s["a_lt"] * car.h) / L, 0.05 * G)
            kx = car.kx if car.a0 is None else car.kx / (1.0 + (s["a_lat"] / car.a0) ** 2)
            d = s["delta"]; cd, sd = np.cos(d), np.sin(d)
            vfy = s["vy"] + lf * s["r"]
            vwx_f = s["vx"] * cd + vfy * sd; vwy_f = -s["vx"] * sd + vfy * cd
            vw_f = car.gamma * s["vw"] + (1 - car.gamma) * vwx_f
            for ax, (vw, vwx, vwy, fz, B, C, D, E) in (("f", (vw_f, vwx_f, vwy_f, fzf, car.Bf, car.Cf, car.Df, car.Ef)),
                                                       ("r", (s["vw"], s["vx"], s["vy"] - lr * s["r"], fzr, car.Br, car.Cr, car.Dr, car.Er))):
                vn = np.sqrt(np.maximum(vw * vw, vwx * vwx) + car.v_eps ** 2)
                sx = kx * (vw - vwx) / vn; sy = -vwy / vn
                fx, fy = car._axle(vw, vwx, vwy, fz, B, C, D, E, kx)
                rec["sx" + ax].append(sx); rec["sy" + ax].append(sy); rec["fx" + ax].append(fx); rec["fy" + ax].append(fy)
            rec["fzf"].append(fzf); rec["fzr"].append(fzr); rec["kx"].append(kx * np.ones_like(fzf))
            rec["a_lat"].append(np.asarray(s["a_lat"]).copy()); rec["a_lt"].append(np.asarray(s["a_lt"]).copy())

        grab(nb.s)
        for k in range(H):
            nb.step(b.cmd_erpm[:, k], b.servo[:, k], dt)
            grab(nb.s)
        for k, v in rec.items():
            out.setdefault(k, np.full((len(idx_all), H + 1), np.nan))
            out[k][np.searchsorted(idx_all, idx)] = np.stack(v, axis=1)
    return out


def truth_traces(params, ws, idx_all, dt):
    cal = W.calib(params)
    p = ws.protocol
    dec = int(round(dt / W.DT200)); H = int(round(p.H_s / dt))
    out = {k: [] for k in ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta", "servo", "cmd", "ax", "ay", "cur", "t")}
    for i in idx_all:
        a = W.load_run(str(ws.run[i]), dec, cal["kerpm"])
        k = int(ws.start[i]) * int(round(p.grid_dt / dt))
        sl = slice(k, k + H + 1)
        x, y, psi, vx, vy = W.imu_to_rear(cal, a["px"][sl], a["py"][sl], a["yaw"][sl], a["vxm"][sl], a["vym"][sl], a["r"][sl])
        dl = W.steer_series(cal, a["servo"], dt)[sl]
        for kk, v in (("x", x), ("y", y), ("yaw", np.unwrap(psi)), ("vx", vx), ("vy", vy), ("r", a["r"][sl]), ("vw", a["vw_meas"][sl]),
                      ("delta", dl), ("servo", a["servo"][sl]), ("cmd", a["cmd"][sl]), ("ax", a["ax"][sl]), ("ay", a["ay"][sl]),
                      ("cur", a["cur"][sl]), ("t", a["t"][sl])):
            out[kk].append(v)
    return {k: np.array(v) for k, v in out.items()}


def o3_traces(args, params, ws, idx_all, finish):
    """O3 over the windows, physics-step traces (dt 5 ms)."""
    from isaaclab.app import launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    res = {}
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        import torch
        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from backend_o3 import O3Backend
        cfg = RacingSimCfg(map_yaml="", sensors=(), num_envs=args.num_envs, dynamics="physx", suspension=args.suspension,
                           chassis=args.chassis, tire_model="pacejka", tire_options=kv(args.tire_options), **kv(args.sim_options))
        rs = RacingSim(cfg, sim)
        sim.reset()
        rs.start()
        bk = O3Backend(rs, params, args.num_envs, suspension=args.suspension)
        res["info"] = bk.info()
        dt = rs.dt
        H = int(round(ws.protocol.H_s / dt))
        keys = ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta")
        wkeys = ("fz", "fx", "fy", "vwx", "vwy", "vwi")
        f = lambda t: t.detach().cpu().numpy().astype(np.float64)
        chunks = []
        for cond in sorted(set(ws.cond[idx_all].tolist())):
            ic = idx_all[ws.cond[idx_all] == cond]
            chunks += [ic[c0:c0 + args.num_envs] for c0 in range(0, len(ic), args.num_envs)]
        for idx in chunks:
            b = W.make_batch(ws, idx, params, dt)
            n = len(idx)
            rec = {k: [] for k in keys + wkeys + ("steer_l", "steer_r", "steer_cmd", "roll", "pitch")}

            def grab(o):
                for k in keys:
                    rec[k].append(getattr(o, k))
                last = rs.tires.tf.last
                for k in wkeys:
                    rec[k].append(f(last[k])[:n] if k in last else np.full((n, 4), np.nan))
                jp = f(rs.robot.data.joint_pos.torch if hasattr(rs.robot.data.joint_pos, "torch") else rs.robot.data.joint_pos)
                rec["steer_l"].append(jp[:n, bk.steer_ids[0]]); rec["steer_r"].append(jp[:n, bk.steer_ids[1]])
                rec["steer_cmd"].append(f(rs._cmd_steer)[:n])
                ro, pi, _ = rs.attitude()
                rec["roll"].append(f(ro)[:n]); rec["pitch"].append(f(pi)[:n])

            o = bk.reset(b)
            grab(o)
            for k in range(H):
                o = bk.step(b.cmd_erpm[:, k], b.servo[:, k], dt)
                grab(o)
            for k, v in rec.items():
                arr = np.stack(v, axis=1)
                res.setdefault(k, np.full((len(idx_all),) + arr.shape[1:], np.nan))
                res[k][np.searchsorted(idx_all, idx)] = arr
        finish(res)          # inside the app context (leaving it closes the app and ends the process)
        os._exit(0)


def main():
    args = parse()
    if args.heading_legacy:
        W.HEADING_SIGN = 1.0
    W.set_prep()
    params = W.load_params(args.params)
    cal = W.calib(params)
    p = W.PROTOCOLS[args.protocol]
    ws = W.build_windows(p, cal["kerpm"], [r for r in args.runs.split(",") if r], 1, args.max_windows)
    idx = np.arange(len(ws))
    out = dict(run=ws.run, start=ws.start, cond=ws.cond, kind=ws.kind, spin=ws.spin, t0=ws.t0)
    tr = truth_traces(params, ws, idx, 0.005)
    out.update({f"real_{k}": v for k, v in tr.items()})
    nm = numpy_traces(params, ws, idx, 0.005)
    out.update({f"np_{k}": v for k, v in nm.items()})
    def finish(o3=None):
        if o3 is not None:
            info = o3.pop("info")
            out.update({f"o3_{k}": v for k, v in o3.items()})
            out["o3_info"] = np.array(repr(info))
        np.savez_compressed(args.out, **out)
        print(f"wrote {args.out}: {len(ws)} windows", flush=True)

    if args.isaac:
        o3_traces(args, params, ws, idx, finish)
    else:
        finish()


if __name__ == "__main__":
    main()
