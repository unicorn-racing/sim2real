"""Steering step / sine response of the physx car (O3 or PhysX friction), with or without the fitted servo (2026-11-23, S4).

Cars (one scene, `--num-envs` = len(SPEEDS) x len(TESTS)) drive straight at a speed for 2 s, then the bicycle steering
command steps (or follows a sine); the bicycle angle of the two steering joints (atan(2 tl tr / (tl + tr))) is recorded
every physics step, with the command and the fitted servo's response to the same command (numpy reference). Also
written: the static per-wheel loads, the car's mass, CG and yaw inertia (O3 adapter info).

    python scripts/slip/probe_steer.py --out OUT/probe.npz [--tire-model pacejka] [--steer-actuator fitted --steer-options k=v]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

SPEEDS = (0.0, 2.0, 4.0)
TESTS = (("step", 0.1), ("step", 0.3), ("step", -0.3), ("sine2", 0.2), ("sine4", 0.2))
T_PRE, T_TEST = 2.0, 1.0


def kv(text):
    out = {}
    for item in filter(None, text.split(",")):
        k, v = item.split("=")
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def command(kind, amp, t):
    if kind == "step":
        return np.where(t >= 0.0, amp, 0.0)
    f = float(kind[4:])
    return np.where(t >= 0.0, amp * np.sin(2 * math.pi * f * np.clip(t, 0, None)), 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--tire-model", default="pacejka")
    p.add_argument("--tire-options", default="")
    p.add_argument("--steer-actuator", default="")
    p.add_argument("--steer-options", default="")
    p.add_argument("--suspension", default="real")
    p.add_argument("--vehicle-overrides", default="", help="make_cfg kwargs k=v (e.g. steering_stiffness=4000)")
    from isaaclab.app import add_launcher_args
    add_launcher_args(p)
    args = p.parse_args()
    from isaaclab.app import launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    cases = [(v, k, a) for v in SPEEDS for (k, a) in TESTS]
    n = len(cases)
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        import torch
        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from unicorn_sim.sim.steer_actuator import SteerActuator, fitted_servo
        extra = dict(steer_actuator=args.steer_actuator, steer_actuator_options=kv(args.steer_options)) if args.steer_actuator else {}
        cfg = RacingSimCfg(map_yaml="", sensors=(), num_envs=n, dynamics="physx", suspension=args.suspension, tire_model=args.tire_model,
                           tire_options=kv(args.tire_options), vehicle_cfg_overrides=kv(args.vehicle_overrides), spawn_spacing=10.0, **extra)
        rs = RacingSim(cfg, sim)
        sim.reset()
        rs.start()
        dt = rs.dt
        poses = torch.zeros(n, 3, device=rs.device)
        poses[:, 0] = torch.arange(n, device=rs.device, dtype=torch.float32) * 10.0
        rs.reset(poses)
        f = lambda t: (t.torch if hasattr(t, "torch") else t).detach().cpu().numpy().astype(np.float64)
        speed = torch.tensor([c[0] for c in cases], device=rs.device)
        npre = int(round(T_PRE / dt)); ntest = int(round(T_TEST / dt))
        t = (np.arange(-npre, ntest) + 1) * dt
        cmds = np.stack([command(k, a, t) for (_, k, a) in cases], axis=1)       # (T, n)
        rec = dict(delta=[], cmd=[], vx=[], r=[], fz=[])
        for i in range(npre + ntest):
            rs.set_command(speed, torch.as_tensor(cmds[i], dtype=torch.float32, device=rs.device))
            rs.step()
            jp = f(rs.robot.data.joint_pos)[:, rs._steer_ids]
            tl, tr = np.tan(jp[:, 0]), np.tan(jp[:, 1])
            den = tl + tr
            rec["delta"].append(np.arctan(np.where(np.abs(den) > 1e-9, 2 * tl * tr / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)))
            rec["cmd"].append(cmds[i])
            vx, _, r = rs.twist()
            rec["vx"].append(f(vx)); rec["r"].append(f(r))
            if rs.tires is not None:
                rec["fz"].append(f(rs.tires.last_fz))
        out = {k: np.array(v) for k, v in rec.items() if v}
        # the fitted servo's response to the same commands (reference)
        fit = fitted_servo()
        ref = SteerActuator(n, "cpu", dt, fit["delay"], fit["lag"], fit["rate"])
        ref.reset()
        out["fitted"] = np.array([ref.step(torch.as_tensor(c, dtype=torch.float32)).numpy() for c in cmds])
        out["t"] = t
        out["speed"] = np.array([c[0] for c in cases]); out["kind"] = np.array([c[1] for c in cases]); out["amp"] = np.array([c[2] for c in cases])
        info = dict(args=vars(args), fitted=fit)
        if rs.tires is not None:
            info.update({k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in rs.tires.info.items()})
            d = rs.robot.data
            pos = f(d.body_com_pos_w)[0]; m = f(d.body_mass)[0]
            com = (m[:, None] * pos).sum(0) / m.sum()
            root = f(d.root_link_pos_w)[0]; q = f(d.root_link_quat_w)[0]
            info["com_minus_root_world"] = (com - root).tolist()
            wb = [list(rs.robot.body_names).index(b) for b in ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")]
            info["wheel_pos_minus_com"] = (pos[wb] - com).tolist()
            info["static_fz"] = out["fz"][npre - 1, 0].tolist() if "fz" in out else None
        out["info"] = np.array(json.dumps(info))
        np.savez_compressed(args.out, **out)
        print("wrote", args.out, json.dumps(info)[:2000], flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
