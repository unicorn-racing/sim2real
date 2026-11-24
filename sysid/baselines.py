"""Baselines on the same windows as the fitted model.

1. f1tenth-gym single track with the simulator's current `dynamics.yaml` (port of unicorn-sim/src/dynamics.rs + sim.rs:
   2-step steering buffer, bang-bang steering-velocity "PID", P speed controller, RK4 at 10 ms), batched in torch.
2. Kinematic bicycle (rear-axle reference), with fittable steering map / delay / lag.
"""
import math

import torch
import torch.nn as nn

from model import P, STModel

GYM = dict(mu=1.0489, C_Sf=4.718, C_Sr=5.4562, lf=0.15875, lr=0.17145, h=0.074, m=3.47, I=0.04712, s_min=-0.4189, s_max=0.4189,
           sv_min=-3.2, sv_max=3.2, v_switch=7.319, a_max=9.51, v_min=-5.0, v_max=20.0)
G_GYM = 9.81


def _accl_constraints(vel, accl, p):
    pos_limit = torch.where(vel > p["v_switch"], p["a_max"] * p["v_switch"] / vel.clamp(min=1e-6), torch.full_like(vel, p["a_max"]))
    out = torch.minimum(torch.maximum(accl, torch.full_like(accl, -p["a_max"])), pos_limit)
    stop = ((vel <= p["v_min"]) & (accl <= 0)) | ((vel >= p["v_max"]) & (accl >= 0))
    return torch.where(stop, torch.zeros_like(out), out)


def _steer_constraint(steer, sv, p):
    out = sv.clamp(p["sv_min"], p["sv_max"])
    stop = ((steer <= p["s_min"]) & (sv <= 0)) | ((steer >= p["s_max"]) & (sv >= 0))
    return torch.where(stop, torch.zeros_like(out), out)


def gym_f(x, u, p):
    """x: (B, 7) [x, y, steer, v, yaw, yaw_rate, slip], u: (B, 2) [sv, accl]."""
    u0 = _steer_constraint(x[:, 2], u[:, 0], p); u1 = _accl_constraints(x[:, 3], u[:, 1], p)
    lf, lr, mu, m, I = p["lf"], p["lr"], p["mu"], p["m"], p["I"]; lwb = lf + lr
    v = x[:, 3]
    kin = (v.abs() < 0.5) | (v < 0)
    # kinematic branch
    u0k = _steer_constraint(x[:, 2], u0, p); u1k = _accl_constraints(v, u1, p)
    cd = torch.cos(x[:, 2])
    fk = torch.stack([v * torch.cos(x[:, 4]), v * torch.sin(x[:, 4]), u0k, u1k, v / lwb * torch.tan(x[:, 2]),
                      u1 / lwb * torch.tan(x[:, 2]) + v / (lwb * cd * cd) * u0, torch.zeros_like(v)], 1)
    front = G_GYM * lr - u1 * p["h"]; rear = G_GYM * lf + u1 * p["h"]
    vs = torch.where(kin, torch.ones_like(v), v)          # avoid division by ~0 in the unused branch
    fd = torch.stack([
        v * torch.cos(x[:, 6] + x[:, 4]), v * torch.sin(x[:, 6] + x[:, 4]), u0, u1, x[:, 5],
        -mu * m / (vs * I * lwb) * (lf * lf * p["C_Sf"] * front + lr * lr * p["C_Sr"] * rear) * x[:, 5]
        + mu * m / (I * lwb) * (lr * p["C_Sr"] * rear - lf * p["C_Sf"] * front) * x[:, 6]
        + mu * m / (I * lwb) * lf * p["C_Sf"] * front * x[:, 2],
        (mu / (vs * vs * lwb) * (p["C_Sr"] * rear * lr - p["C_Sf"] * front * lf) - 1.0) * x[:, 5]
        - mu / (vs * lwb) * (p["C_Sr"] * rear + p["C_Sf"] * front) * x[:, 6]
        + mu / (vs * lwb) * (p["C_Sf"] * front) * x[:, 2]], 1)
    return torch.where(kin[:, None], fk, fd)


def gym_pid(speed, steer, cur_speed, cur_steer, p):
    d = steer - cur_steer
    sv = torch.where(d.abs() > 1e-4, torch.sign(d) * p["sv_max"], torch.zeros_like(d))
    vd = speed - cur_speed
    kp = torch.where(cur_speed > 0,
                     torch.where(vd > 0, torch.full_like(vd, 10.0 * p["a_max"] / p["v_max"]), torch.full_like(vd, 10.0 * p["a_max"] / (-p["v_min"]))),
                     torch.where(vd > 0, torch.full_like(vd, 2.0 * p["a_max"] / p["v_max"]), torch.full_like(vd, 2.0 * p["a_max"] / (-p["v_min"]))))
    return kp * vd, sv


@torch.no_grad()
def gym_rollout(b, x_i, y_i, eps, speed_des, steer_des, p=None, dt=0.01, steer_buffer=2):
    """The current simulator, open loop from the measured state.
    speed_des, steer_des: (B, T) what the simulator would receive (m/s, rad), history + horizon like the batch.
    The steering state is warmed up over the history; v, yaw_rate, slip start from the measured state (moved to the
    CG with the given lever arm x_i, y_i [m] and axis yaw eps [rad])."""
    p = dict(GYM if p is None else p)
    n_hist = b["n_hist"]; B, T = speed_des.shape
    ce, se = math.cos(eps), math.sin(eps)
    vxi = b["vxm0"] * ce - b["vym0"] * se; vyi = b["vxm0"] * se + b["vym0"] * ce
    r0 = b["r0"]; vx = vxi + r0 * y_i; vy = vyi - r0 * x_i
    # steering warm-up (bang-bang rate limited tracking of the delayed command)
    steer = steer_des[:, 0].clamp(p["s_min"], p["s_max"])
    buf = [steer_des[:, 0]] * steer_buffer
    for k in range(n_hist):
        cmd = buf.pop(0) if steer_buffer else steer_des[:, k]
        buf.append(steer_des[:, k])
        d = cmd - steer
        sv = torch.where(d.abs() > 1e-4, torch.sign(d) * p["sv_max"], torch.zeros_like(d))
        sv = _steer_constraint(steer, sv, p)
        steer = steer + dt * sv
    x = torch.zeros(B, 7, dtype=speed_des.dtype, device=speed_des.device)
    x[:, 2] = steer; x[:, 3] = torch.hypot(vx, vy) * torch.sign(vx + 1e-9); x[:, 4] = eps; x[:, 5] = r0
    x[:, 6] = torch.atan2(vy, vx.abs().clamp(min=1e-3)) * (x[:, 3].abs() > 0.5)
    x[:, 0] = -(math.cos(eps) * x_i - math.sin(eps) * y_i); x[:, 1] = -(math.sin(eps) * x_i + math.cos(eps) * y_i)
    outs = {k: [] for k in ("vxm", "vym", "r", "x", "y", "psi", "vw")}
    for k in range(n_hist, T):
        v, yaw, yr, beta = x[:, 3], x[:, 4], x[:, 5], x[:, 6]
        vxc = v * torch.cos(beta); vyc = v * torch.sin(beta)
        vxi = vxc - yr * y_i; vyi = vyc + yr * x_i
        outs["vxm"].append(vxi * ce + vyi * se); outs["vym"].append(-vxi * se + vyi * ce); outs["r"].append(yr)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        outs["x"].append(x[:, 0] + cy * x_i - sy * y_i); outs["y"].append(x[:, 1] + sy * x_i + cy * y_i); outs["psi"].append(yaw - eps)
        outs["vw"].append(v)
        if k == T - 1:
            break
        cmd = buf.pop(0) if steer_buffer else steer_des[:, k]
        buf.append(steer_des[:, k])
        accl, sv = gym_pid(speed_des[:, k], cmd, x[:, 3], x[:, 2], p)
        u = torch.stack([sv, accl], 1)
        k1 = gym_f(x, u, p); k2 = gym_f(x + 0.5 * dt * k1, u, p); k3 = gym_f(x + 0.5 * dt * k2, u, p); k4 = gym_f(x + dt * k3, u, p)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return {k: torch.stack(v, 1) for k, v in outs.items()}


class Kinematic(nn.Module):
    """Kinematic bicycle: no slip at the rear axle. vx = wheel speed, r = vx * tan(delta) / L, vy_rear = 0.
    The steering map, delay and lag are its own (fitted like the dynamic model); in command mode the wheel speed
    follows the rate-limited command through a first-order lag."""

    def __init__(self, L=0.33, dt=0.01):
        super().__init__()
        self.L, self.dt = L, dt
        self.cfg = dict(run_trim=0)
        self.s0 = P(0.447, 0.35, 0.55); self.sg = P(1.45, 0.8, 2.5); self.sc3 = P(0.0, -8.0, 8.0)
        self.tau_d = P(0.04, 0.0, 0.2); self.tau_s = P(0.05, 0.005, 0.4)
        self.d_i = P(0.25, 0.0, 0.5)        # IMU ahead of the rear axle [m]
        self.y_i = P(-0.02, -0.12, 0.12); self.eps = P(0.028, -0.1, 0.1)
        self.v_tau = P(0.15, 0.01, 1.0); self.v_ramp = P(25000.0, 5000.0, 40000.0); self.v_delay = P(0.02, 0.0, 0.15)
        self.register_buffer("kerpm0", torch.tensor([3060.0, 3172.0, 3508.0], dtype=torch.float64))

    def rollout(self, b, mode="meas"):
        dt = self.dt; n_hist = b["n_hist"]
        u = STModel.delayed(b["servo"], self.tau_d(), dt)
        a = 1.0 - torch.exp(-dt / self.tau_s())
        sf = [u[:, 0]]
        for k in range(1, u.shape[1]):
            sf.append(sf[-1] + a * (u[:, k] - sf[-1]))
        sf = torch.stack(sf, 1); xs = sf - self.s0()
        delta = self.sg() * xs + self.sc3() * xs ** 3
        T = delta.shape[1]
        if mode == "meas":
            vw = b["vw_meas"]
        else:
            k = self.kerpm0[b["cond"]]
            cmd = STModel.delayed(b["cmd"], self.v_delay(), dt)
            sp = b["erpm"][:, 0]; av = 1.0 - torch.exp(-dt / self.v_tau()); rate = self.v_ramp() * dt
            for i in range(n_hist):
                sp = sp + (cmd[:, i] - sp).clamp(-rate, rate)
            w = b["erpm"][:, n_hist]; ws = []
            for i in range(n_hist, T):
                ws.append(w)
                sp = sp + (cmd[:, i] - sp).clamp(-rate, rate)
                w = w + av * (sp - w)
            vw = torch.cat([b["vw_meas"][:, :n_hist], torch.stack(ws, 1) / k[:, None]], 1)
        ce, se = torch.cos(self.eps()), torch.sin(self.eps())
        psi = torch.zeros_like(vw[:, 0]) + self.eps()
        # rear-axle position such that the IMU starts at the origin
        X = -(torch.cos(psi) * self.d_i() - torch.sin(psi) * self.y_i()); Y = -(torch.sin(psi) * self.d_i() + torch.cos(psi) * self.y_i())
        outs = {k: [] for k in ("vxm", "vym", "r", "x", "y", "psi", "vw")}
        for k in range(n_hist, T):
            v = vw[:, k]; r = v * torch.tan(delta[:, k]) / self.L
            vxi = v - r * self.y_i(); vyi = r * self.d_i()
            outs["vxm"].append(vxi * ce + vyi * se); outs["vym"].append(-vxi * se + vyi * ce); outs["r"].append(r)
            ci, si = torch.cos(psi), torch.sin(psi)
            outs["x"].append(X + ci * self.d_i() - si * self.y_i()); outs["y"].append(Y + si * self.d_i() + ci * self.y_i()); outs["psi"].append(psi - self.eps())
            outs["vw"].append(v)
            if k == T - 1:
                break
            r1 = vw[:, k + 1] * torch.tan(delta[:, k + 1]) / self.L
            pm = psi + 0.25 * dt * (r + r1); va = 0.5 * (v + vw[:, k + 1])
            X = X + dt * va * torch.cos(pm); Y = Y + dt * va * torch.sin(pm); psi = psi + 0.5 * dt * (r + r1)
        return {k: torch.stack(v, 1) for k, v in outs.items()}
