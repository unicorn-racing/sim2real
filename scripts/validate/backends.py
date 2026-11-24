"""Backends of the validation harness: one interface for every way the simulator can move the car.

    b = make_backend("numpy" | "single_track" | "physx", ...)
    out = b.reset(batch)                     # batch: windows.InitBatch (N windows, one tire set), returns StepOut at t0
    for k in range(H):
        out = b.step(batch.cmd_erpm[:, k], batch.servo[:, k], dt)

`reset(state)` gets, per window, the measured state at the window start (rear-axle pose, body velocity, yaw rate, wheel
speed, steering angle: `InitBatch.state`) and the recorded commands and measurements of the HIST_S seconds before it
(`InitBatch.hist`). A backend uses what its own state needs:

* `NumpyBackend` (`sysid/single_track_model.py` + `sysid/out/vehicle_params.yaml`): exactly the reset of sysid
  (replay_real_commands.replay / export.check_numpy): steering filter, delay buffers and speed controller replayed over the
  history with the recorded commands and the measured ERPM; vx, vy, r from the measurement, integrator from the measured
  current, a_lt / a_lat from the measured accelerations. Any dt (10 ms is the fit's step).
* `SingleTrackBackend`: `RacingSim(dynamics="single_track")`, i.e. the same model as the simulator runs it
  (`unicorn_sim/sim/single_track.py`, internal step = physics dt, float32 commands through `RacingSim.step`,
  pose read back through `RacingSim.pose()/twist()`). Its model state is reset like NumpyBackend's. The VESC commands are
  passed through unchanged (the driver's Ackermann conversion is set to the identity: `_conversion = "1,1,0"`).
* `PhysxBackend`: `RacingSim(dynamics="physx", suspension=stock|real)`, many cars in one scene (one per window, `num_envs`),
  each on its own spot of a grid `spacing` m apart. Reset: (1) all cars stand `stand_s` on the ground at rest (spawn drop,
  suspension settles); (2) each car is moved in the plane to the measured state `settle_s` before the window start
  (rear-axle pose, vx, vy, yaw rate; chassis height, roll, pitch and suspension joints kept; wheel joint speeds from the
  wheel speed and the steering angle; optionally the steering joints put at the measured wheel angle) and driven with the
  recorded commands for `settle_s`; (3) the error of that settle window is kept (`settle_error`); (4) with `resync` the
  planar state is set to the measured one again at the window start (2026-11-15: "re-sync"). settle_s = 1.0 with
  resync and no steering write is the 2026-11-15 replay exactly; the default is settle_s = 0.1 with the steering joints set.
  Commands: the identified static maps only (wheel angle = gain (clip(servo) - zero), wheel speed = cmd_erpm / ERPM per m/s
  of the tire set), so the physx car's own steering and wheel actuators respond (2026-11-15 "static", same_angle).

Every backend returns `StepOut`: rear-axle pose (x, y, yaw) in the map frame of the data, body velocity (vx, vy) and yaw
rate r in vehicle axes, wheel speed vw [m/s], front wheel angle delta [rad], and `sensors` (dict, empty for now).

Sensor hook (not built yet): a backend that can render sensors fills `StepOut.sensors` (e.g. {"scan": (N, 1081) ranges})
when `want_sensors` is set; scores.sensor_scores() is where the scan beam difference against the real scan at the same
GLIM pose will be computed (plan section 3, step 6). See docs/validation.md.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field

sys.dont_write_bytecode = True

import numpy as np

from windows import SYSID, InitBatch, calib  # noqa: E402
import windows as W  # noqa: E402

if SYSID not in sys.path:
    sys.path.insert(0, SYSID)
from single_track_model import SingleTrackModel  # noqa: E402


@dataclass
class StepOut:
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    r: np.ndarray
    vw: np.ndarray
    delta: np.ndarray
    sensors: dict = field(default_factory=dict)


class Backend:
    name = "base"
    needs_isaac = False
    dt = 0.01

    def reset(self, batch: InitBatch) -> StepOut:
        raise NotImplementedError

    def step(self, cmd_erpm: np.ndarray, servo: np.ndarray, dt: float) -> StepOut:
        raise NotImplementedError

    def info(self) -> dict:
        return dict(name=self.name, dt=self.dt)


# ----------------------------------------------------------------------------------------------------------------------
# the fitted model, pure numpy
# ----------------------------------------------------------------------------------------------------------------------
def model_reset_state(car: SingleTrackModel, b: InitBatch, s0) -> dict:
    """SingleTrackModel state at the window start, as sysid replay_real_commands.replay (vectorised export.check_numpy)."""
    h = b.dt
    servo, cmd, erpm = b.hist["servo"], b.hist["cmd"], b.hist["erpm"]
    N = servo.shape[0]; n_hist = b.n_hist
    car.s0 = float(car.p["steering"]["servo_zero"])         # init_state needs the scalar zero
    s = car.init_state(n=N)
    car.s0 = np.asarray(s0, dtype=float) * np.ones(N)        # the zero of steer_map, per window (as replay)
    d = car.d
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
    m = b.meas0
    e0 = s["sp"] - erpm[:, n_hist]; sg0 = np.sign(erpm[:, n_hist] + 0.1 * s["sp"] + 1e-9)
    pm0 = np.clip(sg0 * d["kp"] * e0, -d["p_limit_brake"], d["p_limit_drive"])
    s["integ"] = np.where(np.abs(s["sp"]) >= d["min_erpm"], np.clip(sg0 * (sg0 * m["cur"] - pm0), -d["i_max"], d["i_max"]), 0.0)
    s["vw"] = erpm[:, n_hist] / car.kerpm
    yaw = m["yaw"] + W.HEADING_SIGN * car.eps           # W.HEADING_SIGN: see windows.py
    s["yaw"] = yaw.copy()
    s["x"] = m["px"] - (np.cos(yaw) * car.x_i - np.sin(yaw) * car.y_i)
    s["y"] = m["py"] - (np.sin(yaw) * car.x_i + np.cos(yaw) * car.y_i)
    s = car.state_from_imu(s, m["vxm"], m["vym"], m["r"]); s["a_lt"] = m["ax"].copy(); s["a_lat"] = m["ay"].copy()
    return s


def model_out(car: SingleTrackModel, s: dict) -> StepOut:
    lr = car.lr; c, sn = np.cos(s["yaw"]), np.sin(s["yaw"])
    return StepOut(x=s["x"] - lr * c, y=s["y"] - lr * sn, yaw=np.asarray(s["yaw"]).copy(), vx=np.asarray(s["vx"]).copy(),
                   vy=s["vy"] - lr * s["r"], r=np.asarray(s["r"]).copy(), vw=np.asarray(s["vw"]).copy(), delta=np.asarray(s["delta"]).copy())


class NumpyBackend(Backend):
    name = "numpy"

    def __init__(self, params: dict, dt: float = 0.01, servo_zero: float | None = None):
        self.params = params; self.dt = float(dt); self.servo_zero = servo_zero
        self._car = {}; self.car = None; self.s = None

    def reset(self, b: InitBatch) -> StepOut:
        if abs(b.dt - self.dt) > 1e-12:
            raise ValueError(f"batch grid {b.dt} != backend dt {self.dt}")
        if b.cond not in self._car:
            self._car[b.cond] = SingleTrackModel(self.params, condition=b.cond, internal_dt=self.dt)   # as SingleTrackDriver
        car = self.car = self._car[b.cond]
        s0 = car.p["steering"]["servo_zero"] if self.servo_zero is None else self.servo_zero
        self.s = model_reset_state(car, b, np.full(len(b), float(s0)))
        return model_out(car, self.s)

    def step(self, cmd_erpm, servo, dt):
        self.s = self.car.step(self.s, (np.asarray(cmd_erpm, dtype=np.float64), np.asarray(servo, dtype=np.float64)), dt)
        return model_out(self.car, self.s)

    def info(self):
        return dict(name=self.name, dt=self.dt, model="sysid/single_track_model.py", params="sysid/out/vehicle_params.yaml",
                    servo_zero="global (vehicle_params)" if self.servo_zero is None else self.servo_zero)


# ----------------------------------------------------------------------------------------------------------------------
# Isaac backends
# ----------------------------------------------------------------------------------------------------------------------
class IsaacBackend(Backend):
    needs_isaac = True

    def __init__(self, rs, params: dict, batch_size: int):
        import torch
        self.torch = torch
        self.rs = rs; self.params = params; self.cal = calib(params)
        self.dt = float(rs.dt); self.B = int(batch_size); self.device = rs.device
        self.n = 0

    def _pad(self, a: np.ndarray) -> np.ndarray:
        """Pad (N, ...) to (B, ...) by repeating the last row (the extra cars are dummies, never scored)."""
        a = np.asarray(a)
        if a.shape[0] == self.B:
            return a
        if a.shape[0] > self.B:
            raise ValueError(f"batch of {a.shape[0]} windows > num_envs {self.B}")
        return np.concatenate([a, np.repeat(a[-1:], self.B - a.shape[0], axis=0)], axis=0)

    def _t(self, a):
        return self.torch.as_tensor(self._pad(a), dtype=self.torch.float32, device=self.device)

    def _substeps(self, dt: float) -> int:
        n = int(round(dt / self.dt))
        if n < 1 or abs(n * self.dt - dt) > 1e-9:
            raise ValueError(f"step {dt} is not a multiple of the physics dt {self.dt}")
        return n


class SingleTrackBackend(IsaacBackend):
    name = "single_track"

    def __init__(self, rs, params, batch_size):
        super().__init__(rs, params, batch_size)
        self._drivers = {}

    def _driver(self, cond: str):
        from unicorn_sim.sim.single_track import SingleTrackDriver
        if cond not in self._drivers:
            # identity conversion: RacingSim's command pair (speed, steer) carries (cmd_erpm, servo) unchanged; the harness's
            # parameters are passed (the same content as the driver's default file unless a session changes them)
            self._drivers[cond] = SingleTrackDriver(self.B, self.device, dict(self.params, _tire=cond, _conversion="1,1,0"), dt=self.rs.dt)
        return self._drivers[cond]

    def reset(self, b: InitBatch) -> StepOut:
        if abs(b.dt - self.dt) > 1e-12:
            raise ValueError(f"batch grid {b.dt} != physics dt {self.dt}")
        drv = self._driver(b.cond)
        self.rs._single_track = drv
        self.n = len(b)
        s = model_reset_state(drv.model, b, drv.servo_zero_identified)
        drv.model.s0 = drv.servo_zero_identified                 # the driver swaps its per-car zeros in at every step
        for key, value in s.items():
            if key == "t":
                drv.state["t"] = float(value); continue
            v = np.asarray(value)
            if v.ndim == 1:
                drv.state[key][:] = self._pad(v)
            else:                                    # delay buffers (history, cars)
                drv.state[key][:] = self._pad(v.T).T
        drv.servo_zero[:] = drv.servo_zero_identified
        self.rs._prev_clearance = None
        return self._out()

    def step(self, cmd_erpm, servo, dt):
        ce, sv = self._t(cmd_erpm), self._t(servo)
        for _ in range(self._substeps(dt)):
            self.rs._cmd_speed[:] = ce
            self.rs._cmd_steer[:] = sv                # bypasses set_command's MAX_STEER clamp: this is the servo value
            self.rs.step()
        return self._out()

    def _out(self) -> StepOut:
        rs = self.rs; n = self.n
        f = lambda t: t.detach().cpu().numpy().astype(np.float64)[:n]
        x, y, yaw = rs.pose(); vx, vy, r = rs.twist()
        return StepOut(f(x), f(y), f(yaw), f(vx), f(vy), f(r), f(rs.wheel_speed()), f(rs.steer_angle()))

    def info(self):
        return dict(name=self.name, dt=self.dt, num_envs=self.B, conversion="identity (cmd_erpm, servo passed through)",
                    model="RacingSim(dynamics='single_track') -> SingleTrackDriver -> sysid/single_track_model.py")


class PhysxBackend(IsaacBackend):
    name = "physx"

    def __init__(self, rs, params, batch_size, spacing=20.0, stand_s=2.0, settle_s=0.1, resync=True, set_steer=True,
                 split_angle="delta", suspension="stock"):
        super().__init__(rs, params, batch_size)
        torch = self.torch
        self.spacing, self.stand_s, self.settle_s = float(spacing), float(stand_s), float(settle_s)
        self.resync, self.set_steer, self.split_angle, self.suspension = bool(resync), bool(set_steer), split_angle, suspension
        car = rs.car
        self.car = car
        jn = list(rs.robot.joint_names)
        self.steer_ids = [jn.index(nm) for nm in car.STEER_JOINTS]
        self.wheel_ids = [jn.index(nm) for nm in car.WHEEL_JOINTS]
        nx = int(math.ceil(math.sqrt(self.B)))
        g = np.array([[spacing * (i % nx), spacing * (i // nx)] for i in range(self.B)], dtype=np.float64)
        g -= g.mean(axis=0)                           # grid centred on the origin (smallest coordinates for float32)
        self.offs = g
        self.ref = np.zeros((self.B, 2))
        self.settle_error = None
        from unicorn_sim.wheel_control import AckermannParams
        self.prm = AckermannParams(wheelbase=car.WHEELBASE, track_width=car.TRACK_WIDTH, wheel_radius=car.WHEEL_RADIUS,
                                   max_steer=car.MAX_STEER, max_speed=100.0)
        self.kerpm = None
        self._cond = None

    # -- commands: identified static maps (2026-11-15 "static", same_angle)
    def _cmd(self, cmd_erpm, servo):
        cal = self.cal
        v = np.asarray(cmd_erpm, dtype=np.float64) / cal["kerpm"][self._cond]
        d = cal["sg"] * (np.clip(np.asarray(servo, dtype=np.float64), cal["smin"], cal["smax"]) - cal["s0"])
        return v, d

    def _drive(self, v, d, nsteps):
        torch = self.torch
        vt = self._t(v); dt_ = self._t(d).clamp(-self.car.MAX_STEER, self.car.MAX_STEER)
        for _ in range(nsteps):
            self.rs._cmd_speed[:] = vt
            self.rs._cmd_steer[:] = dt_
            self.rs.step()

    def _stand(self):
        torch = self.torch
        poses = torch.zeros(self.B, 3, dtype=torch.float32, device=self.device)
        poses[:, 0] = torch.as_tensor(self.offs[:, 0], dtype=torch.float32); poses[:, 1] = torch.as_tensor(self.offs[:, 1], dtype=torch.float32)
        self.rs.reset(poses)
        self._drive(np.zeros(self.B), np.zeros(self.B), int(round(self.stand_s / self.dt)))

    def _planar_write(self, st: dict, j: int, delta_split: np.ndarray, set_steer: bool):
        """Move every car in the plane to the state of column j of the history (rear axle): keeps chassis height, roll, pitch
        and the suspension joints (as 2026-11-15 physx_handling.planar_write); wheel joint speeds from vw and the angle."""
        torch = self.torch
        from isaaclab.utils.math import quat_mul
        from unicorn_sim.sim.racing_sim import _torch, _yaw_from_quat_xyzw
        from unicorn_sim.wheel_control import ackermann_split, wheel_velocities
        robot = self.rs.robot; n = self.B; dev = self.device
        ids = torch.arange(n, device=dev)
        pos = _torch(robot.data.root_link_pos_w).clone(); quat = _torch(robot.data.root_link_quat_w).clone()
        lin = _torch(robot.data.root_link_lin_vel_w).clone(); ang = _torch(robot.data.root_link_ang_vel_w).clone()
        yaw0 = _yaw_from_quat_xyzw(quat)
        T = lambda a: torch.as_tensor(self._pad(a), dtype=torch.float32, device=dev)
        x = T(st["x"][:, j] - self.ref[:len(st["x"]), 0] + self.offs[:len(st["x"]), 0])
        y = T(st["y"][:, j] - self.ref[:len(st["y"]), 1] + self.offs[:len(st["y"]), 1])
        psi = T(st["yaw"][:, j]); vx = T(st["vx"][:, j]); vy = T(st["vy"][:, j]); r = T(st["r"][:, j]); vw = T(st["vw"][:, j])
        dpsi = psi - yaw0
        z0 = torch.zeros(n, device=dev)
        qz = torch.stack([z0, z0, torch.sin(0.5 * dpsi), torch.cos(0.5 * dpsi)], dim=-1)
        qn = quat_mul(qz, quat)
        ox, oy, _ = self.car.ROS_BASE_IN_USD_BASE
        c, s = torch.cos(psi), torch.sin(psi)
        root = torch.zeros(n, 7, device=dev)
        root[:, 0] = x - (c * ox - s * oy); root[:, 1] = y - (s * ox + c * oy); root[:, 2] = pos[:, 2]; root[:, 3:] = qn
        vxr = vx - r * (-oy); vyr = vy + r * (-ox)
        vel = torch.zeros(n, 6, device=dev)
        vel[:, 0] = c * vxr - s * vyr; vel[:, 1] = s * vxr + c * vyr; vel[:, 2] = lin[:, 2]
        cd, sd = torch.cos(dpsi), torch.sin(dpsi)
        vel[:, 3] = cd * ang[:, 0] - sd * ang[:, 1]; vel[:, 4] = sd * ang[:, 0] + cd * ang[:, 1]; vel[:, 5] = r
        robot.write_root_link_pose_to_sim_index(root_pose=root, env_ids=ids)
        robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        dl = T(delta_split).clamp(-self.car.MAX_STEER, self.car.MAX_STEER)
        wv = wheel_velocities(vw, dl, self.prm)
        robot.write_joint_velocity_to_sim_index(velocity=wv.contiguous(), joint_ids=self.wheel_ids, env_ids=ids)
        if set_steer:
            a_l, a_r = ackermann_split(dl, self.prm)
            robot.write_joint_position_to_sim_index(position=torch.stack([a_l, a_r], dim=-1).contiguous(), joint_ids=self.steer_ids, env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(n, 2, device=dev), joint_ids=self.steer_ids, env_ids=ids)

    def reset(self, b: InitBatch) -> StepOut:
        if abs(b.dt - self.dt) > 1e-12:
            raise ValueError(f"batch grid {b.dt} != physics dt {self.dt}")
        self.n = n = len(b); self._cond = b.cond
        h = b.hist; nh = b.n_hist
        ns = int(round(self.settle_s / self.dt))
        if ns > nh:
            raise ValueError(f"settle_s {self.settle_s} longer than the history {nh * self.dt}")
        j0 = nh - ns
        self.ref = self._pad(np.stack([h["x"][:, j0], h["y"][:, j0]], axis=1))
        self._stand()
        v_h, d_h = self._cmd(h["cmd"], h["servo"])
        split = d_h if self.split_angle == "static" else h["delta"]
        self._planar_write(h, j0, split[:, j0], self.set_steer)
        for k in range(j0, nh):
            self._drive(v_h[:, k], d_h[:, k], 1)
        out = self._out()
        m = {k: h[k][:, nh] for k in ("x", "y", "yaw", "vx", "vy", "r", "vw")}
        dyaw = (out.yaw - m["yaw"] + np.pi) % (2 * np.pi) - np.pi
        self.settle_error = dict(pos=np.hypot(out.x - m["x"], out.y - m["y"]), yaw=np.abs(dyaw), vx=out.vx - m["vx"], vy=out.vy - m["vy"],
                                 r=out.r - m["r"], vw=out.vw - m["vw"], steps=ns)
        if self.resync:
            self._planar_write(h, nh, split[:, nh], False)     # read back at once, as 2026-11-15 (no extra forward)
            out = self._out()
        return out

    def step(self, cmd_erpm, servo, dt):
        v, d = self._cmd(cmd_erpm, servo)
        self._drive(v, d, self._substeps(dt))
        return self._out()

    def _out(self) -> StepOut:
        rs = self.rs; n = self.n
        f = lambda t: t.detach().cpu().numpy().astype(np.float64)[:n]
        x, y, yaw = rs.pose(); vx, vy, r = rs.twist()
        return StepOut(f(x) - self.offs[:n, 0] + self.ref[:n, 0], f(y) - self.offs[:n, 1] + self.ref[:n, 1], f(yaw), f(vx), f(vy), f(r),
                       f(rs.wheel_speed()), f(rs.steer_angle()))

    def info(self):
        return dict(name=self.name, suspension=self.suspension, dt=self.dt, num_envs=self.B, spacing_m=self.spacing, stand_s=self.stand_s,
                    settle_s=self.settle_s, resync=self.resync, set_steer=self.set_steer, split_angle=self.split_angle,
                    commands="static maps: wheel angle = gain (clip(servo) - zero), speed = cmd_erpm / ERPM per m/s (2026-11-15 'static', same_angle)",
                    ground_friction=list(self.rs.cfg.ground_friction), device=str(self.device))
