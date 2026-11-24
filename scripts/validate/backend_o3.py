"""O3 backend of the validation harness: `RacingSim(dynamics="physx", tire_model="pacejka")`, the PhysX articulated car
with the fitted tire model and VESC drivetrain applied per wheel (`unicorn_sim/sim/tire_forces.py`).

Everything is `PhysxBackend` (stand, planar move to the measured state `settle_s` before the window, settle with the
recorded commands, re-sync at the window start; static command maps), plus:
* the tire set of each batch (`InitBatch.cond`) selects the matching Pacejka set (`PhysxTireAdapter.set_tire`);
* with `RacingSimCfg.steer_actuator` (the fitted servo in front of the steering joints) its command history is the
  static-map angles of the recorded servo commands up to that sample and its lagged angle the identified angle there
  (as the numpy backend replays the servo filter over the history);
* at each planar state write the drivetrain's state is set as the numpy backend sets the fitted model's: motor speed =
  the measured wheel speed; before the settle window the VESC setpoint ramp and PI integrator are replayed over the
  history with the recorded commands and the measured ERPM; at the re-sync the integrator is set from the measured motor
  current (sysid replay / `backends.model_reset_state`).
"""
from __future__ import annotations

import numpy as np

from backends import PhysxBackend, StepOut  # noqa: F401
from windows import InitBatch


class O3Backend(PhysxBackend):
    name = "physx_tires"

    def reset(self, b: InitBatch) -> StepOut:
        tires = self.rs.tires
        if tires is None:
            raise ValueError("O3Backend needs RacingSim(tire_model='pacejka')")
        from unicorn_sim.sim.tire_forces import CONDITION_ALIASES
        if tires.tf.condition != CONDITION_ALIASES.get(b.cond, b.cond):
            tires.set_tire(b.cond)
        self._batch = b
        return super().reset(b)

    def _planar_write(self, st, j, delta_split, set_steer):
        super()._planar_write(st, j, delta_split, set_steer)
        torch = self.torch
        b = self._batch; tf = self.rs.tires.tf
        T = lambda a: torch.as_tensor(self._pad(np.asarray(a, dtype=np.float64)), dtype=torch.float32, device=self.device)
        vw = T(st["vw"][:, j])
        cmd, erpm = b.hist["cmd"], b.hist["erpm"]
        if j < b.n_hist:
            # setpoint ramp and PI over the history up to j with the recorded commands and the measured ERPM
            sp = T(np.where(np.abs(cmd[:, 0]) < 1.0, 0.0, erpm[:, 0])); integ = torch.zeros_like(sp)
            for k in range(j):
                _, sp, integ = tf._pid(T(cmd[:, k]), T(erpm[:, k]), sp, integ, b.dt)
            tf.sp[:] = sp; tf.integ[:] = integ
            nb = tf.cmd_buf.shape[0]
            for i in range(nb):
                tf.cmd_buf[nb - 1 - i] = T(cmd[:, max(j - i, 0)])
        else:
            d = tf.d
            e0 = tf.sp - vw * tf.kerpm
            sg0 = torch.sign(vw * tf.kerpm + 0.1 * tf.sp + 1e-9)
            pm0 = torch.clamp(sg0 * d["kp"] * e0, -d["p_limit_brake"], d["p_limit_drive"])
            cur = T(b.meas0["cur"])
            integ = torch.clamp(sg0 * (sg0 * cur - pm0), -d["i_max"], d["i_max"])
            tf.integ[:] = torch.where(torch.abs(tf.sp) >= d["min_erpm"], integ, torch.zeros_like(integ))
        tf.vw[:] = vw
        act = getattr(self.rs, "steer_act", None)
        if act is not None:
            _, d_h = self._cmd(b.hist["cmd"], b.hist["servo"])
            mx = self.car.MAX_STEER
            hist = torch.as_tensor(self._pad(np.clip(d_h[:, :j + 1], -mx, mx)).T.copy(), dtype=torch.float32, device=self.device)
            act.set_state(hist, T(np.clip(st["delta"][:, j], -mx, mx)))

    def info(self):
        i = super().info()
        t = self.rs.tires
        i.update(name=self.name, tire_model=self.rs.cfg.tire_model, tire_options=dict(t.tf.opt), chassis=self.rs.cfg.chassis,
                 car_mass_kg=t.info["mass"], car_yaw_inertia=t.info["yaw_inertia"],
                 note="tire set per batch from the window's tire set; ground friction under the PhysX contacts = physx_friction")
        return i
