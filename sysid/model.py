"""Differentiable single-track model with Pacejka tires, steering and drivetrain actuators (PyTorch).

State of the vehicle part: vx, vy (velocity of the CG in the vehicle frame), r (yaw rate), a_lt (low-passed longitudinal
acceleration for the load transfer), pose (X, Y, psi) of the CG relative to the window start.
Actuator states: steering (servo units, after delay + rate limit + lag), and in command mode the drivetrain
(ramped ERPM setpoint, PI integrator, wheel speed).

Everything is written per unit mass: tire forces are (F / m) = Fz/m * mu(slip), so the mass cancels and only
Iz/m (k2 = radius of gyration^2), h/L and the per-axle friction curves enter. See README for what that implies.

Two input modes:
    'meas' : wheel speed = measured ERPM / k_erpm[cond]  (tests the vehicle + tire + steering model)
    'cmd'  : wheel speed from the drivetrain model driven by cmd_erpm (what a simulator receives)
"""
import math

import torch
import torch.nn as nn

G = 9.80665
CONDS = ["unsuffixed", "normal", "slick"]
K_ERPM = {"unsuffixed": 3060.0, "normal": 3172.0, "slick": 3508.0}   # ERPM per m/s, free rolling (sysid/actuators.py)
K_REF = 3172.0


class P(nn.Module):
    """A bounded parameter: value = lo + (hi - lo) * sigmoid(raw). shape () or (n,). `free=False` keeps it fixed."""

    def __init__(self, init, lo, hi, n=None, free=True):
        super().__init__()
        init_t = torch.as_tensor(init, dtype=torch.float64)
        if n is not None and init_t.ndim == 0:
            init_t = init_t.repeat(n)
        self.lo, self.hi = float(lo), float(hi)
        x = ((init_t - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
        self.raw = nn.Parameter(torch.log(x) - torch.log1p(-x), requires_grad=free)

    def forward(self):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.raw)


DEFAULT_CFG = dict(
    tire="pacejka",        # 'pacejka' | 'linear'
    per_cond="all",        # 'all': separate tire sets per condition | 'mu': shared shape, per-condition friction scale | 'none'
    load_transfer=True,
    free_h=True,           # effective load-transfer height (see README: the data want much less transfer than h_cg = 0.074 m)
    h_per_cond=False,
    tau_d0=0.04, tau_s0=0.03,   # start values of the steering delay / lag (used as fixed values when steer_dyn is False)
    free_gamma=True,       # front-axle drive coupling (1 = locked 4WD, 0 = free rolling front)
    steer_cubic=False,
    steer_dyn=True,        # delay + lag of the steering
    steer_off_per_cond=False,
    free_lever=True,
    free_kerpm=False,
    yaw_drag=False,        # yaw-resisting moment (diff / scrub)
    run_trim=0,            # number of runs with an individual steering trim (nuisance parameter, servo units); 0 = off
    relax=False,           # tire relaxation: the lateral slip of each axle follows the kinematic slip with the distance constant sigma
    steer_rate=True,       # rate limit of the steering actuator
    sg_bounds=(1.40, 1.65),  # steering gain [rad per servo unit]; bounded by the low-speed kinematic calibration (actuators.py)
    residual=0,            # hidden width of the residual network (0 = none)
    diff_open=False,       # open left/right differentials: with lateral load transfer the unloaded inner wheel takes the wheel
                           # spin, so the longitudinal slip that acts on the axle force shrinks with the lateral acceleration
    L=0.33, lf_frac=0.15875 / 0.3302,   # CG position (fraction of the wheelbase from the front axle), f1tenth default
    h=0.074, v_eps=1.0, dt=0.01, tau_lt=0.05,
    cd=0.0136 / 3.47,      # aero drag / m  [1/m]
)


class STModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        c = dict(DEFAULT_CFG); c.update(cfg or {}); self.cfg = c
        nc = 3 if c["per_cond"] == "all" else 1
        # --- chassis
        self.k2 = P(0.022, 0.004, 0.05)                          # Iz / m [m^2]  (f1tenth default: 0.0136)
        self.h = P(c["h"], 0.0, 0.20, n=3 if c["h_per_cond"] else None, free=c["free_h"])   # (effective) CG height [m]
        self.gamma = P(0.9 if c["free_gamma"] else 1.0, 0.0, 1.0, free=c["free_gamma"])
        self.x_i = P(0.075, -0.05, 0.25, free=c["free_lever"])   # IMU ahead of the CG [m]
        self.y_i = P(-0.02, -0.12, 0.12, free=c["free_lever"])   # IMU left of the CG [m]
        self.eps = P(0.028, -0.10, 0.10, free=c["free_lever"])   # yaw of the IMU-derived axes w.r.t. the driving axis [rad]
        # --- steering: delta = g*(u - s0) + c3*(u - s0)^3, u = servo after delay/lag
        self.s0 = P(0.450, 0.35, 0.55, n=3 if c["steer_off_per_cond"] else None)
        self.sg = P(1.48, c["sg_bounds"][0], c["sg_bounds"][1])   # rad per servo unit
        self.trim = nn.Parameter(torch.zeros(max(1, c["run_trim"]), dtype=torch.float64), requires_grad=c["run_trim"] > 0)
        self.sc3 = P(0.0, -8.0, 8.0, free=c["steer_cubic"])
        self.tau_d = P(c["tau_d0"], 0.0, 0.20, free=c["steer_dyn"])     # pure delay [s]
        self.tau_s = P(c["tau_s0"], 0.005, 0.40, free=c["steer_dyn"])   # first-order lag [s]
        self.s_rate = P(4.0, 0.5, 40.0, free=c["steer_dyn"] and c["steer_rate"])   # rate limit [servo units / s]
        self.sig_rel = P(c.get("sig0", 0.08), 0.003, 0.6, n=nc, free=c["relax"])   # tire relaxation length [m]
        # --- tires: per axle B, C, D, E (magic formula on the combined slip), kx = longitudinal/lateral stiffness ratio
        #     parameterised by the normalised slip stiffness Cs = B*C*D [1/rad], peak D, shape C, curvature E
        self.Csf = P(8.0, 0.5, 60.0, n=nc); self.Cf = P(1.4, 1.0, 2.2, n=nc); self.Df = P(0.7, 0.1, 2.0, n=nc); self.Ef = P(0.0, -4.0, 1.0, n=nc)
        self.Csr = P(8.0, 0.5, 60.0, n=nc); self.Cr = P(1.4, 1.0, 2.2, n=nc); self.Dr = P(0.7, 0.1, 2.0, n=nc); self.Er = P(0.0, -4.0, 1.0, n=nc)
        self.kx = P(1.0, 0.2, 5.0, n=nc)
        self.a0 = P(8.0, 1.5, 60.0, free=c["diff_open"])        # [m/s^2] lateral acceleration at which the effective slip is halved
        self.mu_scale = P(1.0, 0.2, 3.0, n=3, free=c["per_cond"] == "mu")    # only used for per_cond == 'mu'
        self.kerpm_scale = P(1.0, 0.9, 1.1, n=3, free=c["free_kerpm"])
        self.yawdrag = P(0.0 + 1e-3, 0.0, 3.0, n=nc, free=c["yaw_drag"])       # [rad/s^2] magnitude of the yaw-resisting accel
        self.register_buffer("kerpm0", torch.tensor([K_ERPM[k] for k in CONDS], dtype=torch.float64))
        # --- optional residual network on the accelerations (shows what the physical model leaves unexplained)
        self.res = None
        if c["residual"]:
            hw = int(c["residual"])
            self.res = nn.Sequential(nn.Linear(10, hw), nn.Tanh(), nn.Linear(hw, hw), nn.Tanh(), nn.Linear(hw, 3))
            nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)
        # --- drivetrain (command mode). Units: ERPM for speeds, A for current, per-unit-mass accelerations.
        #     Controller structure and start values from sysid/actuators.py (open-loop fit of the motor current).
        self.dr_ramp = P(25000.0, 15000.0, 40000.0)             # ERPM/s setpoint ramp
        self.dr_delay = P(0.01, 0.0, 0.15)                      # command delay [s]
        self.dr_kp = P(0.020, 0.002, 0.08)                      # A / ERPM
        self.dr_ki = P(0.0093, 0.0, 0.10)                       # A / (ERPM s)
        self.dr_plim = P(63.3, 20.0, 110.0)                     # A, limit of the P term (motoring)
        self.dr_pbrk = P(45.0, 5.0, 110.0)                      # A, limit of the P term (braking)
        self.dr_imax = P(95.0, 60.0, 110.0)                     # A, total motoring current limit (P + I)
        self.dr_regen = P(15.0, 1.0, 80.0)                      # A, battery regen limit: i_motor >= -regen / duty
        self.dr_smin = P(950.0, 0.0, 3000.0)                    # ERPM, below this |setpoint| the PI is off
        self.dr_kp0 = P(0.0085, 0.0, 0.05)                      # A / ERPM, weak P brake while the PI is off
        self.dr_pb0 = P(30.0, 0.0, 80.0)                        # A, its limit
        self.dr_kf = P(0.132, 0.02, 0.5)                        # (m/s^2) per A at k_erpm = K_REF: motoring thrust per amp / vehicle mass
        self.dr_kbr = P(1.39, 0.8, 2.5)                         # braking thrust per amp relative to motoring (= 1 / eta^2)
        self.dr_mw = P(0.08, 0.005, 0.5)                        # wheel+driveline inertia / vehicle mass at K_REF
        self.dr_f0 = P(0.6, 0.0, 3.0)                           # driveline + rolling Coulomb friction / m [m/s^2]
        self.dr_f1 = P(0.03, 0.0, 1.0)                          # viscous friction / m [1/s]

    # ------------------------------------------------------------------ parameters per batch element
    def tire_params(self, cond):
        """cond: (B,) long. Returns dict of (B,) tensors (B, C, D, E per axle, kx)."""
        c = self.cfg
        names = ("Csf", "Cf", "Df", "Ef", "Csr", "Cr", "Dr", "Er", "kx")
        if c["per_cond"] == "all":
            out = {k: getattr(self, k)()[cond] for k in names}
        else:
            out = {k: getattr(self, k)().expand(len(cond)) for k in names}
            if c["per_cond"] == "mu":
                s = self.mu_scale()[cond]
                out["Df"] = out["Df"] * s; out["Dr"] = out["Dr"] * s
        out["Bf"] = out["Csf"] / (out["Cf"] * out["Df"]); out["Br"] = out["Csr"] / (out["Cr"] * out["Dr"])
        out["yawdrag"] = self.yawdrag()[cond] if c["per_cond"] == "all" else self.yawdrag().expand(len(cond))
        out["sig"] = self.sig_rel()[cond] if c["per_cond"] == "all" else self.sig_rel().expand(len(cond))
        out["h"] = self.h()[cond] if c["h_per_cond"] else self.h()
        return out

    @staticmethod
    def mf(s, B, C, D, E, linear=False):
        if linear:
            return B * C * D * s
        bs = B * s
        return D * torch.sin(C * torch.atan(bs - E * (bs - torch.atan(bs))))

    def axle(self, vw, vwx, vwy, fz, B, C, D, E, kx, sy_l=None):
        """Combined-slip force per unit mass of one axle. vw: wheel circumferential speed, (vwx, vwy): velocity of the
        wheel centre in the wheel frame, fz: normal load per unit mass. sy_l: lagged lateral slip (relaxation) or None.
        Returns fx, fy, the kinematic lateral slip and the normalisation speed."""
        ve = self.cfg["v_eps"]
        vn = torch.sqrt(torch.maximum(vw * vw, vwx * vwx) + ve * ve)
        sx = kx * (vw - vwx) / vn
        sy_k = -vwy / vn
        sy = sy_k if sy_l is None else sy_l
        s = torch.sqrt(sx * sx + sy * sy + 1e-10)
        mu = self.mf(s, B, C, D, E, self.cfg["tire"] == "linear")
        return fz * mu * sx / s, fz * mu * sy / s, sy_k, vn

    def deriv(self, vx, vy, r, acc, delta, vw, tp, lag=None):
        """Time derivatives of (vx, vy, r), the longitudinal body force, the axle drive forces and the kinematic lateral
        slips (syf, vnf, syr, vnr). lag = (syf_l, syr_l) lagged lateral slips or None. All (B,)."""
        c = self.cfg
        a_lt, a_lat = acc                          # low-passed longitudinal / lateral body acceleration
        L = c["L"]; lf = L * c["lf_frac"]; lr = L - lf
        h = tp["h"] if c["load_transfer"] else 0.0
        kx = tp["kx"]
        if c["diff_open"]:
            kx = kx / (1.0 + (a_lat / self.a0()) ** 2)
        fzf = ((G * lr - a_lt * h) / L).clamp(min=0.05 * G)
        fzr = ((G * lf + a_lt * h) / L).clamp(min=0.05 * G)
        cd, sd = torch.cos(delta), torch.sin(delta)
        vfy = vy + lf * r
        vwx_f = vx * cd + vfy * sd; vwy_f = -vx * sd + vfy * cd
        vwx_r = vx; vwy_r = vy - lr * r
        gam = self.gamma()
        vw_f = gam * vw + (1.0 - gam) * vwx_f
        fxf, fyf, syf, vnf = self.axle(vw_f, vwx_f, vwy_f, fzf, tp["Bf"], tp["Cf"], tp["Df"], tp["Ef"], kx, None if lag is None else lag[0])
        fxr, fyr, syr, vnr = self.axle(vw, vwx_r, vwy_r, fzr, tp["Br"], tp["Cr"], tp["Dr"], tp["Er"], kx, None if lag is None else lag[1])
        fx_b = fxf * cd - fyf * sd + fxr - c["cd"] * vx * vx.abs()
        fy_b = fxf * sd + fyf * cd + fyr
        mz = lf * (fxf * sd + fyf * cd) - lr * fyr
        dr = mz / self.k2()
        if c["yaw_drag"]:
            dr = dr - tp["yawdrag"] * torch.tanh(r / 0.3)
        return fx_b + r * vy, fy_b - r * vx, dr, fx_b, fxf, fxr, (syf, vnf, syr, vnr), fy_b

    def slips(self, vx, vy, r, delta, vw):
        """Kinematic lateral slips and normalisation speeds of both axles (syf, vnf, syr, vnr)."""
        c = self.cfg; L = c["L"]; lf = L * c["lf_frac"]; lr = L - lf; ve = c["v_eps"]
        cd, sd = torch.cos(delta), torch.sin(delta)
        vfy = vy + lf * r
        vwx_f = vx * cd + vfy * sd; vwy_f = -vx * sd + vfy * cd
        vw_f = self.gamma() * vw + (1.0 - self.gamma()) * vwx_f
        vnf = torch.sqrt(torch.maximum(vw_f * vw_f, vwx_f * vwx_f) + ve * ve)
        vnr = torch.sqrt(torch.maximum(vw * vw, vx * vx) + ve * ve)
        return -vwy_f / vnf, vnf, -(vy - lr * r) / vnr, vnr

    # ------------------------------------------------------------------ actuators
    @staticmethod
    def delayed(u, tau, dt):
        """u: (B, T) sequence on the model grid; returns u(t - tau) by linear interpolation (clamped at the start)."""
        T = u.shape[1]
        k = torch.arange(T, device=u.device, dtype=u.dtype) - tau / dt
        k0 = torch.floor(k).clamp(0, T - 1); w = (k - k0).clamp(0, 1)
        k1 = (k0 + 1).clamp(0, T - 1)
        return u[:, k0.long()] * (1 - w) + u[:, k1.long()] * w

    def steer_seq(self, servo, cond, rid=None):
        """servo: (B, T) command on the model grid (history + horizon). Returns steering angle delta (B, T)."""
        dt = self.cfg["dt"]
        u = self.delayed(servo, self.tau_d(), dt)
        a = 1.0 - torch.exp(-dt / self.tau_s())
        out = [u[:, 0]]
        if self.cfg["steer_rate"]:
            rl = self.s_rate() * dt
            for k in range(1, u.shape[1]):
                step = a * (u[:, k] - out[-1])
                out.append(out[-1] + torch.minimum(torch.maximum(step, -rl), rl))
        else:
            for k in range(1, u.shape[1]):
                out.append(out[-1] + a * (u[:, k] - out[-1]))
        sf = torch.stack(out, 1)
        s0 = self.s0()[cond][:, None] if self.cfg["steer_off_per_cond"] else self.s0()
        if self.cfg["run_trim"] > 0 and rid is not None:
            s0 = s0 + self.trim[rid][:, None]
        x = sf - s0
        return self.sg() * x + self.sc3() * x ** 3

    def meas_to_cg(self, vxm, vym, r):
        ce, se = torch.cos(self.eps()), torch.sin(self.eps())
        vxi = vxm * ce - vym * se; vyi = vxm * se + vym * ce
        return vxi + r * self.y_i(), vyi - r * self.x_i()

    def cg_to_meas(self, vx, vy, r):
        ce, se = torch.cos(self.eps()), torch.sin(self.eps())
        vxi = vx - r * self.y_i(); vyi = vy + r * self.x_i()
        return vxi * ce + vyi * se, -vxi * se + vyi * ce

    # ------------------------------------------------------------------ drivetrain (command mode)
    def duty_of(self, erpm, cur):
        # duty * v_in = 2.67e-4 * erpm + 0.0287 * i  (fit on all runs, sysid/actuators.py), v_in ~ 15.6 V
        return (2.67e-4 * erpm + 0.0287 * cur) / 15.6

    def pid(self, cmd, erpm, sp, integ):
        """One step of the VESC speed controller model. cmd, erpm, sp in ERPM (positive forward).
        Returns the forward-torque current [A], the new ramped setpoint and the new integrator."""
        dt = self.cfg["dt"]
        rate = self.dr_ramp() * dt
        sp = sp + torch.minimum(torch.maximum(cmd - sp, -rate), rate)
        e = sp - erpm
        sg = torch.sign(erpm + 0.1 * sp + 1e-9).detach()          # direction of rotation (of the setpoint at standstill)
        p_raw = sg * self.dr_kp() * e                              # P term as motoring current
        sat = (p_raw > self.dr_plim()) | (p_raw < -self.dr_pbrk())
        pm = torch.minimum(torch.maximum(p_raw, -self.dr_pbrk()), self.dr_plim())
        on = sp.abs() >= self.dr_smin()
        i_new = torch.minimum(torch.maximum(integ + self.dr_ki() * e * dt, -self.dr_imax()), self.dr_imax())
        integ = torch.where(on, torch.where(sat, integ, i_new), torch.zeros_like(integ))
        om = pm + sg * integ
        duty = self.duty_of(erpm, sg * om).abs().clamp(min=0.02)
        om = torch.minimum(torch.maximum(om, -self.dr_regen() / duty), self.dr_imax())
        o_off = torch.minimum(torch.maximum(sg * self.dr_kp0() * e, -self.dr_pb0()), self.dr_plim())
        om = torch.where(on, om, o_off)
        return sg * om, sp, integ

    def thrust(self, cur, vw, kr):
        """Motor force per unit mass at the tire contact. kr = k_erpm / K_REF (inverse wheel-radius ratio)."""
        motoring = (cur * vw) >= 0
        return cur * self.dr_kf() * kr * torch.where(motoring, torch.ones_like(cur), self.dr_kbr() * torch.ones_like(cur))

    # ------------------------------------------------------------------ rollout
    def rollout(self, b, mode="meas", n_hist=None):
        """b: dict of tensors, all (B, T) on the model grid with T = n_hist + H + 1:
             servo, vw_meas (m/s, = erpm / k_erpm0[cond]), erpm (measured, ERPM), cmd (ERPM), cur (A, measured)
           and (B,) cond (long), and the measured state at index n_hist: vxm0, vym0, r0.
        Returns dict of (B, H+1) predictions in the MEASUREMENT frame (IMU point, IMU-derived axes) and the IMU-point pose
        relative to the pose at the window start (x forward of the measured axes at t0)."""
        c = self.cfg; dt = c["dt"]
        n_hist = b["n_hist"] if n_hist is None else n_hist
        cond = b["cond"]; tp = self.tire_params(cond)
        delta = self.steer_seq(b["servo"], cond, b.get("rid"))            # (B, T)
        T = delta.shape[1]; H = T - n_hist - 1
        ks = self.kerpm_scale()[cond]
        vx, vy = self.meas_to_cg(b["vxm0"], b["vym0"], b["r0"]); r = b["r0"]
        a_lt = b.get("ax0", torch.zeros_like(vx)); a_lat = b.get("ay0", torch.zeros_like(vx))
        psi = torch.zeros_like(vx) + self.eps()      # heading of the true vehicle axes relative to the measured x axis at t0
        X = torch.zeros_like(vx); Y = torch.zeros_like(vx)
        # CG position such that the IMU point starts at the origin
        ci, si = torch.cos(psi), torch.sin(psi)
        X = -(ci * self.x_i() - si * self.y_i()); Y = -(si * self.x_i() + ci * self.y_i())
        if mode == "cmd":
            kerpm = self.kerpm0[cond] * ks; kr = kerpm / K_REF
            cmd_d = self.delayed(b["cmd"], self.dr_delay(), dt)
            # Controller states at the window start: the ramp is replayed over the history with the MEASURED erpm (it only
            # depends on the commands); the integrator is set from the measured current at the window start.
            sp = torch.where(cmd_d[:, 0].abs() < 1.0, torch.zeros_like(cmd_d[:, 0]), b["erpm"][:, 0])
            integ = torch.zeros_like(sp)
            for k in range(n_hist):
                cur, sp, integ = self.pid(cmd_d[:, k], b["erpm"][:, k], sp, integ)
            if "cur" in b and self.cfg.get("dr_init_from_cur", True):
                e0 = sp - b["erpm"][:, n_hist]; sg0 = torch.sign(b["erpm"][:, n_hist] + 0.1 * sp + 1e-9)
                pm0 = torch.minimum(torch.maximum(sg0 * self.dr_kp() * e0, -self.dr_pbrk()), self.dr_plim())
                i0 = torch.minimum(torch.maximum(sg0 * (sg0 * b["cur"][:, n_hist] - pm0), -self.dr_imax()), self.dr_imax())
                integ = torch.where(sp.abs() >= self.dr_smin(), i0, torch.zeros_like(i0)).detach()
            vw = b["erpm"][:, n_hist] / kerpm
        lag = None
        if c["relax"]:
            w_init = vw if mode == "cmd" else b["vw_meas"][:, n_hist] / ks
            syf, _, syr, _ = self.slips(vx, vy, r, delta[:, n_hist], w_init)
            lag = (syf, syr)                      # start from the kinematic slip of the measured state
        outs = {k: [] for k in ("vxm", "vym", "r", "x", "y", "psi", "vw", "cur", "fx")}
        alpha_lt = 1.0 - math.exp(-dt / c["tau_lt"])
        for k in range(n_hist, T):
            vxm, vym = self.cg_to_meas(vx, vy, r)
            ci, si = torch.cos(psi), torch.sin(psi)
            outs["vxm"].append(vxm); outs["vym"].append(vym); outs["r"].append(r)
            outs["x"].append(X + ci * self.x_i() - si * self.y_i()); outs["y"].append(Y + si * self.x_i() + ci * self.y_i())
            outs["psi"].append(psi - self.eps())
            if k == T - 1:
                if mode == "cmd":
                    outs["vw"].append(vw); outs["cur"].append(cur)
                else:
                    outs["vw"].append(b["vw_meas"][:, k] / ks)
                break
            d0, d1 = delta[:, k], delta[:, k + 1]; dm = 0.5 * (d0 + d1)
            if mode == "meas":
                w0 = b["vw_meas"][:, k] / ks; w1 = b["vw_meas"][:, k + 1] / ks; wm = 0.5 * (w0 + w1)
                outs["vw"].append(w0)
            else:
                # controller (zero-order hold over the step) + linearly-implicit wheel speed update
                cur, sp, integ = self.pid(cmd_d[:, k], vw * kerpm, sp, integ)
                outs["vw"].append(vw); outs["cur"].append(cur)
                gam = self.gamma()
                fxf, fxr = self.deriv(vx, vy, r, (a_lt, a_lat), d0, vw, tp, lag)[4:6]
                e = 0.05
                fxf2, fxr2 = self.deriv(vx, vy, r, (a_lt, a_lat), d0, vw + e, tp, lag)[4:6]
                ftire = gam * fxf + fxr; dft = ((gam * fxf2 + fxr2) - ftire) / e          # tire reaction on the driveline and d/d(vw)
                fric = (self.dr_f0() * torch.tanh(vw / 0.05) + self.dr_f1() * vw) * kr
                dfric = (self.dr_f1() + self.dr_f0() / 0.05 * (1 - torch.tanh(vw / 0.05) ** 2)) * kr
                rhs = self.thrust(cur, vw, kr) - ftire - fric
                dvw = dt * rhs / (self.dr_mw() * kr * kr + dt * (dft.clamp(min=0.0) + dfric))
                w0 = vw; w1 = vw + dvw; wm = 0.5 * (w0 + w1)
                vw = w1
            # RK4 on (vx, vy, r); with relaxation the lagged lateral slips are held over the step
            acc = (a_lt, a_lat)
            k1 = self.deriv(vx, vy, r, acc, d0, w0, tp, lag)
            k2 = self.deriv(vx + 0.5 * dt * k1[0], vy + 0.5 * dt * k1[1], r + 0.5 * dt * k1[2], acc, dm, wm, tp, lag)
            k3 = self.deriv(vx + 0.5 * dt * k2[0], vy + 0.5 * dt * k2[1], r + 0.5 * dt * k2[2], acc, dm, wm, tp, lag)
            k4 = self.deriv(vx + dt * k3[0], vy + dt * k3[1], r + dt * k3[2], acc, d1, w1, tp, lag)
            outs["fx"].append(k1[3])
            nvx = vx + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            nvy = vy + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            nr = r + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            if self.res is not None:
                ft = torch.stack([vx / 5.0, vy / 2.0, r / 3.0, d0 / 0.4, w0 / 5.0, (w0 - vx) / 2.0, a_lt / 5.0], 1)
                ft = torch.cat([ft, torch.nn.functional.one_hot(cond, 3).to(ft.dtype)], 1)
                o = self.res(ft)
                nvx = nvx + dt * 2.0 * o[:, 0]; nvy = nvy + dt * 2.0 * o[:, 1]; nr = nr + dt * 10.0 * o[:, 2]
            if lag is not None:
                syf, vnf, syr, vnr = self.slips(nvx, nvy, nr, d1, w1)
                lag = (lag[0] + (1.0 - torch.exp(-vnf * dt / tp["sig"])) * (syf - lag[0]),
                       lag[1] + (1.0 - torch.exp(-vnr * dt / tp["sig"])) * (syr - lag[1]))
            # pose: trapezoid with mid heading
            pm = psi + 0.5 * dt * 0.5 * (r + nr)
            vxa = 0.5 * (vx + nvx); vya = 0.5 * (vy + nvy)
            X = X + dt * (vxa * torch.cos(pm) - vya * torch.sin(pm)); Y = Y + dt * (vxa * torch.sin(pm) + vya * torch.cos(pm))
            psi = psi + dt * 0.5 * (r + nr)
            a_lt = a_lt + alpha_lt * (k1[3] - a_lt); a_lat = a_lat + alpha_lt * (k1[7] - a_lat)
            vx, vy, r = nvx, nvy, nr
        return {k: torch.stack(v, 1) for k, v in outs.items() if v}

    def summary(self):
        out = {}
        for name, mod in self.named_children():
            if isinstance(mod, P):
                v = mod().detach().cpu().numpy()
                out[name] = v.tolist() if v.ndim else float(v)
        return out
