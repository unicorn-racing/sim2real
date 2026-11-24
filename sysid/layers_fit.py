"""Layer-wise refit of the single-track model (plan-sim-realism 4.4-1 iii): A1 steering, A2 drivetrain, A3 tires.

    ~/miniforge3/envs/imuchal/bin/python sysid/layers_fit.py --name L_main --out <dir> [--boot SEED] [--threads 1]

The joint fit (`run_all.sh`: c2_do = vehicle + tires + steering together in 'meas' mode, then d_cmd / d2_cmd = drivetrain
on top in 'cmd' mode) lets one layer's error be absorbed by another. Here each layer is fitted on data that does not need
the next layer's model:

A1 steering  servo -> wheel angle (zero, gain, delay, lag, rate limit, per-run trim of the fit runs), from LOW-SPEED
             QUASI-KINEMATIC samples only (0.6 <= vx <= 2.5 m/s, |a_y| < 1.5 m/s^2, |beta| < 0.08, |v_wheel - vx| < 0.2 m/s):
                 r = vx tan(delta) / (L + K_c vx^2)
             with one understeer gradient K_c per tire set as a nuisance (without it the speed-dependent understeer
             is booked as steering gain: the static map of actuators.py reads 1.34-1.44 rad/unit).
A2 drivetrain  cmd_erpm -> VESC loop (ramp, delay, PI, limits) -> motor current -> wheel speed, from the CURRENT and the
             WHEEL SPEED only. The tire reaction on the driveline is not modelled but MEASURED: the longitudinal tire
             force per unit mass = a_x(CG) + aero drag + front lateral force * sin(delta) (front lateral force from the
             measured a_y, lr / L share; delta from A1). The CG kinematics use the nominal IMU extrinsics and the IMU axis
             yaw measured on straights, not the joint fit.
A3 tires + chassis (Pacejka per axle and tire set, kx, open-diff a0, gamma, Iz/m, effective h, IMU lever arm and axis yaw)
             in 'meas' mode (measured wheel speed) with A1 frozen. Same loss, windows and iterations as c2_do.
The combined model (A1 + A2 + A3, nothing refitted jointly) is evaluated exactly like evaluate.py (held-out runs,
2 s windows every 0.25 s, held-out steering trim 0), in 'meas' and in 'cmd' mode.

--boot SEED: the fit runs are resampled with replacement WITHIN each (tire set x grip/slip) group (stratified, so every
replicate keeps all six groups); held-out runs stay the main held-out set.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import fit as F  # noqa: E402
from data import DT, RunSet  # noqa: E402
from model import CONDS, K_REF, STModel  # noqa: E402

FINAL_CFG = {"run_trim": 1, "diff_open": True}
A1_NAMES = ("s0", "sg", "tau_d", "tau_s", "s_rate")
A2_NAMES = ("dr_ramp", "dr_delay", "dr_kp", "dr_ki", "dr_plim", "dr_pbrk", "dr_imax", "dr_regen", "dr_kp0", "dr_pb0", "dr_kf", "dr_kbr", "dr_mw", "dr_f0", "dr_f1")
A3_NAMES = ("Csf", "Cf", "Df", "Ef", "Csr", "Cr", "Dr", "Er", "kx", "k2", "h", "gamma", "a0", "x_i", "y_i", "eps")
NOMINAL_IMU = dict(x_ahead_of_rear_axle=0.254, y_left=-0.041)     # nominal extrinsics (README section 3)
HZ = (0.5, 1.0, 2.0)
GROUPS = ("grip/all", "slip/all", "grip/unsuffixed", "grip/normal", "grip/slick", "slip/unsuffixed", "slip/normal", "slip/slick")


def stratified_boot(fit_runs, seed):
    rng = np.random.default_rng(seed); out = []
    for c in CONDS:
        for k in ("grip", "slip"):
            g = [r for r in fit_runs if C.cond_of(r) == c and C.kind_of(r) == k]
            if g:
                out += list(rng.choice(g, len(g)))
    return out


def set_p(p, v):
    v = torch.as_tensor(v, dtype=torch.float64)
    x = ((v - p.lo) / (p.hi - p.lo)).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():
        p.raw.copy_(torch.log(x) - torch.log1p(-x))


def params_of(model, names):
    return [p for n, p in model.named_parameters() if any(n == f + ".raw" or n == f for f in names)]


def full_seqs(rs, runs, chunk=None, warm=50):
    """Runs as (B, T) tensors on the 100 Hz grid + validity mask + cond / rs-run index per row. With chunk = (length,
    stride) the runs are cut into overlapping chunks; the first `warm` samples of every chunk are masked out (steering
    filter warm-up)."""
    rows = []
    for r in runs:
        n = rs.len[r]; o = rs.off[r]
        if chunk is None:
            rows.append((r, o, n, 0))
        else:
            L, S = chunk
            for s in range(0, max(1, n - warm), S):
                rows.append((r, o + s, min(L, n - s), warm if s > 0 else 0))
    T = max(n for _, _, n, _ in rows)
    idx = torch.zeros(len(rows), T, dtype=torch.long); M = torch.zeros(len(rows), T, dtype=torch.bool)
    for i, (r, o, n, wu) in enumerate(rows):
        idx[i, :n] = torch.arange(o, o + n); idx[i, n:] = o + n - 1; M[i, wu:n] = True
    X = rs.X[idx]
    S_ = {k: X[:, :, rs.ci[k]] for k in rs.ci}
    cond = torch.as_tensor([CONDS.index(C.cond_of(r)) for r, *_ in rows]); rid = torch.as_tensor([rs.runs.index(r) for r, *_ in rows])
    return S_, M, cond, rid


# ---------------------------------------------------------------------------------------------------------------- A1
def a1_mask(S, M, rs, runs):
    vx, vy, r, vw = S["vxm"], S["vym"], S["r"], S["vw_meas"]
    ay = vx * r
    t = S["t"]
    m = M & (vx >= 0.6) & (vx <= 2.5) & (ay.abs() < 1.5) & (torch.atan2(vy, vx).abs() < 0.08) & ((vw - vx).abs() < 0.2) & (t > 1.0)
    return m


def a1_predict(model, K, S, cond, rid):
    """K[:3]: understeer gradient per tire set [rad/(m/s^2)]. With len(K) == 6 (variant 'lag') K[3:] parameterise a
    first-order yaw lag of the low-speed tire slip build-up, tau = ell / vx, ell = 0.5 sigmoid(K[3:]) [m] per tire set;
    the lagged yaw rate starts from the measured one at the chunk start."""
    delta = model.steer_seq(S["servo"], cond, rid)
    L = model.cfg["L"]
    vx = S["vxm"]
    rk = vx * torch.tan(delta) / (L + K[cond][:, None] * vx * vx)
    if len(K) == 3:
        return rk
    ell = 0.5 * torch.sigmoid(K[3:])[cond][:, None]
    a = 1.0 - torch.exp(-model.cfg["dt"] * vx.abs().clamp(min=0.3) / ell)
    out = [S["r"][:, 0]]
    for k in range(1, rk.shape[1]):
        out.append(out[-1] + a[:, k] * (rk[:, k] - out[-1]))
    return torch.stack(out, 1)


def fit_a1(model, rs, runs, iters=300, lr=0.02, log=50, variant="kin", free_steer=True):
    S, M, cond, rid = full_seqs(rs, runs, chunk=(250, 200))
    m = a1_mask(S, M, rs, runs)
    keep = m.any(1)
    S = {k: v[keep] for k, v in S.items()}; M, cond, rid, m = M[keep], cond[keep], rid[keep], m[keep]
    K = torch.zeros(3 if variant == "kin" else 6, dtype=torch.float64)
    if variant == "lag":
        K[3:] = math.log(0.03 / 0.47)                    # ell = 0.03 m to start
    K.requires_grad_(True)
    ps = (params_of(model, A1_NAMES) + [model.trim, K]) if free_steer else [K]
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)) * 0.95 + 0.05)
    t0 = time.time()
    for it in range(iters):
        rh = a1_predict(model, K, S, cond, rid)
        e = (rh - S["r"])[m] / 0.05
        loss = F.huber(e, 4.0).mean() + (1e3 * (model.trim ** 2).mean() if free_steer else 0.0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % log == 0 or it == iters - 1:
            print(f"  A1 it {it:4d} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        rh = a1_predict(model, K, S, cond, rid)
        rms = float(torch.sqrt(((rh - S["r"])[m] ** 2).mean()))
    return K.detach(), dict(n_samples=int(m.sum()), rms_r_fit=rms)


@torch.no_grad()
def eval_a1(model, K, rs, runs, zero_trim=True):
    S, M, cond, rid = full_seqs(rs, runs, chunk=(250, 200))
    m = a1_mask(S, M, rs, runs)
    keep = model.trim.detach().clone()
    if zero_trim:
        model.trim[rid] = 0.0
    rh = a1_predict(model, K, S, cond, rid)
    model.trim.copy_(keep)
    e = (rh - S["r"])[m]
    return dict(n_samples=int(m.sum()), rms_r=float(torch.sqrt((e ** 2).mean())), mean_r=float(e.mean()))


# ---------------------------------------------------------------------------------------------------------------- A2
def axis_yaw_from_straights(rs, runs):
    """IMU axis yaw against the driving direction from straight driving: vy_m = -eps * vx on straights (no tires)."""
    vals = []
    for r in runs:
        o, n = rs.off[r], rs.len[r]; X = rs.X[o:o + n]
        vx, vy, w = X[:, rs.ci["vxm"]], X[:, rs.ci["vym"]], X[:, rs.ci["r"]]
        m = (vx > 1.5) & (w.abs() < 0.05)
        if m.sum() > 50:
            vals.append((-vy[m] / vx[m]).numpy())
    return float(np.median(np.concatenate(vals)))


def measured_load(model, rs, geom):
    """Per-sample longitudinal tire force per unit mass on the driveline, from the measured motion (global 100 Hz array).
    geom: x_i, y_i, eps of the IMU w.r.t. the CG. delta from the (A1) steering model with trim of each run."""
    x_i, y_i, eps = geom["x_i"], geom["y_i"], geom["eps"]
    L = model.cfg["L"]; lr = L * (1 - model.cfg["lf_frac"])
    out = torch.zeros(rs.X.shape[0], dtype=torch.float64)
    with torch.no_grad():
        for run in rs.runs:
            o, n = rs.off[run], rs.len[run]; X = rs.X[o:o + n]
            vxm, vym, r, t = X[:, rs.ci["vxm"]], X[:, rs.ci["vym"]], X[:, rs.ci["r"]], X[:, rs.ci["t"]]
            ce, se = math.cos(eps), math.sin(eps)
            vxi = vxm * ce - vym * se; vyi = vxm * se + vym * ce
            vx = vxi + r * y_i; vy = vyi - r * x_i
            tt = t.numpy()
            ax = torch.as_tensor(np.gradient(vx.numpy(), tt)) - r * vy
            ay = torch.as_tensor(np.gradient(vy.numpy(), tt)) + r * vx
            cond = torch.full((1,), CONDS.index(C.cond_of(run)), dtype=torch.long); rid = torch.full((1,), rs.runs.index(run), dtype=torch.long)
            delta = model.steer_seq(X[None, :, rs.ci["servo"]], cond, rid)[0]
            out[o:o + n] = ax + model.cfg["cd"] * vx * vx.abs() + (lr / L) * ay * torch.tan(delta)
    return out


def a2_rollout(model, b, load):
    """Drivetrain only: VESC loop + wheel equation with the measured tire reaction. Returns vw, cur over the horizon."""
    c = model.cfg; dt = c["dt"]; n_hist = b["n_hist"]
    cond = b["cond"]
    T = b["cmd"].shape[1]
    kerpm = model.kerpm0[cond] * model.kerpm_scale()[cond]; kr = kerpm / K_REF
    cmd_d = model.delayed(b["cmd"], model.dr_delay(), dt)
    sp = torch.where(cmd_d[:, 0].abs() < 1.0, torch.zeros_like(cmd_d[:, 0]), b["erpm"][:, 0])
    integ = torch.zeros_like(sp)
    for k in range(n_hist):
        cur, sp, integ = model.pid(cmd_d[:, k], b["erpm"][:, k], sp, integ)
    e0 = sp - b["erpm"][:, n_hist]; sg0 = torch.sign(b["erpm"][:, n_hist] + 0.1 * sp + 1e-9)
    pm0 = torch.minimum(torch.maximum(sg0 * model.dr_kp() * e0, -model.dr_pbrk()), model.dr_plim())
    i0 = torch.minimum(torch.maximum(sg0 * (sg0 * b["cur"][:, n_hist] - pm0), -model.dr_imax()), model.dr_imax())
    integ = torch.where(sp.abs() >= model.dr_smin(), i0, torch.zeros_like(i0)).detach()
    vw = b["erpm"][:, n_hist] / kerpm
    ov, oc = [], []
    for k in range(n_hist, T):
        cur, sp, integ = model.pid(cmd_d[:, k], vw * kerpm, sp, integ)
        ov.append(vw); oc.append(cur)
        if k == T - 1:
            break
        fric = (model.dr_f0() * torch.tanh(vw / 0.05) + model.dr_f1() * vw) * kr
        dfric = (model.dr_f1() + model.dr_f0() / 0.05 * (1 - torch.tanh(vw / 0.05) ** 2)) * kr
        rhs = model.thrust(cur, vw, kr) - load[:, k] - fric
        vw = vw + dt * rhs / (model.dr_mw() * kr * kr + dt * dfric)
    return dict(vw=torch.stack(ov, 1), cur=torch.stack(oc, 1))


def gather(rs, w, arr, sel=None):
    start = w["start"] if sel is None else w["start"][sel]
    idx = start[:, None] + torch.arange(w["n_hist"] + w["H"] + 1)[None]
    return arr[idx]


def a2_loss(model, rs, w, sel, gid, load):
    b = rs.batch(w, sel)
    out = a2_rollout(model, b, gather(rs, w, load, sel))
    per = 0.0
    for k in ("vw", "cur"):
        e = (out[k] - b["tgt"][k]) / F.SIG[k]
        per = per + F.huber(e).mean(1)
    tot = 0.0
    for g in torch.unique(gid):
        tot = tot + torch.log(per[gid == g].mean() + 1e-3)
    return tot


def fit_a2(model, rs, w, load, iters=300, lr=0.03, bs=8192, seed=0, log=50):
    ps = params_of(model, A2_NAMES)
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)) * 0.95 + 0.05)
    g = torch.Generator().manual_seed(seed); n = len(w["start"]); gid_all = F.group_ids(w, rs); t0 = time.time()
    for it in range(iters):
        sel = torch.randperm(n, generator=g)[:bs] if n > bs else None
        gid = gid_all if sel is None else gid_all[sel]
        l = a2_loss(model, rs, w, sel, gid, load)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(ps, 10.0); opt.step(); sched.step()
        if it % log == 0 or it == iters - 1:
            print(f"  A2 it {it:4d} loss {float(l):.4f} ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def eval_a2(model, rs, w, load, T=1.0):
    b = rs.batch(w); out = a2_rollout(model, b, gather(rs, w, load)); k = int(round(T / DT))
    res = {}
    for q in ("vw", "cur"):
        e = out[q][:, :k + 1] - b["tgt"][q][:, :k + 1]
        res[f"rmse_{q}@{T}"] = torch.sqrt((e * e).mean(1)).numpy()
    return res


# ---------------------------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate_full(model, rs, w, fit_runs, extra_cur=True):
    """evaluate.py on the given windows, held-out trims zeroed. Returns summaries for 'meas' and 'cmd' mode."""
    keep = model.trim.detach().clone()
    for i, r in enumerate(rs.runs):
        if r not in fit_runs:
            model.trim[i] = 0.0
    out = {}
    for mode in ("meas", "cmd"):
        ev = F.evaluate(lambda b: model.rollout(b, mode), rs, w, HZ)
        if mode == "cmd" and extra_cur:
            cur = []
            for i in range(0, len(w["start"]), 4096):
                sel = torch.arange(i, min(len(w["start"]), i + 4096)); b = rs.batch(w, sel); o = model.rollout(b, "cmd"); k = int(round(1.0 / DT))
                e = o["cur"][:, :k + 1] - b["tgt"]["cur"][:, :k + 1]; cur.append(torch.sqrt((e * e).mean(1)).numpy())
            ev["rmse_cur@1.0"] = np.concatenate(cur)
        s, pr = F.summarize(ev, w, rs, HZ)
        out[mode] = dict(summary=s, per_run=pr)
    model.trim.copy_(keep)
    return out


def short(summ, T=1.0, keys=("rmse_vxm", "rmse_vym", "rmse_r", "pos", "yaw")):
    return {g: {k: round(summ[g][f"{k}@{T}"][0], 4) for k in keys if f"{k}@{T}" in summ[g]} for g in ("grip/all", "slip/all") if g in summ}


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--iters_a1", type=int, default=800); ap.add_argument("--iters_a2", type=int, default=300)
    ap.add_argument("--iters_a3", type=int, default=300); ap.add_argument("--stride", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_eval", action="store_true"); ap.add_argument("--a1", default="kin", choices=("kin", "lag"))
    ap.add_argument("--pipeline", default="layered", choices=("layered", "j13a2", "a2only"))
    ap.add_argument("--init", default=None, help="a2only: model.pt whose steering / tires are kept; only A2 is refitted")
    ap.add_argument("--fix_mw", type=float, default=None, help="fix the wheel + driveline inertia / vehicle mass (e.g. from the weighed mass)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    od = os.path.join(a.out, a.name); os.makedirs(od, exist_ok=True)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs)
    fit_main, test_runs = C.split_runs(runs)
    fit_runs = stratified_boot(fit_main, a.boot) if a.boot is not None else list(fit_main)
    cfg = dict(FINAL_CFG); cfg["run_trim"] = len(runs)
    if a.pipeline == "layered":
        cfg["sg_bounds"] = (1.2, 1.8)
    model = STModel(cfg).double()
    free0 = {n for n, p in model.named_parameters() if p.requires_grad}       # what the model itself leaves free
    for p in model.parameters():
        p.requires_grad_(False)
    res = dict(name=a.name, boot=a.boot, a1_variant=a.a1, pipeline=a.pipeline, fit_runs=fit_runs, test_runs=test_runs, cfg=cfg, timing={})
    if a.pipeline == "a2only":
        m0, d0 = F.load_model(a.init)
        fresh = STModel(cfg).double().state_dict()
        model.load_state_dict({k: (fresh[k] if k.startswith("dr_") else v) for k, v in m0.state_dict().items()})   # A2 restarts from the defaults
        for p in model.parameters():
            p.requires_grad_(False)
        K = torch.tensor(json.load(open(os.path.join(os.path.dirname(a.init), "result.json")))["K_understeer"], dtype=torch.float64)
        res["init"] = a.init
        res["A1"] = dict(params={k: model.summary()[k] for k in A1_NAMES}, K_understeer=K.tolist(), note="from --init")
        res["A3"] = dict(params={k: model.summary()[k] for k in A3_NAMES})
    elif a.pipeline == "j13a2":
        # ---- A1 + A3 jointly in 'meas' mode: exactly the c2_do fit of run_all.sh (all non-drivetrain parameters and the
        #      per-run trims free, same windows, loss, iterations, seed), then the drivetrain layer A2 on top.
        t0 = time.time()
        w3 = rs.windows(fit_runs, 100, 50, a.stride)
        ps = [p for n, p in model.named_parameters() if not n.startswith("dr_") and n in free0]
        for p in ps:
            p.requires_grad_(True)
        F.fit(model, rs, w3, "meas", iters=a.iters_a3, lr=0.03, bs=8192, keys=("vxm", "vym", "r"), params=ps, seed=a.seed)
        for p in model.parameters():
            p.requires_grad_(False)
        res["timing"]["A13"] = time.time() - t0
        K, info = fit_a1(model, rs, fit_runs, iters=300, variant=a.a1, free_steer=False)     # low-speed understeer of this model (diagnostic)
        res["A1"] = dict(info, K_understeer=K.tolist(), params={k: model.summary()[k] for k in A1_NAMES}, note="A1 fitted jointly with A3 (c2_do procedure)",
                         heldout=eval_a1(model, K, rs, test_runs), fit=eval_a1(model, K, rs, sorted(set(fit_runs)), zero_trim=False))
        res["A3"] = dict(params={k: model.summary()[k] for k in A3_NAMES})
        print("[A13]", json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 5)) for k, v in model.summary().items() if not k.startswith("dr_")}), flush=True)
    else:
        # ---- A1
        t0 = time.time()
        K, info = fit_a1(model, rs, fit_runs, iters=a.iters_a1, variant=a.a1)
        res["A1"] = dict(info, K_understeer=K.tolist(), params={k: model.summary()[k] for k in A1_NAMES},
                         heldout=eval_a1(model, K, rs, test_runs), fit=eval_a1(model, K, rs, sorted(set(fit_runs)), zero_trim=False))
        res["timing"]["A1"] = time.time() - t0
        print("[A1]", json.dumps(res["A1"]["params"]), "K", np.round(K.numpy(), 4).tolist(), json.dumps(res["A1"]["heldout"]), flush=True)
        for p in model.parameters():
            p.requires_grad_(False)
    # ---- A2
    t0 = time.time()
    eps = axis_yaw_from_straights(rs, sorted(set(fit_runs)))
    lr_ = model.cfg["L"] * (1 - model.cfg["lf_frac"])
    geom = dict(x_i=NOMINAL_IMU["x_ahead_of_rear_axle"] - lr_, y_i=NOMINAL_IMU["y_left"], eps=eps)
    load = measured_load(model, rs, geom)
    w2 = rs.windows(fit_runs, 100, 100, a.stride)
    a2_free = list(A2_NAMES)
    if a.fix_mw is not None:
        set_p(model.dr_mw, a.fix_mw); a2_free.remove("dr_mw"); res["fix_mw"] = a.fix_mw
    for p in params_of(model, a2_free):
        p.requires_grad_(True)
    fit_a2(model, rs, w2, load, iters=a.iters_a2, seed=a.seed)
    for p in model.parameters():
        p.requires_grad_(False)
    w2t = rs.windows(test_runs, 100, 100, 25)
    e2 = eval_a2(model, rs, w2t, load)
    s2, _ = F.summarize(e2, w2t, rs, (1.0,))
    res["A2"] = dict(geom=geom, params={k: model.summary()[k] for k in A2_NAMES},
                     heldout={g: {k: s2[g][k] for k in ("rmse_vw@1.0", "rmse_cur@1.0")} for g in ("grip/all", "slip/all")})
    res["timing"]["A2"] = time.time() - t0
    print("[A2]", json.dumps({k: round(v, 5) for k, v in res["A2"]["params"].items()}), json.dumps(res["A2"]["heldout"]), flush=True)
    torch.save(dict(load=load, geom=geom), os.path.join(od, "a2_load.pt"))
    # ---- A3
    if a.pipeline == "layered":
        t0 = time.time()
        w3 = rs.windows(fit_runs, 100, 50, a.stride)
        ps = params_of(model, A3_NAMES)
        for p in ps:
            p.requires_grad_(True)
        F.fit(model, rs, w3, "meas", iters=a.iters_a3, lr=0.03, bs=8192, keys=("vxm", "vym", "r"), params=ps, seed=a.seed)
        for p in model.parameters():
            p.requires_grad_(False)
        res["A3"] = dict(params={k: model.summary()[k] for k in A3_NAMES})
        res["timing"]["A3"] = time.time() - t0
    res["params"] = model.summary(); res["K_understeer"] = K.tolist()
    res["trim"] = dict(zip(runs, model.trim.detach().numpy().tolist()))
    F.save_model(model, os.path.join(od, "model.pt"), extra=dict(runs=runs, fit_runs=fit_runs, K_understeer=K.tolist(), geom=geom))
    # ---- evaluation (held-out, as evaluate.py)
    if not a.no_eval:
        t0 = time.time()
        w = rs.windows(test_runs, 200, 100, 25)
        ev = evaluate_full(model, rs, w, fit_runs)
        res["eval"] = {m: dict(summary=v["summary"], per_run=v["per_run"]) for m, v in ev.items()}
        res["timing"]["eval"] = time.time() - t0
        for m in ("meas", "cmd"):
            print(f"[{a.name}] held-out {m}:\n" + F.fmt_table(ev[m]["summary"], GROUPS), flush=True)
    json.dump(res, open(os.path.join(od, "result.json"), "w"), indent=1)
    print("done", od, json.dumps(res["timing"]), flush=True)


if __name__ == "__main__":
    main()
