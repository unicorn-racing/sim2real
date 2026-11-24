"""Multi-step rollout fitting (multiple shooting from measured states) and evaluation helpers."""
import json
import math
import os
import time

import numpy as np
import torch

import common as C
from data import DT, RunSet
from model import CONDS, STModel

SIG = dict(vxm=0.10, vym=0.06, r=0.10, vw=0.15, cur=8.0)     # residual scales of the loss [m/s, m/s, rad/s, m/s, A]


def huber(e, d=8.0):
    a = e.abs()
    return torch.where(a < d, 0.5 * e * e, d * (a - 0.5 * d))


def group_weights(w, rs):
    """Per-window weights so that every (condition, grip/slip) group carries the same total weight."""
    kinds = np.array([0 if C.kind_of(r) == "grip" else 1 for r in rs.runs])
    g = w["cond"].cpu().numpy() * 2 + kinds[w["rid"].cpu().numpy()]
    wt = np.zeros(len(g))
    for u in np.unique(g):
        wt[g == u] = 1.0 / (g == u).sum()
    wt = wt / wt.sum() * len(g)
    return torch.as_tensor(wt, device=w["start"].device, dtype=rs.dtype)


def group_ids(w, rs):
    kinds = np.array([0 if C.kind_of(r) == "grip" else 1 for r in rs.runs])
    return torch.as_tensor(w["cond"].cpu().numpy() * 2 + kinds[w["rid"].cpu().numpy()], device=w["start"].device)


def rollout_loss(model, b, mode, gid=None, keys=("vxm", "vym", "r"), skip=0, trim_pen=1e4):
    """Huber loss on the normalised residuals. With gid (group id per window: condition x grip/slip) the total is the
    SUM OF LOGS of the group means, so every group counts by its relative improvement and the large residuals of the
    slip runs do not swamp the small ones of the grip runs."""
    out = model.rollout(b, mode)
    per = 0.0
    for k in keys:
        e = (out[k][:, skip:] - b["tgt"][k][:, skip:out[k].shape[1]]) / SIG[k]
        per = per + huber(e).mean(1)
    if gid is None:
        tot = per.mean()
    else:
        tot = 0.0
        for g in torch.unique(gid):
            tot = tot + torch.log(per[gid == g].mean() + 1e-3)
    if model.cfg["run_trim"] > 0:
        tot = tot + trim_pen * (model.trim ** 2).mean()
    return tot, out


def fit(model, rs, w, mode="meas", iters=400, lr=0.03, bs=2048, keys=("vxm", "vym", "r"), log=50, seed=0, params=None, verbose=True, grouped=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ps = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)) * 0.95 + 0.05)
    n = len(w["start"]); gid = group_ids(w, rs) if grouped else None
    t0 = time.time(); hist = []
    for it in range(iters):
        sel = torch.randperm(n, generator=g)[:bs].to(rs.device) if n > bs else None
        b = rs.batch(w, sel)
        l, _ = rollout_loss(model, b, mode, None if gid is None else (gid if sel is None else gid[sel]), keys)
        opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(ps, 10.0)
        opt.step(); sched.step(); hist.append(float(l))
        if verbose and (it % log == 0 or it == iters - 1):
            print(f"  it {it:4d} loss {np.mean(hist[-log:]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return hist


@torch.no_grad()
def evaluate(model_fn, rs, w, horizons=(0.5, 1.0, 2.0), bs=4096):
    """model_fn(batch) -> dict with vxm, vym, r, x, y, psi (B, H+1). Returns per-window metrics (numpy):
    rmse of vx, vy, r over [0, T] and the position / heading error at T, for every horizon."""
    n = len(w["start"]); res = {}
    for i in range(0, n, bs):
        sel = torch.arange(i, min(n, i + bs), device=rs.device)
        b = rs.batch(w, sel); out = model_fn(b); tg = b["tgt"]
        for T in horizons:
            k = int(round(T / DT))
            if k > w["H"]:
                continue
            for q in ("vxm", "vym", "r"):
                e = out[q][:, :k + 1] - tg[q][:, :k + 1]
                res.setdefault(f"rmse_{q}@{T}", []).append(torch.sqrt((e * e).mean(1)).cpu().numpy())
            pe = torch.hypot(out["x"][:, k] - tg["x"][:, k], out["y"][:, k] - tg["y"][:, k])
            res.setdefault(f"pos@{T}", []).append(pe.cpu().numpy())
            he = (out["psi"][:, k] - tg["psi"][:, k]).abs()
            res.setdefault(f"yaw@{T}", []).append(torch.rad2deg(he).cpu().numpy())
            if "vw" in out and out["vw"].shape[1] > k:
                e = out["vw"][:, :k + 1] - tg["vw"][:, :k + 1]
                res.setdefault(f"rmse_vw@{T}", []).append(torch.sqrt((e * e).mean(1)).cpu().numpy())
    return {k: np.concatenate(v) for k, v in res.items()}


def summarize(res, w, rs, horizons=(0.5, 1.0, 2.0)):
    """Aggregate per-window metrics: per run (RMS over windows for the rmse_* metrics, mean for drift), then
    mean / std across runs for every (kind, cond) group and for kind totals."""
    rid = w["rid"].cpu().numpy(); out = {}
    per_run = {}
    for i, run in enumerate(rs.runs):
        m = rid == i
        if not m.any():
            continue
        per_run[run] = {k: (float(np.sqrt(np.mean(v[m] ** 2))) if k.startswith("rmse") else float(np.mean(v[m]))) for k, v in res.items()}
        per_run[run]["n"] = int(m.sum())
    groups = {}
    for run in per_run:
        kind, cond = C.kind_of(run), C.cond_of(run)
        for g in (f"{kind}/{cond}", f"{kind}/all", "all/all"):
            groups.setdefault(g, []).append(run)
    for g, runs in groups.items():
        out[g] = {"n_runs": len(runs), "n_windows": int(sum(per_run[r]["n"] for r in runs))}
        for k in res:
            v = np.array([per_run[r][k] for r in runs])
            out[g][k] = [float(v.mean()), float(v.std()), float(v.min()), float(v.max())]
    return out, per_run


def fmt_table(summ, groups=("grip/all", "slip/all"), horizons=(0.5, 1.0, 2.0)):
    lines = []
    for g in groups:
        if g not in summ:
            continue
        s = summ[g]
        for T in horizons:
            if f"rmse_vxm@{T}" not in s:
                continue
            lines.append(f"{g:16s} T={T:3.1f}s  vx {s[f'rmse_vxm@{T}'][0]:.3f}±{s[f'rmse_vxm@{T}'][1]:.3f}  vy {s[f'rmse_vym@{T}'][0]:.3f}±{s[f'rmse_vym@{T}'][1]:.3f}"
                         f"  r {s[f'rmse_r@{T}'][0]:.3f}±{s[f'rmse_r@{T}'][1]:.3f}  pos {s[f'pos@{T}'][0]:.3f}±{s[f'pos@{T}'][1]:.3f} m  yaw {s[f'yaw@{T}'][0]:.2f}±{s[f'yaw@{T}'][1]:.2f} deg"
                         f"  (runs {s['n_runs']}, windows {s['n_windows']})")
    return "\n".join(lines)


def save_model(model, path, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(cfg=model.cfg, state=model.state_dict(), summary=model.summary(), extra=extra or {}), path)


def load_model(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    m = STModel(d["cfg"]).double().to(device)
    own = m.state_dict()
    m.load_state_dict({k: v for k, v in d["state"].items() if k in own and own[k].shape == v.shape}, strict=False)
    return m, d
