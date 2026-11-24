"""One fitting experiment: fit the single-track model on a set of runs, evaluate on all runs.

    python exp.py --name pac_all --cfg '{"per_cond": "all"}' [--fit main|grip|slip|all] [--mode meas|cmd] [--iters 500] [--H 100]

Writes out/exp/<name>.pt (model) and out/exp/<name>.json (per-run and grouped metrics, parameters).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import common as C
import fit as F
from data import DT, RunSet
from model import STModel


def calibrate_trim(model, rs, w, runs, mode, iters=60, lr=0.002):
    """Per-run steering trim (1 scalar per run) for runs that were not in the fit: everything else frozen."""
    ids = [rs.runs.index(r) for r in runs]
    keep = model.trim.detach().clone()
    opt = torch.optim.Adam([model.trim], lr=lr)
    for it in range(iters):
        b = rs.batch(w)
        l, _ = F.rollout_loss(model, b, mode, F.group_ids(w, rs))
        opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        new = model.trim.detach().clone(); model.trim.copy_(keep); model.trim[ids] = new[ids]


def run(name, cfg, fit_sel="main", mode="meas", iters=500, H=100, n_hist=50, lr=0.03, bs=2048, stride=20, init=None, threads=8, seed=0,
        keys=None, free=None, eval_modes=None, out_dir=None, boot=None):
    torch.set_num_threads(threads); torch.manual_seed(seed)
    out_dir = out_dir or os.path.join(C.OUT, "exp"); os.makedirs(out_dir, exist_ok=True)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs)
    fit_main, test_main = C.split_runs(runs)
    if fit_sel == "main":
        fit_runs = fit_main
    elif fit_sel == "grip":
        fit_runs = [r for r in fit_main if C.kind_of(r) == "grip"]
    elif fit_sel == "slip":
        fit_runs = [r for r in fit_main if C.kind_of(r) == "slip"]
    elif fit_sel == "all":
        fit_runs = runs
    else:
        fit_runs = fit_sel.split(",")
    test_runs = [r for r in runs if r not in fit_runs]
    if boot is not None:                         # bootstrap over runs (with replacement) for the parameter spread
        rng = np.random.default_rng(boot); fit_runs = list(rng.choice(fit_runs, len(fit_runs)))
    cfg = dict(cfg or {})
    if cfg.get("run_trim"):
        cfg["run_trim"] = len(runs)
    if init:
        model, d0 = F.load_model(init)
        model.cfg.update(cfg)
        m2 = STModel(model.cfg).double(); sd = model.state_dict()
        m2.load_state_dict({k: v for k, v in sd.items() if k in m2.state_dict() and v.shape == m2.state_dict()[k].shape}, strict=False)
        model = m2
    else:
        model = STModel(cfg).double()
    if mode == "cmd":
        n_hist = max(n_hist, 100)
    w_fit = rs.windows(fit_runs, H, n_hist, stride)
    keys = keys or (("vxm", "vym", "r") if mode == "meas" else ("vxm", "vym", "r", "vw"))
    params = None
    if free is not None:      # only these parameter groups are optimised
        params = [p for n, p in model.named_parameters() if any(n.startswith(f) for f in free)]
    t0 = time.time()
    hist = F.fit(model, rs, w_fit, mode, iters=iters, lr=lr, bs=bs, keys=keys, params=params, seed=seed) if iters > 0 else []
    res = dict(name=name, cfg=model.cfg, fit_runs=fit_runs, test_runs=test_runs, mode=mode, iters=iters, H=H, loss=hist[-20:], fit_time_s=time.time() - t0,
               params=model.summary())
    # --- evaluation on all runs, 2 s horizon
    w_all = rs.windows(runs, 200, n_hist, 25)
    for em in (eval_modes or [mode]):
        if model.cfg["run_trim"] and test_runs:
            w_cal = rs.windows(test_runs, H, n_hist, stride)
            ev0 = F.evaluate(lambda b: model.rollout(b, em), rs, w_all); s0, pr0 = F.summarize(ev0, w_all, rs)
            res[f"eval_{em}_notrim"] = dict(per_run=pr0)
            calibrate_trim(model, rs, w_cal, test_runs, em)
        ev = F.evaluate(lambda b: model.rollout(b, em), rs, w_all); s, pr = F.summarize(ev, w_all, rs)
        res[f"eval_{em}"] = dict(per_run=pr)
        for tag, rr in (("test", test_runs), ("fit", fit_runs)):
            m = np.isin(w_all["rid"].numpy(), [rs.runs.index(r) for r in rr])
            if m.any():
                wsub = dict(w_all); sel = torch.as_tensor(np.where(m)[0])
                wsub.update(start=w_all["start"][sel], cond=w_all["cond"][sel], rid=w_all["rid"][sel])
                ss, _ = F.summarize({k: v[m] for k, v in ev.items()}, wsub, rs)
                res[f"eval_{em}"][tag] = ss
                print(f"[{name}] mode={em} {tag} runs:\n" + F.fmt_table(ss, groups=("grip/all", "slip/all", "grip/unsuffixed", "grip/normal", "grip/slick", "slip/unsuffixed", "slip/normal", "slip/slick")), flush=True)
    res["trim"] = dict(zip(runs, model.trim.detach().numpy().tolist())) if model.cfg["run_trim"] else {}
    res["params"] = model.summary()
    F.save_model(model, os.path.join(out_dir, name + ".pt"), extra=dict(runs=runs, fit_runs=fit_runs))
    json.dump(res, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
    print(f"[{name}] params: " + json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 5)) for k, v in res["params"].items() if not k.startswith("dr_") or mode == "cmd"}), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--cfg", default="{}"); ap.add_argument("--fit", default="main")
    ap.add_argument("--mode", default="meas"); ap.add_argument("--iters", type=int, default=500); ap.add_argument("--H", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.03); ap.add_argument("--bs", type=int, default=2048); ap.add_argument("--init", default=None)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--free", default=None)
    ap.add_argument("--eval_modes", default=None); ap.add_argument("--stride", type=int, default=40); ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--keys", default=None)
    a = ap.parse_args()
    run(a.name, json.loads(a.cfg), a.fit, a.mode, a.iters, a.H, lr=a.lr, bs=a.bs, init=a.init, threads=a.threads, seed=a.seed,
        free=a.free.split(",") if a.free else None, eval_modes=a.eval_modes.split(",") if a.eval_modes else None, stride=a.stride, boot=a.boot,
        keys=tuple(a.keys.split(",")) if a.keys else None)
