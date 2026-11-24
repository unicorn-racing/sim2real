"""Bootstrap of the layered model, parameter CIs / covariance, identifiability, domain-randomization ranges
(plan-sim-realism 4.4-1 iv).

    # 1. refits (runs resampled with replacement within each tire-set x grip/slip group), N in parallel, 1 thread each
    python sysid/bootstrap.py run --out <dir> --n 24 --jobs 12 [--a1 kin|lag]
    # 2. aggregate: CIs, correlations, weak directions, local Fisher of the final model, per-run friction scale,
    #    battery sag, randomization.yaml, sysid/out/vehicle_params_v2.yaml (new file)
    python sysid/bootstrap.py aggregate --out <dir> --final <dir>/layers/L_main

Bootstrap replicates are full layered pipelines (layers_fit.py --boot i): A1, A2, A3 refitted on the resampled runs.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import fit as F  # noqa: E402
import layers_fit as LF  # noqa: E402
from data import DT, RunSet  # noqa: E402
from model import CONDS  # noqa: E402

PY = sys.executable


# ---------------------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    os.makedirs(os.path.join(a.out, "layers"), exist_ok=True); os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    todo = [i for i in range(1, a.n + 1) if not os.path.exists(os.path.join(a.out, "layers", f"{a.prefix}{i:02d}", "result.json"))]

    def one(i):
        log = os.path.join(a.out, "logs", f"{a.prefix}{i:02d}.log")
        c = [PY, os.path.join(HERE, "layers_fit.py"), "--name", f"{a.prefix}{i:02d}", "--out", os.path.join(a.out, "layers"), "--boot", str(i), "--threads", "1",
             "--a1", a.a1, "--pipeline", a.pipeline]
        t0 = time.time()
        with open(log, "w") as f:
            r = subprocess.run(["/usr/bin/time", "-v"] + c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        print(f"{a.prefix}{i:02d} exit {r.returncode} {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, todo))


# ---------------------------------------------------------------------------------------------------------------- helpers
def flat(params, names):
    out = {}
    for n in names:
        v = np.atleast_1d(params[n])
        if len(v) == 1:
            out[n] = float(v[0])
        else:
            for i, c in enumerate(CONDS[:len(v)]):
                out[f"{n}[{c}]"] = float(v[i])
    return out


def derived(p):
    """Physically readable combinations (per tire set): peak friction front/rear, axle balance, small-slip stiffness."""
    out = {}
    lf_frac = 0.15875 / 0.3302
    for i, c in enumerate(CONDS):
        Df, Dr = p["Df"][i], p["Dr"][i]
        out[f"mu_peak_mean[{c}]"] = lf_frac * Dr + (1 - lf_frac) * Df          # static-load weighted (front carries lr / L)
        out[f"mu_peak_front_minus_rear[{c}]"] = Df - Dr
        out[f"stiff_mean[{c}]"] = 0.5 * (p["Csf"][i] + p["Csr"][i])
        out[f"stiff_front_over_rear[{c}]"] = p["Csf"][i] / p["Csr"][i]
    out["steer_delay_plus_lag"] = p["tau_d"] + p["tau_s"]
    out["Iz"] = p["k2"] * 4.8
    return out


# ---------------------------------------------------------------------------------------------------------------- local Fisher
def residual_fn(model, rs, w, mode, keys=("vxm", "vym", "r")):
    b = rs.batch(w)

    def f():
        with torch.no_grad():
            out = model.rollout(b, mode)
            return torch.cat([((out[k] - b["tgt"][k][:, :out[k].shape[1]]) / F.SIG[k]).flatten() for k in keys]).numpy()
    return f


def a2_residual_fn(model, rs, w, load):
    b = rs.batch(w); ld = LF.gather(rs, w, load)

    def f():
        with torch.no_grad():
            out = LF.a2_rollout(model, b, ld)
            return torch.cat([((out[k] - b["tgt"][k]) / F.SIG[k]).flatten() for k in ("vw", "cur")]).numpy()
    return f


ADDITIVE = {"Ef": 1.0, "Er": 1.0, "x_i": 0.01, "y_i": 0.01, "eps": 0.01}   # can be ~0 or negative: step in these units


def fisher(model, names, resid, h=2e-3):
    """J = d resid / d log(param) by central differences (physical value scaled by exp(+-h)); for the parameters in
    ADDITIVE d resid / d(param / unit) instead (additive step h * unit). Returns entries, JtJ, SSE."""
    entries, cols = [], []
    for n in names:
        p = getattr(model, n); v0 = p().detach().clone()
        for i in range(v0.numel()):
            vv = v0.clone().reshape(-1)
            if n not in ADDITIVE and abs(float(vv[i])) < 1e-9:
                continue
            outs = []
            for s in (+1, -1):
                v = vv.clone(); v[i] = vv[i] + s * h * ADDITIVE[n] if n in ADDITIVE else vv[i] * math.exp(s * h)
                LF.set_p(p, v.reshape(v0.shape)); outs.append(resid())
            LF.set_p(p, v0)
            cols.append((outs[0] - outs[1]) / (2 * h))
            entries.append(n if v0.numel() == 1 else f"{n}[{CONDS[i]}]")
    J = np.stack(cols, 1)
    return entries, J.T @ J, float(np.sum(resid() ** 2))


def weak_directions(entries, JtJ, n_dir=6, sse=None, n_res=None):
    lam, V = np.linalg.eigh(JtJ)
    s2 = (sse / max(n_res - len(entries), 1)) if sse is not None else 1.0       # residual variance (white approximation)
    out = []
    for j in range(min(n_dir, len(lam))):
        v = V[:, j]; top = np.argsort(-np.abs(v))[:5]
        out.append(dict(eigval=float(lam[j]), sd_log=float(np.sqrt(s2 / max(lam[j], 1e-30))),
                        loadings={entries[k]: round(float(v[k]), 3) for k in top}))
    cond = float(lam[-1] / max(lam[0], 1e-30))
    se = np.sqrt(np.diag(np.linalg.pinv(JtJ)) * s2)          # marginal sd of log(param), white residuals
    return out, cond, {e: float(x) for e, x in zip(entries, se)}


# ---------------------------------------------------------------------------------------------------------------- per-run friction
def per_run_mu(model, rs, runs, iters=120, lr=0.01):
    """Whole-curve friction scale (D front and rear multiplied with B kept, so the stiffness scales with it) and steering
    trim per run, all other parameters frozen, 'meas' mode, all runs. Also a saturation indicator per run (share of
    samples whose |a| exceeds 0.6 of the tire set's static-load peak friction)."""
    n = len(rs.runs)
    logmu = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    orig_trim = model.trim
    trimP = torch.nn.Parameter(orig_trim.detach().clone())
    model.trim = trimP                                  # replace the registered parameter; steer_seq reads self.trim
    orig_tp = model.tire_params
    state = {}

    def tp(cond):
        out = dict(orig_tp(cond)); s = torch.exp(logmu)[state["rid"]]
        out["Df"] = out["Df"] * s; out["Dr"] = out["Dr"] * s          # Bf, Br already computed: kept
        return out
    model.tire_params = tp
    w = rs.windows(runs, 100, 50, 40)
    opt = torch.optim.Adam([logmu, trimP], lr=lr)
    try:
        for it in range(iters):
            b = rs.batch(w); state["rid"] = b["rid"]
            out = model.rollout(b, "meas")
            per = 0.0
            for k in ("vxm", "vym", "r"):
                e = (out[k] - b["tgt"][k][:, :out[k].shape[1]]) / F.SIG[k]
                per = per + F.huber(e).mean(1)
            loss = per.mean() + 1e3 * (trimP ** 2).mean() + 10.0 * (logmu ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 40 == 0 or it == iters - 1:
                print(f"  mu it {it} loss {float(loss):.4f}", flush=True)
    finally:
        del model.tire_params
        trim_fit = trimP.detach().clone(); model.trim = orig_trim
    sat = {}
    Dm = {c: 0.5 * (model.Df()[i] + model.Dr()[i]).item() for i, c in enumerate(CONDS)}
    for r in runs:
        o, nn_ = rs.off[r], rs.len[r]; X = rs.X[o:o + nn_]
        ay = (X[:, rs.ci["vxm"]] * X[:, rs.ci["r"]]).abs().numpy(); ax = np.abs(X[:, rs.ci["ax"]].numpy())
        sat[r] = float(np.mean(np.hypot(ay, ax) > 0.6 * Dm[C.cond_of(r)] * C.G))
    sgv = model.sg().item()
    return {r: dict(mu_scale=float(torch.exp(logmu[i])), trim_deg=float(np.degrees(trim_fit[i].item() * sgv)), sat=sat.get(r, 0.0))
            for i, r in enumerate(rs.runs) if r in runs}


# ---------------------------------------------------------------------------------------------------------------- battery
def battery(runs):
    out = {}
    for r in runs:
        d = C.load(r); v, i, e = d["v_in"], d["i_in"], np.abs(d["erpm"])
        rest_m = (np.abs(i) < 0.3) & (e < 50)
        rest = float(np.median(v[rest_m])) if rest_m.sum() > 20 else float(np.percentile(v, 95))
        m = np.abs(i) > 2
        R = float("nan")
        if m.sum() > 100:
            A = np.c_[np.ones(m.sum()), i[m]]; co = np.linalg.lstsq(A, v[m], rcond=None)[0]; R = float(-co[1])
        out[r] = dict(rest_V=rest, min_V=float(np.percentile(v, 0.5)), sag_V=float(rest - np.percentile(v, 0.5)), R_ohm=R, i_in_max_A=float(np.percentile(i, 99.5)))
    return out


# ---------------------------------------------------------------------------------------------------------------- aggregate
def cmd_aggregate(a):
    torch.set_num_threads(a.threads)
    res = {}
    files = sorted(glob.glob(os.path.join(a.out, "layers", f"{a.prefix}[0-9][0-9]", "result.json")))
    reps = [json.load(open(f)) for f in files]
    if a.require_run:
        reps = [r for r in reps if a.require_run in r["fit_runs"]]
        print(f"replicates containing {a.require_run}: {len(reps)} of {len(files)}", flush=True)
    final = json.load(open(os.path.join(a.final, "result.json")))
    names = list(LF.A1_NAMES) + list(LF.A2_NAMES) + list(LF.A3_NAMES)
    lay = {n: "A1" for n in LF.A1_NAMES}; lay.update({n: "A2" for n in LF.A2_NAMES}); lay.update({n: "A3" for n in LF.A3_NAMES})
    P0 = flat(final["params"], names); P0.update(derived(final["params"]))
    for i, c in enumerate(CONDS):
        P0[f"K_understeer[{c}]"] = final["K_understeer"][i]
    B = []
    for r in reps:
        p = flat(r["params"], names); p.update(derived(r["params"]))
        for i, c in enumerate(CONDS):
            p[f"K_understeer[{c}]"] = r["K_understeer"][i]
        B.append(p)
    keys = list(P0)
    M = np.array([[b[k] for k in keys] for b in B])
    stats = {}
    for j, k in enumerate(keys):
        x = M[:, j]
        stats[k] = dict(layer=lay.get(k.split("[")[0], "derived"), value=P0[k], boot_mean=float(x.mean()), boot_std=float(x.std(ddof=1)),
                        ci95=[float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))], cv=float(x.std(ddof=1) / max(abs(x.mean()), 1e-12)))
    # correlations of the raw parameters (not the derived ones)
    raw = [k for k in keys if k.split("[")[0] in names or k.startswith("K_understeer")]
    Mr = np.array([[b[k] for k in raw] for b in B])
    sd = Mr.std(0, ddof=1); ok = sd > 1e-12
    Z = (Mr[:, ok] - Mr[:, ok].mean(0)) / sd[ok]
    R = np.corrcoef(Z.T); rk = [k for k, o in zip(raw, ok) if o]
    pairs = []
    for i in range(len(rk)):
        for j in range(i + 1, len(rk)):
            if abs(R[i, j]) > 0.8:
                pairs.append(dict(a=rk[i], b=rk[j], rho=float(R[i, j])))
    pairs.sort(key=lambda d: -abs(d["rho"]))
    res["n_boot"] = len(reps); res["n_files"] = len(files); res["require_run"] = a.require_run; res["stats"] = stats; res["corr_pairs_abs_gt_0.8"] = pairs
    res["corr"] = dict(keys=rk, R=R.tolist())
    cov = np.cov(Mr[:, ok].T, ddof=1); res["cov"] = dict(keys=rk, C=cov.tolist())
    # held-out metric spread over replicates
    hm = {}
    for mode in ("meas", "cmd"):
        for g in ("grip/all", "slip/all"):
            for k in ("rmse_vxm@1.0", "rmse_vym@1.0", "rmse_r@1.0", "pos@1.0", "pos@2.0"):
                v = [r["eval"][mode]["summary"][g][k][0] for r in reps if "eval" in r]
                hm[f"{mode} {g} {k}"] = dict(final=final["eval"][mode]["summary"][g][k][0], boot_mean=float(np.mean(v)), boot_std=float(np.std(v, ddof=1)),
                                             min=float(np.min(v)), max=float(np.max(v)))
    res["heldout_spread"] = hm
    # ---- local Fisher of the final model, per layer
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs)
    fit_runs, test_runs = C.split_runs(runs)
    model, d = F.load_model(os.path.join(a.final, "model.pt"))
    rng = np.random.default_rng(0)
    w3 = rs.windows(fit_runs, 100, 50, 40)
    sel = torch.as_tensor(np.sort(rng.choice(len(w3["start"]), min(800, len(w3["start"])), replace=False)))
    w3s = dict(w3); w3s.update(start=w3["start"][sel], cond=w3["cond"][sel], rid=w3["rid"][sel])
    fz = {}
    t0 = time.time()
    rf = residual_fn(model, rs, w3s, "meas")
    ent, JtJ, sse = fisher(model, list(LF.A3_NAMES), rf)
    wd, cnd, se = weak_directions(ent, JtJ, 8, sse, len(rf()))
    fz["A3"] = dict(entries=ent, weakest=wd, condition_number=cnd, sd_log_marginal=se)
    print("fisher A3", time.time() - t0, flush=True)
    ld = torch.load(os.path.join(a.final, "a2_load.pt"), weights_only=False)["load"]
    w2 = rs.windows(fit_runs, 100, 100, 40)
    sel = torch.as_tensor(np.sort(rng.choice(len(w2["start"]), min(800, len(w2["start"])), replace=False)))
    w2s = dict(w2); w2s.update(start=w2["start"][sel], cond=w2["cond"][sel], rid=w2["rid"][sel])
    rf2 = a2_residual_fn(model, rs, w2s, ld)
    ent2, JtJ2, sse2 = fisher(model, [n for n in LF.A2_NAMES], rf2)
    wd2, cnd2, se2 = weak_directions(ent2, JtJ2, 6, sse2, len(rf2()))
    fz["A2"] = dict(entries=ent2, weakest=wd2, condition_number=cnd2, sd_log_marginal=se2)
    # the same Fisher for the steering parameters inside the full 'meas' rollout (how the vehicle data constrain them)
    ent1, JtJ1, sse1 = fisher(model, list(LF.A1_NAMES), rf)
    wd1, cnd1, se1 = weak_directions(ent1, JtJ1, 4, sse1, len(rf()))
    fz["A1_in_vehicle_rollout"] = dict(entries=ent1, weakest=wd1, condition_number=cnd1, sd_log_marginal=se1)
    res["fisher"] = fz
    print("fisher done", time.time() - t0, flush=True)
    # ---- per-run friction scale and steering trim (all runs), battery
    mu = per_run_mu(model, rs, runs)
    res["per_run_mu"] = mu
    mus = {}
    for c in CONDS:
        v = [x["mu_scale"] for r, x in mu.items() if C.cond_of(r) == c and x["sat"] > 0.05]
        va = [x["mu_scale"] for r, x in mu.items() if C.cond_of(r) == c]
        mus[c] = dict(n_saturating=len(v), std=float(np.std(v, ddof=1)) if len(v) > 1 else None, min=float(np.min(v)) if v else None, max=float(np.max(v)) if v else None,
                      all_runs_std=float(np.std(va, ddof=1)), all_runs_min=float(np.min(va)), all_runs_max=float(np.max(va)))
    res["friction_spread"] = mus
    tr = np.array([x["trim_deg"] for x in mu.values()])
    res["steer_zero_spread_deg"] = dict(std=float(tr.std(ddof=1)), min=float(tr.min()), max=float(tr.max()))
    bat = battery(runs); res["battery"] = bat
    json.dump(res, open(os.path.join(a.out, f"bootstrap{a.tag}.json"), "w"), indent=1)
    if not a.no_randomization:
        write_randomization(a, res, final)
    tables(a, res)
    figs(a, res, keys, M)


def write_randomization(a, res, final):
    import yaml
    S = res["stats"]
    lat = json.load(open(os.path.join(a.out, "latency.json"))) if os.path.exists(os.path.join(a.out, "latency.json")) else None

    from model import STModel
    bounds = {n: (p.lo, p.hi) for n, p in STModel({"run_trim": 1, "diff_open": True}).named_children() if hasattr(p, "lo")}

    def rng_of(k, weak):
        s = S[k]; lo, hi = s["ci95"]; v = s["value"]
        lo, hi = min(lo, v), max(hi, v)
        if hi - lo < 4 * s["boot_std"]:                      # at least +-2 sd wide
            c = 0.5 * (lo + hi); lo, hi = c - 2 * s["boot_std"], c + 2 * s["boot_std"]
        if weak:                                             # weakly identified: 1.5x wider about the interval centre
            c = 0.5 * (lo + hi); lo, hi = c - 0.75 * (hi - lo), c + 0.75 * (hi - lo)
        b = bounds.get(k.split("[")[0])
        if b:
            lo, hi = max(lo, b[0]), min(hi, b[1])
        return [float(min(lo, v)), float(max(hi, v))]
    # local Fisher: parameters without information (a null direction, or sd(log) > 1) keep their start value in every refit, so the
    # bootstrap spread says nothing about them
    noinfo, fsd = set(), {}
    for f in res.get("fisher", {}).values():
        fsd.update(f["sd_log_marginal"])
        for d in f["weakest"]:
            for k, l in d["loadings"].items():
                if abs(l) > 0.9 and (d["eigval"] < 1e-6 or d["sd_log"] > 1.0):
                    noinfo.add(k)
    ident = lambda k: S[k]["cv"] < 0.1 and fsd.get(k, 0.0) < 0.3 and k not in noinfo
    params = {}
    for k, s in S.items():
        if s["layer"] == "derived":
            continue
        weak = not ident(k)
        r = rng_of(k, weak); src_ = "bootstrap 95 % interval widened to contain the nominal value and >= +-2 sd; x1.5 where not identified; clipped to the model bounds"
        if k in noinfo:
            b = bounds.get(k.split("[")[0], (-np.inf, np.inf))
            r = [float(max(b[0], 0.5 * min(r[0], s["value"]))), float(min(b[1], 3.0 * max(r[1], s["value"])))]
            src_ = "NO information in the data (local Fisher null direction / never active): wide range, half to 3x the fitted values, clipped to the model bounds"
        params[k] = dict(nominal=round(s["value"], 6), range=[round(x, 6) for x in r], dist="uniform",
                         layer=s["layer"], boot_cv=round(s["cv"], 4), fisher_sd_log=round(fsd[k], 4) if k in fsd else None, identified=not weak, source=src_)
    reps = sorted(glob.glob(os.path.join(a.out, "layers", f"{getattr(a, 'prefix', 'B')}[0-9][0-9]", "model.pt")))
    if res.get("require_run"):
        reps = [p for p in reps if res["require_run"] in json.load(open(os.path.join(os.path.dirname(p), "result.json")))["fit_runs"]]
    fr = res["friction_spread"]; bat = res["battery"]
    rest = np.array([b["rest_V"] for b in bat.values()]); sag = np.array([b["sag_V"] for b in bat.values()]); Rr = np.array([b["R_ohm"] for b in bat.values() if np.isfinite(b["R_ohm"]) and b["R_ohm"] > 0])
    out = dict(
        meta=dict(created=time.strftime("%Y-%m-%d %H:%M"), model=os.path.abspath(a.final), n_boot=res["n_boot"], n_refits_total=res["n_files"],
                  screening=(f"only refits whose resampled runs contain {res.get('require_run')} (the only fit run that reaches the normal tires' friction limit; "
                             "without it the refits land in a low-friction mode that the held-out slip runs reject)") if res.get("require_run") else "none",
                  data="Learning_based_io 2026-11-11 (one afternoon, one car, one floor): ranges are 'that day' ranges, not a second session",
                  how="layered refit (A1 steering, A2 drivetrain, A3 tires) bootstrapped over runs (stratified by tire set x grip/slip); "
                      "ranges from the bootstrap spread; explicit ranges for floor friction, battery, steering zero and latency"),
        explicit=dict(
            floor_friction_scale={c: dict(nominal=1.0, range=[round(1 - 2 * (v["std"] or v["all_runs_std"]), 4), round(1 + 2 * (v["std"] or v["all_runs_std"]), 4)],
                                          dist="uniform", applies_to="whole tire curve (D front and rear, stiffness with it)",
                                          per_run_min_max=[v["min"], v["max"]], n_saturating_runs=v["n_saturating"],
                                          source="per-run friction scale fitted with everything else frozen; runs where > 5 % of samples exceed 0.6 of the peak") for c, v in fr.items()},
            battery=dict(rest_voltage_V=dict(range=[round(float(rest.min()), 2), round(float(rest.max()), 2)], dist="uniform"),
                         internal_resistance_ohm=dict(nominal=round(float(np.median(Rr)), 4), range=[round(float(np.percentile(Rr, 10)), 4), round(float(np.percentile(Rr, 90)), 4)]),
                         sag_under_load_V=dict(range=[round(float(np.percentile(sag, 10)), 2), round(float(np.percentile(sag, 90)), 2)]),
                         use="v_in = V_rest - R * i_in; the model uses v_in only in the duty estimate (regen limit) and, in a simulator, in the duty/back-EMF top-speed limit",
                         source="VESC v_in / i_in of the 38 runs (0.1 V resolution)"),
            steering_zero_deg=dict(nominal=0.0, std=round(res["steer_zero_spread_deg"]["std"], 3), range=[round(res["steer_zero_spread_deg"]["min"], 3), round(res["steer_zero_spread_deg"]["max"], 3)],
                                   dist="normal", source="per-run trim fitted with the final model (all 38 runs); RacingSim option --steer-zero-std-deg"),
        ),
        how_to_sample=("The A3 (tire / chassis) parameters are strongly correlated (e.g. front and rear stiffness of the normal tires rho +0.98, front and "
                       "rear peak friction +0.96, see bootstrap.json corr). Independent uniform draws from the per-parameter ranges below create combinations "
                       "the data reject. Draw instead (a) one whole refit set from `replicates` (each a sysid model.pt), or (b) a multivariate normal "
                       "with `cov` of bootstrap.json, and add the explicit knobs (floor friction, steering zero, latency, battery) independently. "
                       "The per-parameter ranges are for reporting and for single-parameter sensitivity tests."),
        replicates=reps,
        parameters=params,
    )
    out["explicit"]["wheel_inertia_and_thrust"] = dict(
        note=("flat direction: thrust per amp (dr_kf) and wheel + driveline inertia / mass (dr_mw) trade off (bootstrap rho +0.84); only kf / (1 + mw) is "
              "well determined (%.4f). The drivetrain layer A2 (current + wheel speed with the measured load) puts mw at %.3f, which with the motor-current "
              "m_eff of 5.3 kg implies a 4.2 kg car; the user-weighed 4.8 kg implies mw = 0.103 (refit with mw fixed: kf 0.1437, held-out grip vx 0.077 "
              "instead of 0.070 m/s, yaw and position unchanged)." % (final["params"]["dr_kf"] / (1 + final["params"]["dr_mw"]), final["params"]["dr_mw"])),
        mw_range=[0.10, round(max(0.32, S["dr_mw"]["ci95"][1]), 3)], kf_rule="kf = %.4f * (1 + mw)" % (final["params"]["dr_kf"] / (1 + final["params"]["dr_mw"])),
        dist="uniform in mw, kf from the rule", second_day_check="partly: a coast-down / launch on a weighed car with the wheels lifted would separate them (no real coast-down exists in any recording: the VESC speed loop is always active and command 0 brakes)")
    out["explicit"]["floor_friction_scale"]["caveat"] = ("for the normal tires the per-run scale mixes floor / run variation with model error in high-grip drifting "
                                                        "(spin_normal_1 0.78, spin_normal_2 0.88; the model's known weak spot), so its range is an upper bound")
    out["explicit"]["steering_zero_deg"]["caveat"] = ("fitted together with the per-run friction scale on all 38 runs; the donut runs pull the zero to -1.0..-1.6 deg "
                                                     "(the README's 0.40 deg is the std of the pac_cmd trims). Use 0.4-0.66 deg std.")
    if lat:
        b = lat["b_servo_events"]; t2 = lat["a_erpm_two_sample"]
        out["explicit"]["latency"] = dict(
            steering_dead_time_s=dict(nominal=round(final["params"]["tau_d"], 4), range=[round(min(0.045, final["params"]["tau_d"] - 0.01), 4), round(max(0.070, final["params"]["tau_d"] + 0.01), 4)], dist="uniform",
                                      source="fit + servo-step events (yaw onset, real car 6.5 ms earlier than the model on the 10 ms grid, which itself is 4.6 ms late)"),
            drive_command_delay_s=dict(nominal=0.003, range=[0.0, 0.010], dist="uniform",
                                       source="cmd_erpm steps -> VESC current: onset %.1f ms (instantaneous) / %.1f ms (averaged reading)" % (t2["d_inst_ms"]["median"], t2["d_avg_ms"]["median"])),
            vesc_state_rate_hz=50, vesc_state_phase_after_command_s=0.0042,
            imu_relative_offsets_s=dict(range=[-0.001, 0.001], source="gyro alignment MicroStrain 3DM-GX5-25 / Livox / VESC IMU, header time"),
            glim_gt_header_offset_s=dict(nominal=round(-lat["d_glim"]["gt_th"]["median"] / 1e3, 4), source="GLIM pose at header t describes the IMU at t + this"),
            not_in_data="scan -> stack -> command latency: the 11-11 laps were stack-driven (mux nav_1) but nav_1 is stamped at publish, so it is not readable from headers")
    # what a second recording day (e.g. Dataset/roboracer_ifac_0807, same car) could check, if it has VESC commands and a GT
    day2 = dict(floor_friction_scale="yes if the floor differs: per-run friction scale with the same tire set (needs the tire set to be known)",
                battery="yes: rest voltage, sag and R from VESC v_in / i_in of that day",
                steering_zero_deg="yes: day-to-day zero (that session's stack used a servo offset of 0.50; the mechanical zero must be re-fitted, not taken from the config)",
                latency="partly: command -> VESC and servo -> yaw-rate events if commands are recorded; scan -> command only with stack-internal stamps")
    for k, v in day2.items():
        if k in out["explicit"]:
            out["explicit"][k]["second_day_check"] = v
    for k, p in params.items():
        p["second_day_check"] = ("yes (tires/chassis held-out test; tire sets must match)" if p["layer"] == "A3" else
                                 "yes (current + wheel speed, any driving)" if p["layer"] == "A2" else "yes (steering events, low-speed laps)")
    yaml.safe_dump(out, open(os.path.join(a.out, "randomization.yaml"), "w"), sort_keys=False, default_flow_style=None, width=160)
    print("wrote randomization.yaml", flush=True)


def tables(a, res):
    S = res["stats"]
    L = ["| layer | parameter | final | boot mean | boot sd | 95 % interval | cv |", "|---|---|---|---|---|---|---|"]
    for k, s in S.items():
        L.append(f"| {s['layer']} | {k} | {s['value']:.4g} | {s['boot_mean']:.4g} | {s['boot_std']:.3g} | [{s['ci95'][0]:.4g}, {s['ci95'][1]:.4g}] | {s['cv']:.3f} |")
    md = f"### Bootstrap of {os.path.basename(os.path.abspath(a.final))} ({res['n_boot']} of {res['n_files']} refits{', only those whose resampled runs contain ' + a.require_run if a.require_run else ''}; runs resampled within tire set x grip/slip)\n\n" + "\n".join(L)
    md += "\n\n### Strongly correlated parameter pairs (|rho| > 0.8 over the refits)\n\n| a | b | rho |\n|---|---|---|\n" + "\n".join(f"| {p['a']} | {p['b']} | {p['rho']:+.2f} |" for p in res["corr_pairs_abs_gt_0.8"][:40])
    md += "\n\n### Held-out errors over the refits\n\n| metric | final | boot mean | boot sd | min | max |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {k} | {v['final']:.3f} | {v['boot_mean']:.3f} | {v['boot_std']:.3f} | {v['min']:.3f} | {v['max']:.3f} |" for k, v in res["heldout_spread"].items())
    for lay, f in res["fisher"].items():
        md += f"\n\n### Local Fisher, {lay} (condition number {f['condition_number']:.3g}); weakest directions (sd of log-parameter; for E, x_i, y_i, eps sd in units of 1, 0.01 m, 0.01 m, 0.01 rad; white-residual approximation, i.e. optimistic)\n\n| eigval | sd(log) | loadings |\n|---|---|---|\n"
        md += "\n".join(f"| {d['eigval']:.3g} | {d['sd_log']:.3g} | {', '.join(f'{k} {v:+.2f}' for k, v in d['loadings'].items())} |" for d in f["weakest"])
    md += "\n\n### Per-run friction scale (whole curve), all runs\n\n| run | tire | kind | friction scale | steering trim [deg] | saturation share |\n|---|---|---|---|---|---|\n"
    md += "\n".join(f"| {r} | {C.cond_of(r)} | {C.kind_of(r)} | {x['mu_scale']:.3f} | {x['trim_deg']:+.2f} | {x['sat']:.2f} |" for r, x in sorted(res["per_run_mu"].items(), key=lambda t: (C.cond_of(t[0]), t[0])))
    md += "\n\n| tire | saturating runs | std | min | max | all-runs std |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {c} | {v['n_saturating']} | {v['std'] if v['std'] is None else round(v['std'], 3)} | {v['min'] if v['min'] is None else round(v['min'], 3)} | {v['max'] if v['max'] is None else round(v['max'], 3)} | {v['all_runs_std']:.3f} |" for c, v in res["friction_spread"].items())
    bat = res["battery"]
    md += "\n\n### Battery (VESC v_in, i_in)\n\n| run | rest V | 0.5 % V | sag V | R [ohm] | i_in p99.5 [A] |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {r} | {b['rest_V']:.2f} | {b['min_V']:.2f} | {b['sag_V']:.2f} | {b['R_ohm']:.4f} | {b['i_in_max_A']:.1f} |" for r, b in bat.items())
    open(os.path.join(a.out, f"bootstrap{a.tag}_tables.md"), "w").write(md + "\n")


def figs(a, res, keys, M):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = res["stats"]
    ks = [k for k in keys if S[k]["layer"] != "derived"]
    fig, ax = plt.subplots(figsize=(15, 4.5))
    cv = [S[k]["cv"] for k in ks]; col = {"A1": "#4a7ab5", "A2": "#9bbb59", "A3": "#c0504d"}
    ax.bar(range(len(ks)), cv, color=[col.get(S[k]["layer"], "#999") for k in ks]); ax.set_yscale("log"); ax.axhline(0.1, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, rotation=90, fontsize=6); ax.set_ylabel("bootstrap sd / |mean|")
    ax.set_title(f"parameter spread over {res['n_boot']} refits (blue A1, green A2, red A3; dashed: 10 %)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_boot_cv{a.tag}.png"), dpi=110); plt.close(fig)
    R = np.array(res["corr"]["R"]); rk = res["corr"]["keys"]
    fig, ax = plt.subplots(figsize=(13, 12)); im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(rk))); ax.set_xticklabels(rk, rotation=90, fontsize=5); ax.set_yticks(range(len(rk))); ax.set_yticklabels(rk, fontsize=5)
    fig.colorbar(im, shrink=0.6); ax.set_title("bootstrap correlation of the parameters")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_boot_corr{a.tag}.png"), dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    ix = {k: i for i, k in enumerate(keys)}
    for i, c in enumerate(CONDS):
        x = M[:, ix[f"Df[{c}]"]]; y = M[:, ix[f"Dr[{c}]"]]
        axs[i].plot(x, y, "o", alpha=0.7); axs[i].plot(S[f"Df[{c}]"]["value"], S[f"Dr[{c}]"]["value"], "r*", ms=14)
        axs[i].set_xlabel("D front"); axs[i].set_ylabel("D rear"); axs[i].set_title(f"{c}: peak friction front vs rear")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_boot_front_rear{a.tag}.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--n", type=int, default=24); r.add_argument("--jobs", type=int, default=12); r.add_argument("--a1", default="kin")
    r.add_argument("--pipeline", default="j13a2", choices=("layered", "j13a2")); r.add_argument("--prefix", default="B")
    g = sp.add_parser("aggregate"); g.add_argument("--out", required=True); g.add_argument("--final", required=True); g.add_argument("--threads", type=int, default=8)
    g.add_argument("--prefix", default="B"); g.add_argument("--tag", default="", help="suffix of the output files (bootstrap<tag>.json, ...)")
    g.add_argument("--require_run", default="", help="keep only replicates whose resampled fit runs contain this run (screened set)")
    g.add_argument("--no_randomization", action="store_true")
    y = sp.add_parser("randomization"); y.add_argument("--out", required=True); y.add_argument("--final", required=True); y.add_argument("--prefix", default="B")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "aggregate":
        cmd_aggregate(a)
    else:
        write_randomization(a, json.load(open(os.path.join(a.out, "bootstrap.json"))), json.load(open(os.path.join(a.final, "result.json"))))


if __name__ == "__main__":
    main()
