"""E0: how repeatable is the real car? The floor under every dynamics threshold (plan section 3, step 1).

    python scripts/validate/repeatability.py --out DIR [--tol 1.0] [--boot 2000]

Within the 2026-11-11 data (all 38 runs, `damaged_*` excluded; repeatability is a property of the car, not of a fit),
find pairs of 1 s segments where the real car got nearly the same commands from nearly the same state, and measure how
differently it moved: the "real vs real" position drift after T, the same quantity a model is scored by.

Segments: every 0.1 s on the 100 Hz grid, windows that move (as sysid). Per segment a feature vector
  state at the start:  vx, vy, yaw rate (IMU point, IMU axes), wheel speed, identified wheel angle (servo delay + lag + map,
                       i.e. the steering actuator's state)     scales 0.10 m/s, 0.05 m/s, 0.10 rad/s, 0.10 m/s, 0.010 rad
  commands:            speed command cmd_erpm / ERPM per m/s and steering command gain (servo - zero) every 50 ms over
                       [-0.2 s, T]                             scales 0.10 m/s, 0.010 rad
Match distance d_state = RMS of the scaled state differences, d_cmd = RMS of the scaled command differences. A pair
matches if both are <= tol (default 1: e.g. the commands differ by 0.1 m/s and 0.6 deg RMS). Pairs: same tire set only,
the two segments at least 3 s apart (or in different runs); each segment's nearest match (d = sqrt(d_state^2 + d_cmd^2)),
mutual duplicates removed. Pair types: 'repeat' (same maneuver, run i vs run j, e.g. fast_normal_1 / fast_normal_2),
'same_run' (same run, another lap / instance), 'other' (another maneuver of the same tire set). 'same_place': the starts are
within 0.5 m and 20 deg of each other (the same corner).

Per pair and horizon T (0.5, 1, 2 s): each segment's GLIM motion in its own start frame; drift = |p_A(T) - p_B(T)|,
heading |psi_A(T) - psi_B(T)|, RMS of the velocity / yaw-rate differences over [0, T].

Floors reported, with 95 % bootstrap intervals that resample run pairs (pairs of the same two runs are correlated):
  real_vs_real        mean drift of the matched pairs (what the task asks for)
  per_realization     real_vs_real / sqrt(2): what a perfect model would score against ONE realization, if the two
                      realizations scatter independently with equal spread (an assumption, not measured)
  intercept           linear regression of the drift on the match distance, extrapolated to d = 0
  model_corrected     the fitted model (numpy backend) run on both segments: |e_A - e_B| / sqrt(2), e = real - model
                      position at T; removes what the model explains of the input differences (a model-based estimate)
and, for scale, the fitted model's own error on the same segments.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import windows as W  # noqa: E402
import scores as S  # noqa: E402

SC_STATE = np.array([0.10, 0.05, 0.10, 0.10, 0.010])
SC_V, SC_D = 0.10, 0.010
CMD_DT = 0.05
PRE_S = 0.2
STRIDE_S = 0.1
MIN_SEP_S = 3.0
HORIZONS = (0.5, 1.0, 2.0)


def candidates(runs, params, H_s):
    cal = W.calib(params); kerpm = cal["kerpm"]
    rows = {k: [] for k in ("run", "k", "cond", "kind", "seq", "t0", "state", "cmd", "pos", "yaw")}
    for run in runs:
        a = W.load_run(run, 2, kerpm)
        n = len(a["t"]); H = int(round(H_s / 0.01)); st = int(round(STRIDE_S / 0.01)); pre = int(round(PRE_S / 0.01))
        delta = W.steer_series(cal, a["servo"], 0.01)
        cond = W.cond_of(run)
        vcmd = a["cmd"] / kerpm[cond]; dcmd = cal["sg"] * (np.clip(a["servo"], cal["smin"], cal["smax"]) - cal["s0"])
        cs = int(round(CMD_DT / 0.01))
        k0 = max(int(round(W.HIST_S / 0.01)), pre)
        for k in range(k0, n - H - 1, st):
            if a["speed"][k:k + H + 1].max() <= W.MIN_SPEED:
                continue
            ci = np.arange(k - pre, k + H + 1, cs)
            rows["run"].append(run); rows["k"].append(k); rows["cond"].append(cond); rows["kind"].append(W.kind_of(run))
            rows["seq"].append(W.C.seq_of(run)); rows["t0"].append(a["t"][k])
            rows["state"].append([a["vxm"][k], a["vym"][k], a["r"][k], a["vw_meas"][k], delta[k]])
            rows["cmd"].append(np.r_[vcmd[ci] / SC_V, dcmd[ci] / SC_D])
            rows["pos"].append([a["px"][k], a["py"][k]]); rows["yaw"].append(a["yaw"][k])
    out = {k: np.array(v) for k, v in rows.items()}
    return out


def match(c, tol):
    from scipy.spatial import cKDTree
    fs = c["state"] / SC_STATE
    ns, nc = fs.shape[1], c["cmd"].shape[1]
    F = np.c_[fs / math.sqrt(ns), c["cmd"] / math.sqrt(nc)]          # |F_a - F_b|^2 = d_state^2 + d_cmd^2
    pairs = {}
    for cond in np.unique(c["cond"]):
        idx = np.flatnonzero(c["cond"] == cond)
        tree = cKDTree(F[idx])
        dd, nn = tree.query(F[idx], k=min(40, len(idx)))
        for row, i in enumerate(idx):
            for d, jj in zip(dd[row], nn[row]):
                j = idx[jj]
                if j == i:
                    continue
                if c["run"][i] == c["run"][j] and abs(c["t0"][i] - c["t0"][j]) < MIN_SEP_S:
                    continue
                ds = float(np.sqrt(np.mean(((c["state"][i] - c["state"][j]) / SC_STATE) ** 2)))
                dc = float(np.sqrt(np.mean((c["cmd"][i] - c["cmd"][j]) ** 2)))
                if ds <= tol and dc <= tol:
                    key = (min(i, j), max(i, j))
                    if key not in pairs:
                        pairs[key] = (float(d), ds, dc)
                break                                                   # nearest admissible neighbour only
    return pairs


def rel_motion(a, k, K):
    """GLIM motion over [k, k + K] in the start frame (IMU point, IMU axes)."""
    sl = slice(k, k + K + 1)
    dx = a["px"][sl] - a["px"][k]; dy = a["py"][sl] - a["py"][k]
    c, s = math.cos(a["yaw"][k]), math.sin(a["yaw"][k])
    return np.c_[c * dx + s * dy, -s * dx + c * dy], a["yaw"][sl] - a["yaw"][k], a["vxm"][sl], a["vym"][sl], a["r"][sl]


def cluster_ci(vals, clusters, n_boot, rng, fn=np.mean):
    u = sorted(set(clusters))
    by = [vals[np.array([c == x for c in clusters])] for x in u]
    if len(u) < 2:
        return [float("nan"), float("nan")]
    est = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(u), len(u))
        est.append(fn(np.concatenate([by[p] for p in pick])))
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def model_errors(c, idx_list, params, Hs):
    """Fitted numpy model (10 ms, as the sysid table) from each segment's measured state: position (vector) error at each T."""
    from backends import NumpyBackend
    kerpm = W.calib(params)["kerpm"]
    p = W.Protocol("e0", max(Hs), STRIDE_S, W.HIST_S, Hs)
    ws = W.WindowSet(p, c["run"][idx_list], (c["k"][idx_list]).astype(int), c["cond"][idx_list], c["kind"][idx_list],
                     np.zeros(len(idx_list), bool), c["t0"][idx_list])
    err = {T: np.zeros((len(idx_list), 2)) for T in Hs}; perr = {T: np.zeros(len(idx_list)) for T in Hs}
    cal = W.calib(params)
    for cond in np.unique(ws.cond):
        ii = np.flatnonzero(ws.cond == cond)
        b = W.make_batch(ws, ii, params, 0.01)
        gt = W.truth(ws, ii, kerpm)
        bk = NumpyBackend(params, 0.01)
        o = bk.reset(b); rec = [o]
        for k in range(b.cmd_erpm.shape[1]):
            rec.append(bk.step(b.cmd_erpm[:, k], b.servo[:, k], 0.01))
        X = np.stack([q.x for q in rec], 1); Y = np.stack([q.y for q in rec], 1); YAW = np.stack([q.yaw for q in rec], 1)
        VX = np.stack([q.vx for q in rec], 1); VY = np.stack([q.vy for q in rec], 1); R = np.stack([q.r for q in rec], 1)
        px, py, yawm, _, _ = W.rear_to_imu(cal, X, Y, YAW, VX, VY, R)
        for T in Hs:
            kk = int(round(T / 0.01))
            # error vector in the start frame of the measurement
            c0, s0 = np.cos(gt["yaw"][:, 0]), np.sin(gt["yaw"][:, 0])
            ex = px[:, kk] - gt["px"][:, kk]; ey = py[:, kk] - gt["py"][:, kk]
            err[T][ii] = np.c_[c0 * ex + s0 * ey, -s0 * ex + c0 * ey]
            perr[T][ii] = np.hypot(ex, ey)
    return err, perr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--tols", default="0.5,1.0,1.5,2.0", help="tolerances for the sensitivity table")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--prep", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session", default="", help="another recording session (sessions/*.yaml): its runs, tire sets and day values")
    ap.add_argument("--heading-legacy", action="store_true", help="old (wrong) heading convention, windows.HEADING_SIGN = +1, to reproduce numbers before 2026-11-23 evening")
    ap.add_argument("--heading-fix", action="store_true", help="windows.HEADING_SIGN = -1 (only the model_corrected floor uses it)")
    args = ap.parse_args()
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    W.set_prep(args.prep)
    params = W.load_params()
    if args.heading_fix:
        W.HEADING_SIGN = -1.0
    if getattr(args, "heading_legacy", False):
        W.HEADING_SIGN = 1.0
    if args.session:
        import session as SE
        sess = SE.load(args.session); params = SE.apply_params(params, sess); W.set_session(sess)
    rng = np.random.default_rng(args.seed)
    runs = sorted(W.SESSION["runs"]) if args.session else [r for r in W.C.all_runs() if W.C.kind_of(r) != "excluded"]
    Hmax = max(HORIZONS)
    c = candidates(runs, params, Hmax)
    print(f"{len(c['run'])} candidate segments in {len(runs)} runs", flush=True)
    kerpm = W.calib(params)["kerpm"]
    res = dict(meta=dict(runs=runs, n_candidates=int(len(c["run"])), scales_state=SC_STATE.tolist(), scale_speed_cmd=SC_V, scale_steer_cmd=SC_D,
                         cmd_dt=CMD_DT, pre_s=PRE_S, stride_s=STRIDE_S, min_sep_s=MIN_SEP_S, horizons=HORIZONS, tol=args.tol, cmd_window_s=Hmax),
               by_tol={})
    tols = sorted(set([float(x) for x in args.tols.split(",")] + [args.tol]))
    main_pairs = None
    for tol in tols:
        pairs = match(c, tol)
        P = np.array(list(pairs.keys()), dtype=int).reshape(-1, 2)
        D = np.array(list(pairs.values())).reshape(-1, 3)
        rows = dict(i=P[:, 0], j=P[:, 1], d=D[:, 0], ds=D[:, 1], dc=D[:, 2])
        ri, rj = c["run"][P[:, 0]], c["run"][P[:, 1]]
        typ = np.where(ri == rj, "same_run", np.where(c["seq"][P[:, 0]] == c["seq"][P[:, 1]], "repeat", "other"))
        dp = np.hypot(*(c["pos"][P[:, 0]] - c["pos"][P[:, 1]]).T)
        dyaw = np.abs((c["yaw"][P[:, 0]] - c["yaw"][P[:, 1]] + np.pi) % (2 * np.pi) - np.pi)
        same_place = (dp < 0.5) & (dyaw < math.radians(20))
        kind = np.where((c["kind"][P[:, 0]] == "grip") & (c["kind"][P[:, 1]] == "grip"), "grip",
                        np.where((c["kind"][P[:, 0]] == "slip") & (c["kind"][P[:, 1]] == "slip"), "slip", "mixed"))
        cl = [f"{min(a, b)}|{max(a, b)}" for a, b in zip(ri, rj)]
        drift = {}
        for T in HORIZONS:
            K = int(round(T / 0.01))
            dpos, dhead, dvx, dr = [], [], [], []
            for a_i, b_i in P:
                A = W.load_run(c["run"][a_i], 2, kerpm); Bq = W.load_run(c["run"][b_i], 2, kerpm)
                pa, ya, vxa, vya, ra = rel_motion(A, int(c["k"][a_i]), K); pb, yb, vxb, vyb, rb = rel_motion(Bq, int(c["k"][b_i]), K)
                dpos.append(float(np.hypot(*(pa[-1] - pb[-1])))); dhead.append(float(np.degrees(abs(ya[-1] - yb[-1]))))
                dvx.append(float(np.sqrt(np.mean((vxa - vxb) ** 2)))); dr.append(float(np.sqrt(np.mean((ra - rb) ** 2))))
            drift[T] = dict(pos=np.array(dpos), head=np.array(dhead), vx=np.array(dvx), r=np.array(dr))
        entry = dict(n_pairs=int(len(P)), n_segments_in_pairs=int(len(np.unique(P))), types={t: int((typ == t).sum()) for t in ("repeat", "same_run", "other")},
                     same_place=int(same_place.sum()), groups={})
        for g, m in (("grip", kind == "grip"), ("slip", kind == "slip"), ("all", np.ones(len(P), bool)),
                     ("grip_repeat", (kind == "grip") & (typ == "repeat")), ("grip_same_run", (kind == "grip") & (typ == "same_run")),
                     ("grip_same_place", (kind == "grip") & same_place), ("slip_repeat", (kind == "slip") & (typ == "repeat")),
                     ("slip_same_place", (kind == "slip") & same_place)):
            if m.sum() < 3:
                continue
            cg = [x for x, keep in zip(cl, m) if keep]
            e = dict(n=int(m.sum()), n_run_pairs=len(set(cg)), d_mean=float(D[m, 0].mean()))
            for T in HORIZONS:
                v = drift[T]["pos"][m]
                e[f"pos@{T}"] = dict(mean=float(v.mean()), ci=cluster_ci(v, cg, args.boot, rng), median=float(np.median(v)),
                                     per_realization=float(v.mean() / math.sqrt(2)),
                                     per_realization_ci=[x / math.sqrt(2) for x in cluster_ci(v, cg, args.boot, rng)])
                e[f"head@{T}"] = float(drift[T]["head"][m].mean()); e[f"vx@{T}"] = float(np.sqrt(np.mean(drift[T]["vx"][m] ** 2)))
                e[f"r@{T}"] = float(np.sqrt(np.mean(drift[T]["r"][m] ** 2)))
                # regression on the match distance, intercept at d = 0
                X = np.c_[np.ones(m.sum()), D[m, 0]]
                beta = np.linalg.lstsq(X, v, rcond=None)[0]

                def icpt(vv, dd):
                    return np.linalg.lstsq(np.c_[np.ones(len(dd)), dd], vv, rcond=None)[0][0]
                u = sorted(set(cg)); by = {x: np.flatnonzero(np.array(cg) == x) for x in u}
                bs = []
                for _ in range(args.boot // 4):
                    pick = np.concatenate([by[u[q]] for q in rng.integers(0, len(u), len(u))])
                    bs.append(icpt(v[pick], D[m, 0][pick]))
                e[f"pos@{T}"]["intercept"] = float(beta[0]); e[f"pos@{T}"]["slope_per_unit_d"] = float(beta[1])
                e[f"pos@{T}"]["intercept_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            entry["groups"][g] = e
        res["by_tol"][str(tol)] = entry
        print(f"tol {tol}: {len(P)} pairs ({entry['types']}), grip {entry['groups'].get('grip', {}).get('n', 0)}, slip {entry['groups'].get('slip', {}).get('n', 0)}", flush=True)
        if tol == args.tol:
            main_pairs = dict(P=P, D=D, kind=kind, typ=typ, cl=cl, drift=drift, same_place=same_place)
    # model-corrected floor and the model's own error on the matched segments (main tolerance)
    mp = main_pairs
    seg = np.unique(mp["P"])
    err, perr = model_errors(c, seg, params, HORIZONS)
    pos_of = {s: i for i, s in enumerate(seg)}
    mc = {}
    for g, m in (("grip", mp["kind"] == "grip"), ("slip", mp["kind"] == "slip"), ("all", np.ones(len(mp["P"]), bool))):
        if m.sum() < 3:
            continue
        cg = [x for x, keep in zip(mp["cl"], m) if keep]
        mc[g] = {}
        for T in HORIZONS:
            ea = err[T][[pos_of[i] for i in mp["P"][m, 0]]]; eb = err[T][[pos_of[j] for j in mp["P"][m, 1]]]
            dd = np.hypot(*(ea - eb).T) / math.sqrt(2)
            me = 0.5 * (perr[T][[pos_of[i] for i in mp["P"][m, 0]]] + perr[T][[pos_of[j] for j in mp["P"][m, 1]]])
            mc[g][f"pos@{T}"] = dict(model_corrected=float(dd.mean()), model_corrected_ci=cluster_ci(dd, cg, args.boot, rng),
                                     model_error_on_these_segments=float(me.mean()), model_error_ci=cluster_ci(me, cg, args.boot, rng))
    res["model_based"] = mc
    res["meta"]["wall_s"] = time.time() - t_start
    with open(os.path.join(args.out, "repeatability.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_md(args.out, res, args.tol)
    fig(args.out, mp, args.tol)
    print(open(os.path.join(args.out, "repeatability.md")).read())


def write_md(out, res, tol):
    e = res["by_tol"][str(tol)]
    sess = W.SESSION["_path"] if W.SESSION else "2026-11-11"
    L = [f"# E0: repeatability of the real car ({sess}, {len(res['meta']['runs'])} runs)", "",
         f"{res['meta']['n_candidates']} candidate segments (every {STRIDE_S} s). Match: same tire set, d_state <= {tol} and d_cmd <= {tol} "
         f"(scales: state {SC_STATE.tolist()} for vx, vy, r, wheel speed, wheel angle; commands {SC_V} m/s and {SC_D} rad RMS over "
         f"[-{PRE_S}, {max(HORIZONS)}] s every {CMD_DT} s), nearest admissible match per segment, >= {MIN_SEP_S} s apart.", "",
         f"Pairs: {e['n_pairs']} ({', '.join(f'{k} {v}' for k, v in e['types'].items())}; same place {e['same_place']}).", "",
         "## Real vs real position drift (95 % CI: bootstrap over run pairs)", "",
         "| group | pairs (run pairs) | mean d | T [s] | real vs real [m] | per realization (/sqrt 2) [m] | intercept at d = 0 [m] | heading [deg] | yaw-rate RMS diff [rad/s] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g, v in e["groups"].items():
        for T in HORIZONS:
            p = v[f"pos@{T}"]
            L.append(f"| {g} | {v['n']} ({v['n_run_pairs']}) | {v['d_mean']:.2f} | {T} | {p['mean']:.3f} [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}] | "
                     f"{p['per_realization']:.3f} [{p['per_realization_ci'][0]:.3f}, {p['per_realization_ci'][1]:.3f}] | "
                     f"{p['intercept']:.3f} [{p['intercept_ci'][0]:.3f}, {p['intercept_ci'][1]:.3f}] | {v[f'head@{T}']:.1f} | {v[f'r@{T}']:.3f} |")
    L += ["", "Reading: 'real vs real' is the measured quantity. 'per realization' divides it by sqrt 2 under the stated assumption. "
          "A negative intercept means the drift grows faster than linearly with the match distance; it is then no floor estimate "
          "(the smallest-tolerance row of the sensitivity table is the better upper bound). The matched segments are the "
          "stereotyped ones (laps that repeat): the floor of rare, transient segments is not measured here.",
          "", "## Model-based estimate on the same pairs (fitted numpy model, 10 ms)", "",
          "| group | T [s] | model-corrected floor abs(e_A - e_B) / sqrt 2 [m] | fitted model's own error on these segments [m] |", "|---|---|---|---|"]
    for g, v in res["model_based"].items():
        for T in HORIZONS:
            p = v[f"pos@{T}"]
            L.append(f"| {g} | {T} | {p['model_corrected']:.3f} [{p['model_corrected_ci'][0]:.3f}, {p['model_corrected_ci'][1]:.3f}] | "
                     f"{p['model_error_on_these_segments']:.3f} [{p['model_error_ci'][0]:.3f}, {p['model_error_ci'][1]:.3f}] |")
    L += ["", "## Sensitivity to the match tolerance (1 s drift, mean)", "", "| tol | pairs | grip pairs | grip real vs real [m] | slip pairs | slip real vs real [m] |", "|---|---|---|---|---|---|"]
    for t, v in res["by_tol"].items():
        g = v["groups"].get("grip"); s = v["groups"].get("slip")
        L.append(f"| {t} | {v['n_pairs']} | {g['n'] if g else 0} | {g['pos@1.0']['mean']:.3f} [{g['pos@1.0']['ci'][0]:.3f}, {g['pos@1.0']['ci'][1]:.3f}] | "
                 f"{s['n'] if s else 0} | " + (f"{s['pos@1.0']['mean']:.3f} [{s['pos@1.0']['ci'][0]:.3f}, {s['pos@1.0']['ci'][1]:.3f}] |" if s else "– |")
                 if g else f"| {t} | {v['n_pairs']} | 0 | – | – | – |")
    with open(os.path.join(out, "repeatability.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def fig(out, mp, tol):
    plt = S._style()
    fig_, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, g, col in ((axes[0], "grip", S.BLUE), (axes[1], "slip", S.ORANGE)):
        m = mp["kind"] == g
        if not m.any():
            continue
        ax.scatter(mp["D"][m, 0], mp["drift"][1.0]["pos"][m], s=6, color=col, alpha=0.5)
        ax.set_xlabel("match distance d (scaled RMS)"); ax.set_ylabel("real vs real drift at 1 s [m]")
        ax.set_title(f"{g}: {m.sum()} pairs, tol {tol}", fontsize=9)
    fig_.savefig(os.path.join(out, "fig_repeatability.png")); plt.close(fig_)


if __name__ == "__main__":
    main()
