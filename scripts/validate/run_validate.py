"""Score one simulator setting against the real car (2026-11-11 held-out runs): one command, one folder of results.

    # fitted numpy model (no Isaac)
    python scripts/validate/run_validate.py --backend numpy --out RESULTS/numpy
    # the simulator's single_track mode, and the physx car (GPU, many cars in one scene)
    OMNI_KIT_ACCEPT_EULA=YES python scripts/validate/run_validate.py --backend single_track --out RESULTS/single_track
    OMNI_KIT_ACCEPT_EULA=YES python scripts/validate/run_validate.py --backend physx --suspension stock --out RESULTS/physx_stock

Isaac backends run with the python of the racing-sim env (sim/install.sh); the numpy backend with any python that has numpy + pyyaml (+ matplotlib for
the figures). Writes into --out: scores.json, table.md, windows.npz (per-window errors, for diff.py), paths_<protocol>.npz
(the reset replays' IMU paths), fig_tires_<protocol>.png, fig_overlay_<protocol>.png, run.log is the caller's.

Protocols (--protocols, windows.PROTOCOLS): w2 (the sysid table), w5 (5 s windows every 0.4 s), reset2 / reset5 (whole-run
replay with resets every 2 / 5 s), h1115 (the 2026-11-15 physx replay). Default: w2,w5,reset2,reset5.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import resource
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import windows as W  # noqa: E402
import scores as S  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

HANDLING_1115 = s2r_paths.results("2026-11-15-handling", "metrics.json")
OVERLAY_RUNS = ("fast_normal_2", "slow_2", "spin_2", "donut_slick_2")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True, choices=["numpy", "single_track", "physx", "physx_tires"])
    p.add_argument("--out", required=True)
    p.add_argument("--protocols", default="w2,w5,reset2,reset5")
    p.add_argument("--runs", default="", help="comma list: only these held-out runs")
    p.add_argument("--subset", type=int, default=1, help="every n-th window only (quick checks)")
    p.add_argument("--max-windows", type=int, default=0, help="at most this many windows per protocol (evenly spread)")
    p.add_argument("--prep", default="", help="prepared runs (default <repo>/sysid/out/prep, else the main working copy's)")
    p.add_argument("--params", default=W.PARAMS_FILE)
    p.add_argument("--dt", type=float, default=0.0, help="numpy backend step [s]; 0 = the protocol grid (10 ms = the fit's step)")
    p.add_argument("--hist-s", type=float, default=W.HIST_S)
    # Isaac
    p.add_argument("--suspension", default="stock", help="physx: stock | real")
    p.add_argument("--physics-dt", type=float, default=0.005)
    p.add_argument("--num-envs", type=int, default=256, help="Isaac backends: cars per scene (= windows run at once); 512+ on the GPU overflows PhysX's aggregate-pair buffer, 1500 single_track cars took 31 GB")
    p.add_argument("--spacing", type=float, default=20.0, help="physx: distance between the cars [m]")
    p.add_argument("--stand-s", type=float, default=2.0, help="physx: standing at rest before every batch [s]")
    p.add_argument("--settle-s", type=float, default=0.1, help="physx: settle window before the window start [s]")
    p.add_argument("--no-resync", action="store_true", help="physx: do not set the planar state again at the window start")
    p.add_argument("--no-set-steer", action="store_true", help="physx: do not put the steering joints at the measured angle")
    p.add_argument("--split-angle", default="delta", choices=["delta", "static"],
                   help="physx: wheel joint speeds at the state writes split with the identified (delayed) angle or the static one")
    p.add_argument("--ground-friction", default="1.0,0.9")
    p.add_argument("--chassis", default="dw", help="physx / physx_tires: dw (UNICORN_5, default) | light (UNICORN_light)")
    p.add_argument("--tire-options", default="", help="physx_tires: tire_forces options as k=v,k=v (e.g. substeps=4,fz_source=contact)")
    p.add_argument("--steer-actuator", default="", help="physx / physx_tires: '' (PhysX steering drive only, default) | fitted (the fitted servo: dead time, lag, rate limit; steer_actuator.py)")
    p.add_argument("--steer-options", default="", help="--steer-actuator options k=v,k=v (delay, lag, rate, stiffness, damping)")
    p.add_argument("--o3", default="", help="physx_tires: named O3 variant (F = --tire-options substeps=1,diff=offset,fz_source=model,mass_props=fitted --steer-actuator fitted; unicorn_sim/o3_presets.py)")
    p.add_argument("--replay-1115", action="store_true",
                   help="physx: the 2026-11-15 replay exactly (settle 1 s, re-sync, no steering write, static split angle)")
    p.add_argument("--gpu-free-gb", type=float, default=6.0)
    p.add_argument("--gpu-wait-min", type=float, default=30.0)
    p.add_argument("--tag", default="")
    p.add_argument("--heading-legacy", action="store_true", help="old (wrong) heading convention, windows.HEADING_SIGN = +1, to reproduce numbers before 2026-11-23 evening")
    p.add_argument("--heading-fix", action="store_true",
                   help="IMU axis yaw enters the heading as IMU heading - eps (consistent with the velocity rotation; windows.HEADING_SIGN)")
    p.add_argument("--session", default="", help="another recording session (sessions/*.yaml, session.py); default: 2026-11-11 held-out runs")
    if "--backend" in sys.argv and sys.argv[sys.argv.index("--backend") + 1] != "numpy":
        from isaaclab.app import add_launcher_args
        add_launcher_args(p)
    a = p.parse_args()
    if a.replay_1115:
        a.settle_s, a.no_resync, a.no_set_steer, a.split_angle = 1.0, False, True, "static"
    if a.o3:
        sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
        from unicorn_sim.o3_presets import apply_to_args
        a.tire_model = ""
        apply_to_args(a, a.o3)
    return a


def git_state():
    try:
        rev = subprocess.run(["git", "-C", W.REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        br = subprocess.run(["git", "-C", W.REPO, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", W.REPO, "status", "--porcelain"], capture_output=True, text=True).stdout.strip().splitlines()
        return dict(commit=rev, branch=br, dirty_files=dirty)
    except Exception as ex:                                     # noqa: BLE001
        return dict(error=str(ex))


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return float(out.split()[0])
    except Exception:                                           # noqa: BLE001
        return -1.0


def wait_gpu(need_gb, wait_min):
    t0 = time.time()
    while True:
        f = gpu_free_mib()
        if f < 0 or f >= need_gb * 1024:
            print(f"GPU free {f:.0f} MiB (need {need_gb * 1024:.0f})", flush=True)
            return f
        if time.time() - t0 > wait_min * 60:
            raise SystemExit(f"GPU free {f:.0f} MiB < {need_gb} GB for {wait_min} min: not starting Isaac")
        print(f"GPU free {f:.0f} MiB < {need_gb} GB, waiting", flush=True)
        time.sleep(30)


# ----------------------------------------------------------------------------------------------------------------------
def rollout(backend, batch, per):
    """Reset + H steps; returns the backend outputs on the protocol grid (every per-th step) as (N, K + 1) arrays."""
    keys = ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta")
    o = backend.reset(batch)
    rec = {k: [getattr(o, k)] for k in keys}
    H = batch.cmd_erpm.shape[1]
    for k in range(H):
        o = backend.step(batch.cmd_erpm[:, k], batch.servo[:, k], batch.dt)
        if (k + 1) % per == 0:
            for kk in keys:
                rec[kk].append(getattr(o, kk))
    return {k: np.stack(v, axis=1) for k, v in rec.items()}


def to_imu(cal, r, gt):
    px, py, yawm, vxm, vym = W.rear_to_imu(cal, r["x"], r["y"], r["yaw"], r["vx"], r["vy"], r["r"])
    return dict(px=px, py=py, yaw=S.unwrap_like(yawm, gt["yaw"][:, 0]), vxm=vxm, vym=vym, r=r["r"], vw=r["vw"])


def references(args, name, ps):
    """Reference numbers this setting should reproduce (acceptance (i) and (ii))."""
    refs = []
    if args.session:
        return refs                                          # the references are those of 2026-11-11
    if args.backend == "numpy" and name == "w2":
        m = json.load(open(W.METRICS_FILE))["models"]["pac_cmd"]["summary"]
        for g in ("grip/all", "slip/all"):
            for T in (0.5, 1.0, 2.0):
                for q in ("rmse_vxm", "rmse_vym", "rmse_r", "pos", "yaw", "rmse_vw"):
                    k = f"{q}@{T}"
                    if k in m[g] and k in ps["groups"][g]["across_runs"]:
                        here, ref = ps["groups"][g]["across_runs"][k][0], m[g][k][0]
                        refs.append(dict(source="sysid/out/metrics.json models.pac_cmd (11-12 table)", group=g, metric=k, here=here, ref=ref,
                                         rel=here / ref - 1.0, n_windows_here=ps["groups"][g]["n_windows"], n_windows_ref=m[g]["n_windows"]))
    if name == "h1115" and os.path.exists(HANDLING_1115):
        rp = json.load(open(HANDLING_1115))["replay"]
        key = "model" if args.backend == "numpy" else (f"{args.suspension}_static_same_angle" if args.backend == "physx" else None)
        if key and key in rp:
            for g in ("grip", "slip"):
                for T, Tk in ((1.0, "1s"), (2.0, "2s")):
                    r = rp[key][g][Tk]
                    e = ps["groups"].get(f"{g}/all")
                    if not e:
                        continue
                    pl = e["pooled"]
                    for q_here, q_ref in ((f"pos@{T}", "pos_mean"), (f"yaw@{T}", "head_mean"), (f"rmse_r@{T}", "r_rms"), (f"rbias@{T}", "r_bias"),
                                          (f"rmse_vxm@{T}", "vx_rms"), (f"rmse_vym@{T}", "vy_rms")):
                        d = pl[q_here]; here = d.get("mean", d.get("rms"))
                        refs.append(dict(source=f"2026-11-15-handling/metrics.json replay.{key}", group=f"{g}/all", metric=q_here, here=here,
                                         ref=r[q_ref], rel=here / r[q_ref] - 1.0 if r[q_ref] else float("nan"), n_windows_here=e["n_windows"],
                                         n_windows_ref=r["n"]))
                        if q_here.startswith("pos"):
                            d = pl[q_here]
                            refs.append(dict(source=f"2026-11-15-handling/metrics.json replay.{key}", group=f"{g}/all", metric=f"pos_p90@{T}",
                                             here=d["p90"], ref=r["pos_p90"], rel=d["p90"] / r["pos_p90"] - 1.0, n_windows_here=e["n_windows"], n_windows_ref=r["n"]))
    return refs


def run_protocol(args, name, backend_factory, params, cal, runs, out_dir, log):
    p = W.PROTOCOLS[name]
    kerpm = cal["kerpm"]
    ws = W.build_windows(p, kerpm, runs or None, args.subset, args.max_windows)
    backend = backend_factory(p)
    dt = backend.dt; per = int(round(p.grid_dt / dt))
    if abs(per * dt - p.grid_dt) > 1e-9:
        raise SystemExit(f"backend step {dt} does not divide the grid of {name} ({p.grid_dt})")
    N = len(ws); Kp = int(round(p.H_s / p.grid_dt))
    wm_all = None; se_all = None
    keep_paths = name.startswith("reset")
    paths = np.zeros((N, Kp + 1, 3), np.float32) if keep_paths else None
    B = getattr(backend, "B", N) or N
    t0 = time.time()
    for cond in S.CONDS:
        idx_c = np.flatnonzero(ws.cond == cond)
        for c0 in range(0, len(idx_c), B):
            idx = idx_c[c0:c0 + B]
            batch = W.make_batch(ws, idx, params, dt, args.hist_s)
            gt = W.truth(ws, idx, kerpm)
            r = rollout(backend, batch, per)
            pred = to_imu(cal, r, gt)
            wm = S.window_metrics(pred, gt, p.horizons, p.grid_dt)
            if wm_all is None:
                wm_all = {k: np.full(N, np.nan) for k in wm}
            for k, v in wm.items():
                wm_all[k][idx] = v
            se = getattr(backend, "settle_error", None)
            if se is not None:
                if se_all is None:
                    se_all = {k: np.full(N, np.nan) for k in ("pos", "yaw", "vx", "vy", "r", "vw")}
                for k in se_all:
                    se_all[k][idx] = se[k]
            if keep_paths:
                paths[idx] = np.stack([pred["px"], pred["py"], pred["yaw"]], axis=-1).astype(np.float32)
            log(f"  {name}: {cond} windows {c0}-{c0 + len(idx)} of {len(idx_c)} done ({time.time() - t0:.0f} s)")
    wall = time.time() - t0
    summ, per_run = S.summarize(wm_all, ws.run, ws.kind, ws.cond, ws.spin)
    ps = dict(protocol=p.__dict__, horizons=list(p.horizons), summary_style=p.summary, n_windows=N, runs=sorted(set(ws.run.tolist())),
              backend_dt=dt, wall_s=wall, groups=summ, per_run=per_run)
    if se_all is not None:
        ps["settle_error"] = S.settle_summary(se_all, ws.kind, ws.spin, backend.settle_s, backend.resync)
    ps["reference"] = references(args, name, ps)
    arrays = dict(key=np.array(ws.keys()), run=ws.run, start=ws.start, cond=ws.cond, kind=ws.kind, spin=ws.spin, t0=ws.t0,
                  **{f"m_{k}": v for k, v in wm_all.items()})
    if se_all is not None:
        arrays.update({f"settle_{k}": v for k, v in se_all.items()})
    if keep_paths:
        np.savez_compressed(os.path.join(out_dir, f"paths_{name}.npz"), key=np.array(ws.keys()), run=ws.run, start=ws.start, path=paths)
    return ps, arrays, backend


def overlay_paths(name, out_dir, ws_arrays, cal, label):
    f = os.path.join(out_dir, f"paths_{name}.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f)
    run, path = d["run"], d["path"]
    p = W.PROTOCOLS[name]; dec = int(round(p.grid_dt / W.DT200)); K = path.shape[1] - 1
    res = {}
    for rn in OVERLAY_RUNS:
        s = np.flatnonzero(run == rn)
        if not len(s):
            continue
        a = W.load_run(rn, dec, cal["kerpm"])
        k0 = int(d["start"][s].min()); k1 = int(d["start"][s].max()) + K
        res[rn] = dict(gt=np.c_[a["px"][k0:k1 + 1], a["py"][k0:k1 + 1]], pred=[path[i, :, :2] for i in s],
                       starts=path[s, 0, :2], label=label)
    return res


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    prep = W.set_prep(args.prep)
    params = W.load_params(args.params)
    if args.session:
        import session as SE
        sess = SE.load(args.session)
        params = SE.apply_params(params, sess)
        W.set_session(sess); prep = sess["prep"]
    if args.heading_fix:
        W.HEADING_SIGN = -1.0
    if getattr(args, "heading_legacy", False):
        W.HEADING_SIGN = 1.0
    cal = W.calib(params)
    protos = [q for q in args.protocols.split(",") if q]
    runs = [r for r in args.runs.split(",") if r]
    logf = open(os.path.join(args.out, "progress.log"), "a")

    def log(msg):
        line = f"{datetime.datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"backend {args.backend} protocols {protos} prep {prep}")
    meta = dict(heading_sign=W.HEADING_SIGN, session=os.path.abspath(args.session) if args.session else "2026-11-11 (sysid split)", cmdline=" ".join(sys.argv), started=datetime.datetime.now().isoformat(timespec="seconds"), git=git_state(), prep=prep,
                params=os.path.abspath(args.params), python=sys.executable, host_cpus=os.cpu_count())
    results = {}; arrays = {}
    t_all = time.time()
    if args.backend == "numpy":
        from backends import NumpyBackend
        bk_info = {}

        def factory(p):
            dt = args.dt if args.dt > 0 else p.grid_dt
            b = NumpyBackend(params, dt=dt); bk_info[p.name] = b.info(); return b

        for name in protos:
            ps, arr, _ = run_protocol(args, name, factory, params, cal, runs, args.out, log)
            results[name] = ps; arrays[name] = arr
            log(f"{name}: {ps['n_windows']} windows, {ps['wall_s']:.1f} s")
        meta["backend"] = dict(name="numpy", per_protocol=bk_info)
        finish(args, meta, results, arrays, cal, t_all, log)
        return
    # ---------------- Isaac backends
    meta["gpu_free_mib_at_start"] = wait_gpu(args.gpu_free_gb, args.gpu_wait_min)
    from isaaclab.app import launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    sim_cfg = sim_utils.SimulationCfg(dt=args.physics_dt, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        import unicorn_sim
        meta["unicorn_sim"] = os.path.dirname(unicorn_sim.__file__)
        friction = tuple(float(v) for v in args.ground_friction.split(","))
        o3 = args.backend == "physx_tires"
        def kvs(text):
            out = {}
            for kv in filter(None, text.split(",")):
                k, v = kv.split("=")
                out[k] = int(v) if v.lstrip("-").isdigit() else (float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v)
            return out
        topt = kvs(args.tire_options)
        sact = dict(steer_actuator=args.steer_actuator, steer_actuator_options=kvs(args.steer_options)) if args.steer_actuator else {}
        cfg = RacingSimCfg(map_yaml="", sensors=(), num_envs=args.num_envs, dynamics="physx" if o3 else args.backend,
                           suspension=args.suspension if args.backend in ("physx", "physx_tires") else "stock", ground_friction=friction,
                           chassis=args.chassis, tire_model="pacejka" if o3 else "", tire_options=topt, **sact)
        t_build = time.time()
        rs = RacingSim(cfg, sim)
        sim.reset()
        rs.start()
        meta["scene_build_s"] = time.time() - t_build
        log(f"scene with {args.num_envs} cars built in {meta['scene_build_s']:.1f} s, device {rs.device}, dt {rs.dt}")
        if o3:
            from backend_o3 import O3Backend
            bk = O3Backend(rs, params, args.num_envs, spacing=args.spacing, stand_s=args.stand_s, settle_s=args.settle_s,
                           resync=not args.no_resync, set_steer=not args.no_set_steer, split_angle=args.split_angle, suspension=args.suspension)
        elif args.backend == "physx":
            from backends import PhysxBackend
            bk = PhysxBackend(rs, params, args.num_envs, spacing=args.spacing, stand_s=args.stand_s, settle_s=args.settle_s,
                              resync=not args.no_resync, set_steer=not args.no_set_steer, split_angle=args.split_angle, suspension=args.suspension)
        else:
            from backends import SingleTrackBackend
            bk = SingleTrackBackend(rs, params, args.num_envs)
        meta["backend"] = bk.info()
        if args.steer_actuator:
            meta["backend"]["steer_actuator"] = dict(name=args.steer_actuator, options=kvs(args.steer_options))
        for name in protos:
            ps, arr, _ = run_protocol(args, name, lambda p: bk, params, cal, runs, args.out, log)
            results[name] = ps; arrays[name] = arr
            log(f"{name}: {ps['n_windows']} windows, {ps['wall_s']:.1f} s")
        finish(args, meta, results, arrays, cal, t_all, log)
        logf.close()
        os._exit(0)


def label_of(args):
    if args.backend == "physx":
        return f"physx {args.suspension}"
    if args.backend == "physx_tires":
        return f"O3 physx {args.suspension} + fitted tires ({args.chassis})"
    return {"numpy": "fitted model (numpy)", "single_track": "RacingSim single_track"}[args.backend]


def finish(args, meta, results, arrays, cal, t_all, log):
    meta["wall_s"] = time.time() - t_all
    meta["peak_rss_mb_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["label"] = args.tag or label_of(args)
    out = dict(meta=meta, protocols=results)
    with open(os.path.join(args.out, "scores.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "windows.npz"), **{f"{p}__{k}": v for p, arr in arrays.items() for k, v in arr.items()})
    md = [f"# Validation scores: {meta['label']}", "",
          f"- backend: `{json.dumps(meta['backend'])}`",
          f"- code: {meta['git'].get('branch')} {meta['git'].get('commit', '')[:10]}{' (dirty)' if meta['git'].get('dirty_files') else ''}",
          f"- command: `{meta['cmdline']}`",
          f"- wall {meta['wall_s']:.0f} s, peak RSS {meta['peak_rss_mb_self']:.0f} MB", ""]
    for name, ps in results.items():
        p = W.PROTOCOLS[name]
        md += [f"## {name}: {p.note}", "", f"{ps['n_windows']} windows of {len(ps['runs'])} runs, backend step {ps['backend_dt']} s, {ps['wall_s']:.0f} s.", "",
               S.protocol_table(ps), ""]
        if ps["summary_style"] == "across_runs":
            T = 1.0 if 1.0 in p.horizons else p.horizons[0]
            md += [f"Per tire set, horizon {T} s (mean ± std across runs)", "", S.tire_table(ps, T), ""]
        else:
            md += ["Same, mean ± std across runs", "", S.protocol_table(ps, "across_runs", ("grip/all", "slip/all")), ""]
        st = S.settle_table(ps)
        if st:
            md += [st, ""]
        if ps["reference"]:
            md += ["Reference (what this setting should reproduce)", "", "| source | group | metric | here | reference | rel. diff | windows here / ref |",
                   "|---|---|---|---|---|---|---|"]
            for r in ps["reference"]:
                md.append(f"| {r['source']} | {r['group']} | {r['metric']} | {r['here']:.4f} | {r['ref']:.4f} | {100 * r['rel']:+.2f} % | {r['n_windows_here']} / {r['n_windows_ref']} |")
            md.append("")
        # figures
        arr = arrays[name]
        wm = {k[2:]: v for k, v in arr.items() if k.startswith("m_")}
        try:
            S.fig_tire_boxes(os.path.join(args.out, f"fig_tires_{name}.png"), wm, arr["kind"], arr["cond"], f"{meta['label']}: {name} (per window)",
                             tuple(T for T in p.horizons if T >= 1.0)[:2] or p.horizons[:1])
            md.append(f"![tires](fig_tires_{name}.png)")
            ov = overlay_paths(name, args.out, arr, cal, meta["label"])
            if ov:
                S.fig_overlay(os.path.join(args.out, f"fig_overlay_{name}.png"), ov, f"{meta['label']}: {name}, reset to the measured state at every dot")
                md.append(f"![overlay](fig_overlay_{name}.png)")
            md.append("")
        except Exception as ex:                                 # noqa: BLE001
            log(f"figure failed: {ex}")
    with open(os.path.join(args.out, "table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    log(f"wrote {args.out} (wall {meta['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
