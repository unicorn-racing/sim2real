"""Compare the layer-wise refit (layers_fit.py) with the joint fit (out/final/pac_meas.pt, pac_cmd.pt) on the held-out runs.

    ~/miniforge3/envs/imuchal/bin/python sysid/layers_report.py --layers <dir>/L_main --out <dir>

Models (all evaluated like evaluate.py: held-out runs, 2 s windows every 0.25 s from the measured state, trim 0):
  J        joint fit: pac_meas ('meas' mode) / pac_cmd ('cmd' mode, = pac_meas vehicle + drivetrain refit on top)
  L        layered: A1 steering + A2 drivetrain + A3 tires, nothing refitted jointly
  J+A2     joint vehicle / tires / steering with the layered drivetrain (isolates A2)
  L+Jdrv   layered steering / tires with the joint drivetrain (isolates A1 + A3)
  J+A1     joint tires / drivetrain with the layered steering (no refit: shows how much the joint tires lean on its steering)
Also each layer alone: A1 (kinematic predictor, held-out quasi-kinematic samples) and A2 (drivetrain with the measured load).
Writes <out>/layers_compare.json, layers_tables.md, fig_layers_*.png
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import fit as F  # noqa: E402
import layers_fit as LF  # noqa: E402
from data import RunSet  # noqa: E402

FINAL = os.path.join(C.OUT, "final")


def copy_params(dst, src, names):
    sd = src.state_dict(); dd = dst.state_dict()
    for k in sd:
        if any(k == n + ".raw" for n in names):
            # bounds may differ (sg): copy the VALUE, not the raw
            p_dst = getattr(dst, k.split(".")[0]); p_src = getattr(src, k.split(".")[0])
            LF.set_p(p_dst, p_src().detach())
    return dst


def tab_row(name, mode, s, T, g):
    x = s[g]
    f = lambda k: f"{x[f'{k}@{T}'][0]:.3f} ± {x[f'{k}@{T}'][1]:.3f}"
    extra = f" | {x[f'rmse_vw@{T}'][0]:.3f}" if (f"rmse_vw@{T}" in x and mode == "cmd") else " | –"
    extra += f" | {x['rmse_cur@1.0'][0]:.1f}" if "rmse_cur@1.0" in x and T == 1.0 else " | –"
    return f"| {name} | {mode} | {g} | {x['n_runs']} / {x['n_windows']} | {T} | {f('rmse_vxm')} | {f('rmse_vym')} | {f('rmse_r')} | {f('pos')} | {x[f'yaw@{T}'][0]:.1f} ± {x[f'yaw@{T}'][1]:.1f}{extra} |"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layers", required=True); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--extra", nargs="*", default=[], help="more layers_fit.py result folders to evaluate (cmd + meas)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs)
    fit_runs, test_runs = C.split_runs(runs)
    w = rs.windows(test_runs, 200, 100, 25)
    Jm, dJm = F.load_model(os.path.join(FINAL, "pac_meas.pt")); Jc, dJc = F.load_model(os.path.join(FINAL, "pac_cmd.pt"))
    Lm, dL = F.load_model(os.path.join(a.layers, "model.pt"))
    Lres = json.load(open(os.path.join(a.layers, "result.json")))
    K = torch.tensor(Lres["K_understeer"], dtype=torch.float64)
    models = {"J": (Jm, Jc), "L": (Lm, Lm)}
    m = copy.deepcopy(Jc); copy_params(m, Lm, LF.A2_NAMES); models["J+A2"] = (None, m)
    m = copy.deepcopy(Lm); copy_params(m, Jc, LF.A2_NAMES); models["L+Jdrv"] = (None, m)
    mm = copy.deepcopy(Jm); copy_params(mm, Lm, LF.A1_NAMES); mc = copy.deepcopy(Jc); copy_params(mc, Lm, LF.A1_NAMES)
    with torch.no_grad():
        mm.trim.copy_(Lm.trim); mc.trim.copy_(Lm.trim)
    models["J+A1"] = (mm, mc)
    for ex in a.extra:
        mx, dx = F.load_model(os.path.join(ex, "model.pt")); models[os.path.basename(ex.rstrip("/"))] = (mx, mx)
    R = {}
    for name, (mme, mcm) in models.items():
        R[name] = {}
        for mode, mdl in (("meas", mme), ("cmd", mcm)):
            if mdl is None:
                continue
            fr = dJm["extra"]["fit_runs"]          # all models here are fitted on the main split
            ev = LF.evaluate_full(mdl, rs, w, fr)
            R[name][mode] = ev[mode]["summary"]; R[name][mode + "_per_run"] = ev[mode]["per_run"]
            print(f"== {name} {mode}\n" + F.fmt_table(ev[mode]["summary"], LF.GROUPS[:2]), flush=True)
    # ---- layers alone
    alone = {}
    alone["A1_L"] = LF.eval_a1(Lm, K, rs, test_runs)
    Jk = copy.deepcopy(Jm)
    for p in Jk.parameters():
        p.requires_grad_(False)
    KJ, _ = LF.fit_a1(Jk, rs, fit_runs, iters=300, variant="kin", free_steer=False)
    alone["A1_J_steering_own_K"] = dict(LF.eval_a1(Jk, KJ, rs, test_runs), K=KJ.tolist())
    ld = torch.load(os.path.join(a.layers, "a2_load.pt"), weights_only=False)["load"]
    w2t = rs.windows(test_runs, 100, 100, 25)
    for name, mdl in (("A2_L", Lm), ("A2_J", Jc)):
        e2 = LF.eval_a2(mdl, rs, w2t, ld); s2, _ = F.summarize(e2, w2t, rs, (1.0,))
        alone[name] = {g: {k: s2[g][k] for k in ("rmse_vw@1.0", "rmse_cur@1.0")} for g in ("grip/all", "slip/all")}
    # ---- parameters
    PJ = Jc.summary(); PL = Lm.summary()
    names = list(LF.A1_NAMES) + list(LF.A3_NAMES) + list(LF.A2_NAMES)
    ptab = {}
    for n in names:
        vj, vl = np.atleast_1d(PJ[n]), np.atleast_1d(PL[n])
        ptab[n] = dict(joint=vj.tolist(), layered=vl.tolist(), rel_change=((vl - vj) / np.where(np.abs(vj) > 1e-9, np.abs(vj), 1e-9)).tolist())
    json.dump(dict(eval=R, alone=alone, params=ptab, K_understeer=K.tolist(), test_runs=test_runs), open(os.path.join(a.out, "layers_compare.json"), "w"), indent=1)
    # ---- tables
    L_ = ["| model | input | runs | n runs / windows | T [s] | vx [m/s] | vy [m/s] | r [rad/s] | pos drift [m] | heading [deg] | wheel speed [m/s] | current [A] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in models:
        for mode in ("meas", "cmd"):
            if mode not in R[name]:
                continue
            for g in ("grip/all", "slip/all"):
                for T in (1.0, 2.0):
                    L_.append(tab_row(name, mode, R[name][mode], T, g))
    Lc = ["| model | input | group | n runs | vx | vy | r | pos 1 s | heading 1 s |", "|---|---|---|---|---|---|---|---|---|"]
    for name in [n for n in R if n in ("J", "L") or n not in ("J+A2", "L+Jdrv", "J+A1")]:
        for mode in ("meas", "cmd"):
            if mode not in R[name]:
                continue
            for g in LF.GROUPS[2:]:
                x = R[name][mode][g]
                Lc.append(f"| {name} | {mode} | {g} | {x['n_runs']} | {x['rmse_vxm@1.0'][0]:.3f} | {x['rmse_vym@1.0'][0]:.3f} | {x['rmse_r@1.0'][0]:.3f} | {x['pos@1.0'][0]:.3f} | {x['yaw@1.0'][0]:.1f} |")
    Lp = ["| layer | parameter | joint | layered | change |", "|---|---|---|---|---|"]
    lay = {n: "A1" for n in LF.A1_NAMES}; lay.update({n: "A3" for n in LF.A3_NAMES}); lay.update({n: "A2" for n in LF.A2_NAMES})
    fmt = lambda v: ", ".join(f"{x:.4g}" for x in v)
    for n in names:
        p = ptab[n]
        Lp.append(f"| {lay[n]} | {n} | {fmt(p['joint'])} | {fmt(p['layered'])} | {', '.join(f'{100 * x:+.0f} %' for x in p['rel_change'])} |")
    md = "### Held-out runs, joint vs layered fit (mean ± std across runs)\n\n" + "\n".join(L_)
    md += "\n\n### Per tire set, horizon 1 s\n\n" + "\n".join(Lc)
    md += "\n\n### Layers alone (held-out runs)\n\n"
    md += f"* A1 kinematic predictor on held-out quasi-kinematic samples ({alone['A1_L']['n_samples']}): layered steering yaw-rate rms {alone['A1_L']['rms_r']:.4f} rad/s (mean {alone['A1_L']['mean_r']:+.4f}); joint steering (its own K_c {', '.join(f'{x:.4f}' for x in alone['A1_J_steering_own_K']['K'][:3])}) {alone['A1_J_steering_own_K']['rms_r']:.4f} (mean {alone['A1_J_steering_own_K']['mean_r']:+.4f})\n"
    for name in ("A2_L", "A2_J"):
        x = alone[name]
        md += f"* {name} drivetrain with the measured load, 1 s: wheel speed grip {x['grip/all']['rmse_vw@1.0'][0]:.3f} / slip {x['slip/all']['rmse_vw@1.0'][0]:.3f} m/s, current grip {x['grip/all']['rmse_cur@1.0'][0]:.2f} / slip {x['slip/all']['rmse_cur@1.0'][0]:.2f} A\n"
    md += f"* A1 understeer nuisance K_c (unsuffixed, normal, slick) = {', '.join(f'{x:.4f}' for x in K.tolist())} s^2/m\n"
    md += "\n### Parameters, joint vs layered (vectors: unsuffixed, normal, slick)\n\n" + "\n".join(Lp) + "\n"
    open(os.path.join(a.out, "layers_tables.md"), "w").write(md)
    print(md)
    figures(a.out, R, ptab, names, lay)


def figures(out, R, ptab, names, lay):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    order = [n for n in R if "cmd" in R[n]]
    for j, (g, k) in enumerate((("grip/all", "rmse_r@1.0"), ("grip/all", "pos@1.0"), ("slip/all", "rmse_r@1.0"), ("slip/all", "pos@1.0"))):
        v = [R[n]["cmd"][g][k][0] for n in order]; e = [R[n]["cmd"][g][k][1] for n in order]
        ax[j].bar(range(len(order)), v, yerr=e, color=(["#4a7ab5", "#c0504d", "#9bbb59", "#8064a2", "#f79646", "#4bacc6", "#7f7f7f"] * 2)[:len(order)], capsize=3)
        ax[j].set_xticks(range(len(order))); ax[j].set_xticklabels(order, rotation=30); ax[j].set_title(f"{g.split('/')[0]} {k} (cmd mode)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_layers_heldout.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    labels, vals, cols = [], [], []
    cmap = {"A1": "#4a7ab5", "A2": "#9bbb59", "A3": "#c0504d"}
    for n in names:
        for i, x in enumerate(ptab[n]["rel_change"]):
            labels.append(n + (f"[{'uns'[i] if False else ['u', 'n', 's'][i]}]" if len(ptab[n]["rel_change"]) > 1 else "")); vals.append(100 * x); cols.append(cmap[lay[n]])
    ax.bar(range(len(vals)), np.clip(vals, -100, 100), color=cols)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=90, fontsize=7); ax.set_ylabel("layered vs joint [%] (clipped at ±100)")
    ax.axhline(0, color="k", lw=0.5); ax.set_title("parameter change, layered vs joint (blue A1 steering, green A2 drivetrain, red A3 tires/chassis)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_layers_params.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
