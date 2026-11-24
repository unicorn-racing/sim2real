"""Difference between two validation results (two folders written by run_validate.py).

    python scripts/validate/diff.py A B [--out DIR] [--metrics pos,yaw,rmse_r] [--boot 2000]

For every protocol both have: the group summaries side by side (A, B, B - A, B / A - 1) in A's summary style, and a
paired comparison over the windows both scored (matched by protocol, run and window start): mean of B - A per window
with a 95 % bootstrap interval that resamples runs (windows of one run are correlated), the share of windows where B is
better, and the largest per-window difference (|B - A| max: 0 means bit-identical scores).
Writes diff.md (and diff.json) into --out (default: B), prints the markdown.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import scores as S  # noqa: E402

GROUPS = ("grip/all", "slip/all", "slip_nospin/all", "spin/all")


def load_windows(d):
    z = np.load(os.path.join(d, "windows.npz"))
    out = {}
    for k in z.files:
        p, name = k.split("__", 1)
        out.setdefault(p, {})[name] = z[k]
    return out


def cluster_boot(diff, runs, n_boot, rng):
    u = np.unique(runs)
    by = [diff[runs == r] for r in u]
    sums = np.array([b.sum() for b in by]); cnts = np.array([len(b) for b in by])
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def value(e, style, k):
    if k not in e[style]:
        return None
    v = e[style][k]
    return v[0] if style == "across_runs" else v.get("mean", v.get("rms"))


def label(s):
    """Readable name of a setting from its scores.json meta (the run's own label does not say the device)."""
    b = s["meta"].get("backend", {})
    if b.get("name") == "physx":
        dev = "GPU" if "cuda" in str(b.get("device", "")) else "CPU"
        rst = f"settle {b.get('settle_s')} s" + ("" if b.get("set_steer", True) else ", 11-15 reset")
        return f"physx {b.get('suspension')} ({dev}, {rst})"
    if b.get("name") == "single_track":
        return "RacingSim single_track (5 ms)"
    if b.get("name") == "numpy":
        dts = sorted({str(v.get("dt")) for v in b.get("per_protocol", {}).values()})
        return f"fitted model, numpy (dt {'/'.join(dts)} s)"
    return s["meta"].get("label", "?")


def table_many(dirs, out, floor_json=""):
    """One table, one row per setting: the headline numbers of every protocol (mean across runs for w2 / w5, pooled for the
    replays), plus the physx settle error and, if given, the E0 floor."""
    rows = [(S.load_scores(d), d) for d in dirs]
    md = ["# First score table", ""]
    spec = [("w2", "across_runs", (1.0, 2.0), "held-out windows (sysid table), mean ± std across runs"),
            ("w5", "across_runs", (1.0, 2.0, 5.0), "5 s windows every 0.4 s, mean ± std across runs"),
            ("reset2", "pooled", (2.0,), "whole-run replay, reset every 2 s, pooled mean (p90)"),
            ("reset5", "pooled", (5.0,), "whole-run replay, reset every 5 s, pooled mean (p90)"),
            ("h1115", "pooled", (1.0, 2.0), "2026-11-15 replay windows (normal tires), pooled mean (p90)")]
    for name, style, hz, title in spec:
        have = [(s, d) for s, d in rows if name in s["protocols"]]
        if not have:
            continue
        md += [f"## {name}: {title}", ""]
        for g in ("grip/all", "slip/all", "slip_nospin/all", "spin/all"):
            md += [f"**{g.replace('/all', '')}**", "", "| setting | n windows | " + " | ".join(f"pos {T} s [m] | yaw {T} s [deg]" for T in hz) +
                   f" | yaw-rate RMSE {hz[0]} s [rad/s] | vx RMSE {hz[0]} s [m/s] | vy RMSE {hz[0]} s [m/s] | wall [s] |",
                   "|---|---|" + "---|---|" * len(hz) + "---|---|---|---|"]
            for s, d in have:
                ps = s["protocols"][name]; e = ps["groups"].get(g)
                if not e:
                    continue
                cells = []
                for T in hz:
                    cells += [S._fmt(e, f"pos@{T}", style), S._fmt(e, f"yaw@{T}", style, 1)]
                cells += [S._fmt(e, f"rmse_r@{hz[0]}", style), S._fmt(e, f"rmse_vxm@{hz[0]}", style), S._fmt(e, f"rmse_vym@{hz[0]}", style)]
                md.append(f"| {label(s)} | {e['n_windows']} | " + " | ".join(cells) + f" | {ps['wall_s']:.0f} |")
            md.append("")
    se = [(s, d) for s, d in rows if any("settle_error" in p for p in s["protocols"].values())]
    if se:
        md += ["## physx settle window (w2): error at its end against the measured state, mean (p90); velocities RMS", "",
               "| setting | settle [s] | group | position [m] | heading [deg] | vx [m/s] | vy [m/s] | yaw rate [rad/s] | wheel speed [m/s] |",
               "|---|---|---|---|---|---|---|---|---|"]
        for s, d in se:
            st = s["protocols"].get("w2", {}).get("settle_error")
            if not st:
                continue
            for g, e in st["groups"].items():
                if g == "all":
                    continue
                md.append(f"| {label(s)} | {st['settle_s']} | {g} | {e['pos'][0]:.3f} ({e['pos'][1]:.3f}) | {e['yaw'][0]:.2f} ({e['yaw'][1]:.2f}) | "
                          f"{e['vx']:.3f} | {e['vy']:.3f} | {e['r']:.3f} | {e['vw']:.3f} |")
        md.append("")
    md += ["## Settings", ""] + [f"- {label(s)}: `{d}`; {json.dumps(s['meta']['backend'])}; wall {s['meta']['wall_s']:.0f} s, "
                                  f"code {s['meta']['git'].get('commit', '')[:10]}" for s, d in rows]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "scores_table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    if "--table" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--table", nargs="+", required=True)
        ap.add_argument("--out", required=True)
        a = ap.parse_args()
        table_many(a.table, a.out)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--out", default="")
    ap.add_argument("--metrics", default="pos,yaw,rmse_r,rmse_vxm,rmse_vym")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    A, B = S.load_scores(args.a), S.load_scores(args.b)
    WA, WB = load_windows(args.a), load_windows(args.b)
    la, lb = label(A), label(B)
    rng = np.random.default_rng(args.seed)
    qs = [q for q in args.metrics.split(",") if q]
    md = [f"# {lb} vs {la}", "", f"- A: `{args.a}` ({la}), {A['meta']['git'].get('commit', '')[:10]}", f"- B: `{args.b}` ({lb}), {B['meta']['git'].get('commit', '')[:10]}", ""]
    js = {}
    for name in A["protocols"]:
        if name not in B["protocols"]:
            continue
        pa, pb = A["protocols"][name], B["protocols"][name]
        style = pa["summary_style"]
        md += [f"## {name}", "", f"Group summaries ({'mean across runs' if style == 'across_runs' else 'pooled mean / RMS'}); windows A {pa['n_windows']}, B {pb['n_windows']}.", "",
               "| group | T [s] | metric | A | B | B - A | B / A - 1 |", "|---|---|---|---|---|---|---|"]
        for g in GROUPS:
            ea, eb = pa["groups"].get(g), pb["groups"].get(g)
            if not ea or not eb:
                continue
            for T in pa["horizons"]:
                for q in qs:
                    k = f"{q}@{T}"
                    va, vb = value(ea, style, k), value(eb, style, k)
                    if va is None or vb is None:
                        continue
                    md.append(f"| {g.replace('/all', '')} | {T} | {q} | {va:.4f} | {vb:.4f} | {vb - va:+.4f} | {100 * (vb / va - 1) if va else float('nan'):+.1f} % |")
        # paired, per window
        wa, wb = WA.get(name), WB.get(name)
        if wa is None or wb is None:
            continue
        ka = {k: i for i, k in enumerate(wa["key"].tolist())}
        common = [(ka[k], j) for j, k in enumerate(wb["key"].tolist()) if k in ka]
        if not common:
            md += ["", "no common windows", ""]; continue
        ia = np.array([c[0] for c in common]); ib = np.array([c[1] for c in common])
        md += ["", f"Paired over the {len(common)} common windows: mean of B - A per window, 95 % bootstrap interval over runs, share of windows with B < A, max |B - A|.", "",
               "| group | T [s] | metric | n | mean A | mean B | mean B - A [95 % CI] | B better | max abs diff |", "|---|---|---|---|---|---|---|---|---|"]
        kind = wa["kind"][ia]; spin = wa["spin"][ia].astype(bool); run = wa["run"][ia]
        masks = {"grip": kind == "grip", "slip": kind == "slip", "slip_nospin": (kind == "slip") & ~spin, "spin": spin, "all": np.ones(len(ia), bool)}
        js[name] = {}
        for g, m in masks.items():
            if not m.any():
                continue
            for T in pa["horizons"]:
                for q in qs:
                    k = f"m_{q}@{T}"
                    if k not in wa or k not in wb:
                        continue
                    a_, b_ = wa[k][ia][m], wb[k][ib][m]
                    d = b_ - a_
                    lo, hi = cluster_boot(d, run[m], args.boot, rng) if len(np.unique(run[m])) > 1 else (float("nan"), float("nan"))
                    md.append(f"| {g} | {T} | {q} | {m.sum()} | {a_.mean():.4f} | {b_.mean():.4f} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                              f"{100 * np.mean(b_ < a_):.0f} % | {np.max(np.abs(d)):.2e} |")
                    js[name][f"{g}|{q}@{T}"] = dict(n=int(m.sum()), mean_a=float(a_.mean()), mean_b=float(b_.mean()), diff=float(d.mean()), ci=[lo, hi],
                                                   b_better=float(np.mean(b_ < a_)), max_abs=float(np.max(np.abs(d))))
        md.append("")
    out = args.out or args.b
    os.makedirs(out, exist_ok=True)
    tag = f"diff_{os.path.basename(os.path.normpath(args.a))}__{os.path.basename(os.path.normpath(args.b))}"
    with open(os.path.join(out, tag + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, tag + ".json"), "w") as f:
        json.dump(dict(a=args.a, b=args.b, protocols=js), f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
