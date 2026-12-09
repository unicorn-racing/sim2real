"""Top view: duct oval vs asymmetric layout, the laps the stack drove, and where slam_node's far (> 3 m) relocalization
candidates came up (the car's true pose at that search; held = refused/held, applied = the pose jumped there).

    python scripts/asym/fig_topview_compare.py --out fig.png \
        --panel "hall_oval_v1=OVAL_RELOC.json" --panel "hall_asym_v1=ASYM_RELOC.json" [--symmetry symmetry.json]

Each RELOC.json is reloc_report.py output (runs with their run_dir; trace.csv there gives the driven path in F).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", action="append", required=True, help="layout=reloc_report json")
    ap.add_argument("--symmetry", default="", help="symmetry_score.py json (adds the scores to the titles)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from unicorn_sim import paths
    from unicorn_sim.preview import hall_slice
    from unicorn_sim.worlds.duct.layout import closed_polyline, load_layout

    sym = json.load(open(a.symmetry)) if a.symmetry else {}
    hp, _ = hall_slice(paths.hall_raycast_npz("hall_v2"))
    fig, axs = plt.subplots(1, len(a.panel), figsize=(6.2 * len(a.panel), 7.4))
    axs = np.atleast_1d(axs)
    cols = plt.get_cmap("tab10")
    for ax, spec in zip(axs, a.panel):
        name, js = spec.split("=", 1)
        lay = load_layout(name)
        R = json.load(open(js))
        ax.plot(hp[:, 0], hp[:, 1], ".", ms=0.4, color="0.75")
        for r in lay.runs_hall():
            p = closed_polyline(r["points"])
            ax.plot(p[:, 0], p[:, 1], "-", color="0.35", lw=3.2, solid_capstyle="round")
        nh = na = nm = 0
        n_all = sum(len(rr["far"]) for rr in R.values())
        no_truth = [run for run, rr in R.items() if not any("truth_F" in e for e in rr["events"])]
        for k, (run, rr) in enumerate(R.items()):
            for e in rr.get("mid", []):
                if "truth_F" in e:
                    nm += 1
                    ax.plot(e["truth_F"][0], e["truth_F"][1], "D", ms=7, mec="k", mfc="mediumpurple" if not e["applied"] else "purple", zorder=4)
            tr = pd.read_csv(os.path.join(rr["run_dir"], "trace.csv"))
            ax.plot(tr.x, tr.y, "-", lw=0.6, color=cols(k % 10), alpha=0.7, label=f"{run} (truth path)")
            for e in rr["far"]:
                if "truth_F" not in e:
                    continue
                x, y, _ = e["truth_F"]
                if e["applied"]:
                    na += 1
                    ax.plot(x, y, "X", ms=11, mec="k", mfc="crimson", zorder=5)
                else:
                    nh += 1
                    ax.plot(x, y, "o", ms=7, mec="k", mfc="orange", alpha=0.85, zorder=4)
        ax.plot([], [], "o", ms=7, mec="k", mfc="orange", label=f"far candidate held ({nh})")
        ax.plot([], [], "X", ms=11, mec="k", mfc="crimson", label=f"far candidate applied ({na})")
        ax.plot([], [], "D", ms=7, mec="k", mfc="purple", label=f"1-3 m result (held light / applied dark) ({nm})")
        sx, sy, syaw = lay.start_pose()
        ax.arrow(sx, sy, 0.9 * math.cos(syaw), 0.9 * math.sin(syaw), width=0.12, color="k", zorder=6)
        cl = lay.centerline_hall()
        pad = 2.0
        ax.set_xlim(cl[:, 0].min() - pad, cl[:, 0].max() + pad)
        ax.set_ylim(cl[:, 1].min() - pad, cl[:, 1].max() + pad)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        t = f"{name}: {len(R)} race runs, {n_all} far candidates in all" + (f" (no truth recorded in {', '.join(no_truth)}: not drawn)" if no_truth else "")
        if name in sym:
            sm, sl = sym[name]["self_match"], sym[name]["scan_lookalike"]["rot"]
            t += (f"\nmap self-match: rot180 {sm['rot180']['score']:.2f}, rot90 {max(sm['rot90']['score'], sm['rot270']['score']):.2f}, "
                  f"mirror {sm['mirror']['score']:.2f}\nrotated scan look-alike ratio: median {sl['ratio_median']:.2f}, max {sl['ratio_max']:.2f}")
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("x [m] (hall frame F)")
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Where slam_node's far (> 3 m) relocalization candidates came up (marker = true car pose at the search)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.out, dpi=130)
    print(a.out)


if __name__ == "__main__":
    main()
