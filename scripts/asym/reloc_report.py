"""Per full-stack race run: slam_node relocalization outcomes, SLAM error, late steps, RTF, laps (run_fullstack.sh race outputs).

    python scripts/asym/reloc_report.py --out OUT/reloc_runs.json NAME=<run dir> [NAME=<run dir> ...] > table.md

From ``launch.log`` (slam_node INFO lines ``relocalization: <Verdict> in .. ms (best Some(a), second Some(b)) [-> applied]
decision <Decision>, offset <m> m <deg> deg``): every search with its time after the race start, verdict, scores, decision
and offset from the estimate. Classes: near (< 1 m: confirms the estimate), far (> 3 m: a look-alike unless the estimate was
lost), Ambiguous (refused: best and second too close). A far result is "held" (decision Hold) or "applied" ("-> applied").
The truth pose at each search's time (odom_est_truth.csv, /sim/truth/odom in the hall frame F) is stored for the figure.
SLAM error: /car_state/odom (SLAM) against the truth, one SE2 fit of the SLAM map frame onto F over the run (as
analyze_fullstack.py), RMSE / p95 / max of the position error. Late steps and RTF from sim_summary.json, load from
load_start.txt / load_end.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

PAT = re.compile(r"\[(\d{10}\.\d+)\] \[slam_node\]: relocalization: (\w+) in (\d+) ms \(best Some\(([\d.]+)\), second (?:Some\(([\d.]+)\)|None)\)(.*)")


def se2_fit(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    return R, mb - R @ ma


def slam_error(csv: str) -> dict:
    d = pd.read_csv(csv)
    e, t = d[d.topic == "est"].sort_values("stamp"), d[d.topic == "truth"].sort_values("stamp")
    ti = np.clip(np.searchsorted(t.stamp.values, e.stamp.values), 0, len(t) - 1)
    T = t.iloc[ti]
    ok = np.abs(T.stamp.values - e.stamp.values) < 0.02
    A, B = e[["x", "y"]].values[ok], T[["x", "y"]].values[ok]
    R, tt = se2_fit(A, B)
    err = np.linalg.norm((R @ A.T).T + tt - B, axis=1)
    return {"rmse": float(np.sqrt((err ** 2).mean())), "p95": float(np.percentile(err, 95)), "max": float(err.max()),
            "n": int(ok.sum()), "fit_yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))}


def run_report(d: str) -> dict:
    S = json.load(open(os.path.join(d, "sim_summary.json")))
    csv = os.path.join(d, "odom_est_truth.csv")
    tr = None
    if os.path.isfile(csv):
        df = pd.read_csv(csv)
        tr = df[df.topic == "truth"].sort_values("stamp")
        t0 = float(tr.stamp.min())
    else:
        t0 = None
    ev = []
    for line in open(os.path.join(d, "launch.log"), errors="replace"):
        m = PAT.search(line)
        if not m:
            continue
        ts = float(m.group(1))
        if t0 is None:
            t0 = ts
        rest = m.group(6)
        off = re.search(r"offset ([\d.]+) m ([-\d.]+) deg", rest)
        dec = re.search(r"decision (\w+)", rest)
        e = {"t": round(ts - t0, 2), "verdict": m.group(2), "ms": int(m.group(3)), "best": float(m.group(4)),
             "second": float(m.group(5)) if m.group(5) else None, "applied": "applied" in rest,
             "decision": dec.group(1) if dec else None,
             "offset_m": float(off.group(1)) if off else None, "offset_deg": float(off.group(2)) if off else None}
        if tr is not None:
            i = int(np.clip(np.searchsorted(tr.stamp.values, ts), 0, len(tr) - 1))
            e["truth_F"] = [round(float(tr.x.values[i]), 3), round(float(tr.y.values[i]), 3), round(float(tr.yaw.values[i]), 4)]
        ev.append(e)
    near = [e for e in ev if e["verdict"] != "Ambiguous" and (e["offset_m"] is None or e["offset_m"] < 1.0)]
    far = [e for e in ev if e["verdict"] != "Ambiguous" and e["offset_m"] is not None and e["offset_m"] > 3.0]
    mid = [e for e in ev if e["verdict"] != "Ambiguous" and e["offset_m"] is not None and 1.0 <= e["offset_m"] <= 3.0]
    rd = lambda f: open(os.path.join(d, f)).read().rsplit(":", 1)[-1].split()[0] if os.path.isfile(os.path.join(d, f)) else "?"
    out = {"run_dir": d, "late_steps": S.get("late_steps"), "rtf": S.get("rtf"), "load_start": rd("load_start.txt"),
           "load_end": rd("load_end.txt"), "wall_contacts": S.get("wall_contacts"), "contact_times": S.get("wall_contact_times"),
           "n_search": len(ev), "n_ambiguous": sum(e["verdict"] == "Ambiguous" for e in ev), "n_near": len(near),
           "n_mid_1_3m": len(mid), "n_far_held": sum(not e["applied"] for e in far), "n_far_applied": sum(e["applied"] for e in far),
           "far": far, "mid": mid, "events": ev}
    if os.path.isfile(csv):
        out["slam"] = slam_error(csv)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=<run dir>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    print("| run | late steps | RTF | load start -> end | searches | near (<1 m) | 1-3 m | far (>3 m) held | far applied (s after start: offset) | Ambiguous | SLAM RMSE / p95 / max [m] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in (r.split("=", 1) for r in a.runs):
        r = run_report(d)
        res[name] = r
        app = "; ".join(f"{e['t']:.1f} s: {e['offset_m']:.1f} m {e['offset_deg']:.0f} deg" for e in r["far"] if e["applied"]) or "none"
        held = r["n_far_held"]
        hl = ", ".join(f"{e['offset_m']:.1f} m {e['offset_deg']:.0f} deg" for e in r["far"] if not e["applied"])
        held_s = f"{held} ({hl})" if held else "0"
        sl = r.get("slam")
        sls = f"{sl['rmse']:.3f} / {sl['p95']:.3f} / {sl['max']:.3f}" if sl else "not recorded"
        print(f"| {name} | {r['late_steps']} | {r['rtf']:.3f} | {r['load_start']} -> {r['load_end']} | {r['n_search']} | {r['n_near']} | "
              f"{r['n_mid_1_3m']} | {held_s} | {app} | {r['n_ambiguous']} | {sls} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
