#!/usr/bin/env python3
"""Hokuyo height above the floor from how its floor-return line follows the body attitude. ESTIMATE.

Per scan the floor returns lie on ``1/r = A cos b + B sin b`` (``fit_floor_returns.py --stage label``).
For a scan plane at height h, pitched theta (nose down +) and rolled phi (left up +) against the floor,
``A = sin(theta) / h`` and ``B = -sin(phi) cos(theta)... / h`` (``compare_scan_real.plane_angles``). The mount
tilt only shifts A and B; the body's own pitch and roll change them by ``1 / h`` per radian. So

* OLS: regress A on the GLIM body pitch and B on the GLIM body roll (relative to the floor), h = 1 / slope;
* IV: the same with the IMU specific force as instrument (h = (d attitude / d f) / (d A / d f)), which
  removes the bias of noise in the GLIM attitude.

Scans with >= 60 floor inliers spanning >= 40 deg, speed > 1 m/s, no spin. Per run and pooled.
Output: ``hokuyo_height.json``, ``hokuyo_height.csv``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="fit_floor_returns.py --stage label work folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # compare_scan_real parses argv at import; give it a numpy-only stage
    sys.argv = [sys.argv[0], "--stage", "compare"]
    sys.path.insert(0, os.path.join(HERE, ".."))
    import compare_scan_real as C  # noqa: E402
    calib = C.load_calib()
    rows, pool = [], {k: [] for k in ("A", "B", "p", "r", "fx", "fy", "run")}
    for f in sorted(glob.glob(os.path.join(args.label, "label", "*.npz"))):
        name = os.path.basename(f)[:-4]
        L = np.load(f)
        run = C.RealRun(name, calib)
        idx = run.valid_scans()
        t_mid = run.t_scan[idx] + run.tau + 0.5 * run.span
        pitch, roll = run.attitude_V_floor(t_mid)
        fit = L["fit"]
        m = np.isfinite(fit[:, 0]) & (fit[:, 2] >= 60) & (fit[:, 3] >= 40) & (L["v"] > 1.0) & ~L["spin"]
        A, B = fit[m, 0], fit[m, 1]
        p, r, fx, fy = pitch[m], roll[m], L["fx"][m], L["fy"][m]
        row = {"run": name, "n": int(m.sum())}
        if m.sum() > 200:
            for lab, y, x, z, sgn in (("pitch", A, p, fx, 1.0), ("roll", B, r, fy, -1.0)):
                c = np.polyfit(x, y, 1)
                row[f"h_ols_{lab}"] = sgn / c[0]
                row[f"corr_{lab}"] = float(np.corrcoef(x, y)[0, 1])
                row[f"std_{lab}_deg"] = float(np.degrees(np.std(x)))
                cy = np.polyfit(z, y, 1)[0]
                cx = np.polyfit(z, x, 1)[0]
                row[f"h_iv_{lab}"] = sgn * cx / cy
            for k, v in (("A", A), ("B", B), ("p", p), ("r", r), ("fx", fx), ("fy", fy)):
                pool[k].append(v)
            pool["run"].append(np.full(len(A), name))
        rows.append(row)
        print(row, flush=True)
    P = {k: np.concatenate(v) for k, v in pool.items()}
    out = {"n_scans": int(len(P["A"])), "n_runs": int(sum(r["n"] > 200 for r in rows))}
    # pooled with per-run intercepts (demean per run)
    def demean(x):
        y = x.copy()
        for rn in np.unique(P["run"]):
            s = P["run"] == rn
            y[s] = x[s] - x[s].mean()
        return y
    for lab, y, x, z, sgn in (("pitch", "A", "p", "fx", 1.0), ("roll", "B", "r", "fy", -1.0)):
        Y, X, Z = demean(P[y]), demean(P[x]), demean(P[z])
        b = (X @ Y) / (X @ X)
        biv = (Z @ Y) / (Z @ X)
        out[f"h_ols_{lab}"] = sgn / b
        out[f"h_iv_{lab}"] = sgn / biv
        # bootstrap over runs
        rng = np.random.default_rng(0)
        runs = np.unique(P["run"])
        bs_ols, bs_iv = [], []
        for _ in range(500):
            pick = rng.choice(runs, len(runs))
            s = np.concatenate([np.flatnonzero(P["run"] == q) for q in pick])
            bs_ols.append(sgn * (X[s] @ X[s]) / (X[s] @ Y[s]))
            bs_iv.append(sgn * (Z[s] @ X[s]) / (Z[s] @ Y[s]))
        out[f"h_ols_{lab}_ci90"] = np.percentile(bs_ols, [5, 95]).tolist()
        out[f"h_iv_{lab}_ci90"] = np.percentile(bs_iv, [5, 95]).tolist()
    import pandas as pd
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "hokuyo_height.csv"), index=False, float_format="%.4f")
    df = pd.DataFrame([r for r in rows if r["n"] > 200])
    for k in ("h_ols_pitch", "h_iv_pitch", "h_ols_roll", "h_iv_roll"):
        out[f"{k}_runs_median"] = float(df[k].median())
        out[f"{k}_runs_p25_p75"] = np.percentile(df[k], [25, 75]).tolist()
    with open(os.path.join(args.out, "hokuyo_height.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
