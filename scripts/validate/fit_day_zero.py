"""Steering zero of another day, fitted with the fitted model itself (numpy backend, w2 windows) on calibration runs.

    python scripts/validate/fit_day_zero.py --session S.yaml --runs mapping_1 --out OUT.json [--params P] [--heading-fix]

For every servo zero s0 on a grid: the numpy model (everything else as in vehicle_params) is rolled over the w2 windows of the
given runs; recorded are the mean yaw-rate bias at 1 s (rbias@1, + = model turns more to the left than the car) and the
mean 1 s / 2 s position drift. The day zero is where the window-pooled yaw-rate bias crosses 0 (linear interpolation);
the position-optimal s0 is reported as a check. Only the steering zero changes; the runs used here must not be scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import windows as W  # noqa: E402
import scores as S  # noqa: E402
import session as SE  # noqa: E402
from backends import NumpyBackend  # noqa: E402
from run_validate import rollout, to_imu  # noqa: E402


def score(params, runs):
    p = W.PROTOCOLS["w2"]; cal = W.calib(params)
    ws = W.build_windows(p, cal["kerpm"], runs)
    bk = NumpyBackend(params, dt=p.grid_dt)
    out = {}
    for cond in sorted(set(ws.cond.tolist())):
        idx = np.flatnonzero(ws.cond == cond)
        b = W.make_batch(ws, idx, params, bk.dt)
        gt = W.truth(ws, idx, cal["kerpm"])
        wm = S.window_metrics(to_imu(cal, rollout(bk, b, 1), gt), gt, p.horizons, p.grid_dt)
        for k, v in wm.items():
            out.setdefault(k, []).append(v)
    return {k: float(np.nanmean(np.concatenate(v))) for k, v in out.items()}, len(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=W.PARAMS_FILE); ap.add_argument("--heading-fix", action="store_true"); ap.add_argument("--heading-legacy", action="store_true")
    ap.add_argument("--grid", default="0.44,0.53,0.0025")
    a = ap.parse_args()
    if a.heading_fix:
        W.HEADING_SIGN = -1.0
    if getattr(a, "heading_legacy", False):
        W.HEADING_SIGN = 1.0
    s = SE.load(a.session); base = SE.apply_params(W.load_params(a.params), s); W.set_session(s)
    runs = a.runs.split(",")
    lo, hi, st = (float(v) for v in a.grid.split(","))
    rows = []
    for s0 in np.arange(lo, hi + 1e-9, st):
        p = json.loads(json.dumps(base)); p["model"]["steering"]["servo_zero"] = float(s0)
        m, n = score(p, runs)
        W._DELTA.clear()
        rows.append(dict(s0=float(s0), rbias1=m["rbias@1.0"], pos1=m["pos@1.0"], pos2=m["pos@2.0"], yaw1=m["yaw@1.0"], n=n))
        print(f"s0 {s0:.4f}  rbias@1 {m['rbias@1.0']:+.4f} rad/s  pos@1 {m['pos@1.0']:.4f}  pos@2 {m['pos@2.0']:.4f} m  ({n} windows)", flush=True)
    s0s = np.array([r["s0"] for r in rows]); rb = np.array([r["rbias1"] for r in rows]); p1 = np.array([r["pos1"] for r in rows])
    i = np.flatnonzero(np.sign(rb[:-1]) != np.sign(rb[1:]))
    z = float(s0s[i[0]] - rb[i[0]] * (s0s[i[0] + 1] - s0s[i[0]]) / (rb[i[0] + 1] - rb[i[0]])) if len(i) else float("nan")
    res = dict(session=os.path.abspath(a.session), runs=runs, params=os.path.abspath(a.params), heading_sign=W.HEADING_SIGN,
               s0_rbias_zero=z, s0_pos1_min=float(s0s[np.argmin(p1)]), grid=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"steering zero: rbias = 0 at {z:.4f}; pos@1 minimal at {res['s0_pos1_min']:.4f}")


if __name__ == "__main__":
    main()
