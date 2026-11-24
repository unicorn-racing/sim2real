"""Per-day calibration of another session (here 2026-08-07): only the quantities that legitimately change from day to day.

    ~/miniforge3/envs/rsim/bin/python -B sysid/day_calib.py PREP_DIR OUT.json --fit run,run --test run,run [--ref-prep DIR]

1. ERPM per m/s (wheel rolling radius x tire set): the estimator of sysid/actuators.erpm_gain (median ERPM / vx on straight,
   steady samples: |ax| < 0.7, |r| < 0.1, vx > 1, |vy| < 0.15), per run.
2. Steering zero (servo value at zero wheel angle): the estimator of sysid/replay_real_commands.kinematic_samples / zero_fit
   (quasi-kinematic samples, lag 0.08 s, L = 0.33, mask with this day's ERPM per m/s); the headline value keeps the model's
   gain 1.4622 fixed (`s0_fixed_gain`), the free-gain least squares is reported as a check of the gain.
3. Checks only (not used): IMU axis yaw from straight driving (rear axle vy = 0 -> eps = atan(-vy_i / vx_i)), battery
   rest voltage / sag / internal resistance (v_in = V_rest - R i_in), the same numbers for the 2026-11-11 runs with --ref-prep.
Day values = from the --fit runs only; the --test runs (the scored ones) are reported per run to show how well the value holds.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SG_MODEL = 1.4622
L_WB, LAG = 0.33, 0.08


def load(prep, run):
    """prep: one folder or several joined with ':' (the first that has the run)."""
    for p in prep.split(":"):
        if os.path.exists(os.path.join(p, run + ".npz")):
            C.PREP = p
            return C.load(run)
    raise FileNotFoundError(f"{run} not in {prep}")


def erpm_k(d):
    t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; ax = np.gradient(vx, t)
    m = (np.abs(ax) < 0.7) & (np.abs(r) < 0.1) & (vx > 1.0) & (np.abs(d["vy_i"]) < 0.15)
    return (float(np.median(d["erpm"][m] / vx[m])), int(m.sum())) if m.sum() > 100 else (float("nan"), int(m.sum()))


def kin(d, k):
    t = d["t"]; vx = d["vx_i"]; r = d["r_lp"]; sv = np.interp(t - LAG, t, d["servo"]); vw = d["erpm"] / k
    ay = vx * r; ax = np.gradient(vx, t)
    m = (vx > 0.8) & (np.abs(ay) < 0.8) & (np.abs(ax) < 1.0) & (np.abs(vw - vx) < 0.15) & (np.abs(d["vy_i"]) < 0.25)
    m &= d["cmd_age"] < 0.1                                          # the command stream is live (it starts seconds after the bag)
    return sv[m], np.arctan(L_WB * r[m] / vx[m])


def zero_fit(sv, y):
    n = len(sv); out = dict(n=int(n))
    if n >= 50 and np.ptp(sv) > 0:
        co = np.linalg.lstsq(np.c_[sv, np.ones(n)], y, rcond=None)[0]
        out.update(s0_ls=float(-co[1] / co[0]), gain_ls=float(co[0]), rms_ls_deg=float(np.degrees(np.std(y - np.c_[sv, np.ones(n)] @ co))))
    if n >= 1:
        out.update(s0_fixed_gain=float(np.mean(sv - y / SG_MODEL)), s0_median_147=float(np.median(sv - y / 1.47)))
    return out


def axis_yaw(d):
    m = (np.abs(d["r_lp"]) < 0.05) & (d["vx_i"] > 1.0) & (np.abs(np.gradient(d["vx_i"], d["t"])) < 1.0)
    return (float(np.degrees(np.median(np.arctan2(-d["vy_i"][m], d["vx_i"][m])))), int(m.sum())) if m.sum() > 100 else (float("nan"), int(m.sum()))


def battery(d):
    v, i = d["v_in"], d["i_in"]
    rest = np.abs(i) < 0.5
    A = np.c_[np.ones(len(v)), -i]; co = np.linalg.lstsq(A, v, rcond=None)[0]
    return dict(v_rest_first=float(np.median(v[rest][:2000])) if rest.any() else float("nan"), v_min=float(v.min()), v_max=float(v.max()),
                fit_V_rest=float(co[0]), fit_R_ohm=float(co[1]), sag_p99_V=float(co[0] - np.percentile(v, 1)), i_in_p99=float(np.percentile(i, 99)))


def session(prep, runs, k_day=None):
    rows = {}
    for run in runs:
        d = load(prep, run)
        k, nk = erpm_k(d)
        kk = k_day if k_day else (k if np.isfinite(k) else 3172.0)
        sv, y = kin(d, kk)
        e, ne = axis_yaw(d)
        rows[run] = dict(erpm_per_mps=k, n_erpm=nk, steer=zero_fit(sv, y), axis_yaw_deg=e, n_axis=ne, battery=battery(d), _sv=sv, _y=y)
    return rows


def pooled(rows, runs):
    k = np.array([rows[r]["erpm_per_mps"] for r in runs if np.isfinite(rows[r]["erpm_per_mps"])])
    sv = np.concatenate([rows[r]["_sv"] for r in runs]); y = np.concatenate([rows[r]["_y"] for r in runs])
    return dict(erpm_per_mps_median=float(np.median(k)) if len(k) else float("nan"), erpm_runs=int(len(k)), steer=zero_fit(sv, y))


def clean(rows):
    return {r: {k: v for k, v in x.items() if not k.startswith("_")} for r, x in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prep"); ap.add_argument("out"); ap.add_argument("--fit", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--ref-prep", default=""); ap.add_argument("--ref-runs", default="")
    a = ap.parse_args()
    fit = a.fit.split(","); test = a.test.split(",")
    rows = session(a.prep, fit + test)
    k_day = pooled(rows, [r for r in fit if np.isfinite(rows[r]["erpm_per_mps"])] or fit)["erpm_per_mps_median"]
    rows = session(a.prep, fit + test, k_day)                         # steering mask with the day's ERPM per m/s
    res = dict(fit_runs=fit, test_runs=test, day=pooled(rows, fit), test_pooled=pooled(rows, test), per_run=clean(rows))
    if a.ref_prep:
        rr = a.ref_runs.split(",")
        ref = {}
        for c in C.CONDS:
            runs = [r for r in rr if C.cond_of(r) == c]
            if not runs:
                continue
            k = {r: erpm_k(load(a.ref_prep, r))[0] for r in runs}
            kk = float(np.nanmedian(list(k.values())))
            rws = session(a.ref_prep, runs, kk)
            ref[c] = dict(runs=runs, erpm_per_mps_median=kk, erpm_per_run=k, pooled=pooled(rws, runs), per_run=clean(rws))
        res["ref_1111"] = ref
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(dict(day=res["day"], test_pooled=res["test_pooled"]), indent=1))
    for r, x in res["per_run"].items():
        print(f"{r:24s} K {x['erpm_per_mps']:7.1f} (n {x['n_erpm']:5d})  s0 fixed-gain {x['steer'].get('s0_fixed_gain', np.nan):.4f} ls {x['steer'].get('s0_ls', np.nan):.4f} "
              f"gain_ls {x['steer'].get('gain_ls', np.nan):.3f} (n {x['steer']['n']})  axis yaw {x['axis_yaw_deg']:+.2f} deg  V {x['battery']['v_max']:.1f}-{x['battery']['v_min']:.1f} R {x['battery']['fit_R_ohm']:.4f}")
    for c, x in res.get("ref_1111", {}).items():
        print(f"11-11 {c:10s} K {x['erpm_per_mps_median']:.1f}  s0 fixed-gain {x['pooled']['steer'].get('s0_fixed_gain', np.nan):.4f} ls {x['pooled']['steer'].get('s0_ls', np.nan):.4f} gain_ls {x['pooled']['steer'].get('gain_ls', np.nan):.3f}  "
              f"axis yaw {np.nanmedian([v['axis_yaw_deg'] for v in x['per_run'].values()]):+.2f} deg  R {np.median([v['battery']['fit_R_ohm'] for v in x['per_run'].values()]):.4f}")


if __name__ == "__main__":
    main()
