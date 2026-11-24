#!/usr/bin/env python3
"""Real Mid-360 scan angles (all directions, no-return directions interpolated) against the simulator's
pattern CSV (``<assets>/car/devices/mid360/patterns/mid360-real-centr.csv``, ``unicorn_sim.paths.mid360_pattern_csv``).

Elevation (1 deg) and azimuth x elevation (10 x 2 deg) distributions, Jensen-Shannon divergence (base 2)
for one 0.1 s frame and for 1 s, using ``extract_bags.py``'s pattern file (consecutive frames).
Output: ``compare_pattern.json``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from unicorn_sim.paths import mid360_pattern_csv  # noqa: E402

CSV = mid360_pattern_csv()


def js(p, q):
    p = p / p.sum(); q = q / q.sum(); m = 0.5 * (p + q)
    f = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0))  # noqa
    return float(0.5 * f(p, m) + 0.5 * f(q, m))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pattern", required=True, help="pattern_<run>.npz from extract_bags.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    P = np.load(args.pattern)
    n = P["n"]; o = np.r_[0, np.cumsum(n)]
    az, el = P["az_deg"].astype(float), P["el_deg"].astype(float)
    S = np.loadtxt(CSV, delimiter=",", skiprows=1)
    s_az = (S[:, 1] + 180.0) % 360.0 - 180.0
    s_el = 90.0 - S[:, 2]
    eb = np.arange(-9, 55, 1.0); ab = np.linspace(-180, 180, 37); eb2 = np.arange(-9, 55, 2.0)
    out = {"sim_csv_points": int(len(S)), "sim_points_per_0.1s_if_200k_per_s": 20000,
           "real_points_per_frame_mean": float(n.mean()),
           "real_elevation_range_deg": [float(np.nanmin(el)), float(np.nanmax(el))],
           "sim_elevation_range_deg": [float(s_el.min()), float(s_el.max())]}
    for label, k in (("frame_0.1s", 1), ("accum_1s", 10)):
        ra, re = az[o[0]:o[k]], el[o[0]:o[k]]
        m = int(o[k] - o[0])
        sa, se = s_az[:m], s_el[:m]
        out[f"js_elevation_{label}"] = js(np.histogram(re, eb)[0] + 0.0, np.histogram(se, eb)[0] + 0.0)
        out[f"js_az_el_{label}"] = js(np.histogram2d(ra, re, (ab, eb2))[0].ravel() + 0.0,
                                      np.histogram2d(sa, se, (ab, eb2))[0].ravel() + 0.0)
        # real vs real (next block of frames) as the floor
        if o[2 * k] <= o[-1] and 2 * k <= len(n):
            ra2, re2 = az[o[k]:o[2 * k]], el[o[k]:o[2 * k]]
            out[f"js_elevation_{label}_real_vs_real_next"] = js(np.histogram(re, eb)[0] + 0.0,
                                                                np.histogram(re2, eb)[0] + 0.0)
            out[f"js_az_el_{label}_real_vs_real_next"] = js(
                np.histogram2d(ra, re, (ab, eb2))[0].ravel() + 0.0, np.histogram2d(ra2, re2, (ab, eb2))[0].ravel() + 0.0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "compare_pattern.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
