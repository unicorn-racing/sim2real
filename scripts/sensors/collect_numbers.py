#!/usr/bin/env python3
"""Collect the stream-C (steps 1, 4, 5) results of one results folder into ``numbers.json``."""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    R = ap.parse_args().results

    def load(p):
        with open(os.path.join(R, p)) as f:
            return json.load(f)

    per = pd.read_csv(os.path.join(R, "mount", "mount_per_run.csv"))

    def q(route, state, k):
        s = per[(per.route == route) & (per.state == state)][k]
        return {"median_runs": round(float(s.median()), 4), "p10": round(float(s.quantile(.1)), 4),
                "p90": round(float(s.quantile(.9)), 4), "std_runs": round(float(s.std()), 4), "runs": int(len(s))}

    mount = {f"{r}/{s}": {k: q(r, s, k) for k in ("pitch_deg", "roll_deg", "h_lidar", "h_imu", "h_laser", "h_base")}
             for r in ("a_glim", "b_icp", "c_direct") for s in ("rest", "cruise")}
    fp = load("floor/floor_plane.json")
    fp.pop("floor_residual_hist_all_points", None)
    hv = load("hokuyo_vs_mid360/hokuyo_vs_mid360.json")
    hv.pop("grid", None)
    out = {"status": "ESTIMATES (no tape measurement); methods in scripts/sensors/*.py docstrings",
           "conventions": "pitch > 0 = nose down (as UNICORN_5._quat_pitch); roll > 0 = left side up; "
                          "heights above the floor [m]",
           "floor_plane": fp, "mid360_mount_vs_floor": mount,
           "icp": load("mount/mount_summary.json").get("icp"),
           "imu_height_map_based": load("heights/heights_summary.json"),
           "hokuyo_height_floor_line_dynamics": load("hokuyo_height/hokuyo_height.json"),
           "hokuyo_vs_mid360_rest": hv,
           "extract_summary": load("extract_summary/extract_summary.json"),
           "pattern_compare_sim_csv": load("pattern_compare/compare_pattern.json")}
    with open(os.path.join(R, "numbers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(R, "numbers.json"))


if __name__ == "__main__":
    main()
