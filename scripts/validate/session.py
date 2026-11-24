"""Another recording session for the harness (hook for a second held-out session, e.g. sessions/ifac_0807.yaml).

A session file names a folder of prepared runs (the sysid prep format: the same keys as sysid/out/prep/<run>.npz) and,
per run, its class (grip / slip) and tire-set key, because run names of other days do not follow the 2026-11-11 naming
that sysid/common.py parses. Optional per-day values replace those of vehicle_params.yaml: `servo_zero` (the servo value
at zero wheel angle; the stack's own offset was 0.50 on 2026-08-07 against 0.41 on 2026-11-11), `erpm_per_mps` and `imu`
(x_ahead_of_rear_axle, y_left_of_cg, axis_yaw of that day's IMU mount; x_ahead_of_cg follows as x_ahead_of_rear_axle - lr).

    run_validate.py --session scripts/validate/sessions/ifac_0807.yaml ...

Every run listed is held out (scored). Without --session nothing changes (the 2026-11-11 split of sysid/common.py).
2026-08-07: bags -> sysid/convert_ifac.py -> sysid/prep_ifac.py -> prep folder; day values from sysid/day_calib.py (docs/validation.md 8).
"""
from __future__ import annotations

import copy
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402


def load(path: str) -> dict:
    with open(path) as f:
        s = yaml.safe_load(f)
    if not s.get("runs"):
        raise ValueError(f"{path}: no runs")
    for run, e in s["runs"].items():
        if e.get("kind") not in ("grip", "slip"):
            raise ValueError(f"{path}: run {run}: kind must be grip or slip")
        if "cond" not in e:
            raise ValueError(f"{path}: run {run}: cond (tire-set key of vehicle_params.yaml) missing")
    prep = s["prep"] = s2r_paths.expand(s.get("prep") or "")   # ${SIM2REAL_RESULTS}/... in the file
    if not prep or not os.path.isdir(prep):
        raise FileNotFoundError(f"{path}: prepared runs not found ({prep!r}); convert the bags first (docs/validation.md, section 7)")
    missing = [r for r in s["runs"] if not os.path.exists(os.path.join(prep, r + ".npz"))]
    if missing:
        raise FileNotFoundError(f"{path}: prepared runs missing in {prep}: {missing}")
    s["_path"] = os.path.abspath(path)
    return s


def apply_params(params: dict, s: dict) -> dict:
    """vehicle_params with the session's per-day values (a copy)."""
    p = copy.deepcopy(params)
    if s.get("servo_zero") is not None:
        p["model"]["steering"]["servo_zero"] = float(s["servo_zero"])
    if s.get("erpm_per_mps"):
        p["model"]["erpm_per_mps"].update({k: float(v) for k, v in s["erpm_per_mps"].items()})
    if s.get("imu"):                                         # that day's IMU mount (another unit; prep data are at the IMU point)
        im = p["model"]["imu"]; lr = p["model"]["geometry"]["lr"]
        for k in ("x_ahead_of_rear_axle", "y_left_of_cg", "axis_yaw"):
            if s["imu"].get(k) is not None:
                im[k] = float(s["imu"][k])
        im["x_ahead_of_cg"] = im["x_ahead_of_rear_axle"] - lr
    return p
