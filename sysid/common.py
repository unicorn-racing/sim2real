"""Shared helpers: run lists, loading of the prepared runs, splits."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PREP = os.path.join(OUT, "prep")
DT = 0.005
G = 9.80665
K_ERPM = 3196.0
SPEED_TO_ERPM_GAIN = 3447.54
SERVO_GAIN, SERVO_OFFSET = 0.5153, 0.41
CONDS = ["unsuffixed", "normal", "slick"]

# run classes (by how they were driven; the slip statistics of the dataset spec agree with it)
GRIP_SEQ = ["slow", "fast", "very_fast"]                       # track laps, sideslip p99 < 25 deg
SLIP_SEQ = ["donut", "spin", "launch", "overshoot", "grip_low"]  # deliberate slip
EXCLUDE = ["damaged"]                                           # 2 short runs with a damaged car: never used for fitting


def all_runs():
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(PREP, "*.npz")))


def seq_of(run):
    s = run.rsplit("_", 1)[0]
    for c in ("_normal", "_slick"):
        s = s.replace(c, "")
    return s


def cond_of(run):
    return "normal" if "_normal" in run else ("slick" if "_slick" in run else "unsuffixed")


def kind_of(run):
    s = seq_of(run)
    return "grip" if s in GRIP_SEQ else ("slip" if s in SLIP_SEQ else "excluded")


def idx_of(run):
    return int(run.rsplit("_", 1)[1])


def load(run):
    d = dict(np.load(os.path.join(PREP, run + ".npz"), allow_pickle=False))
    d["meta"] = json.loads(str(d["meta"]))
    d["run"] = run
    return d


def split_runs(runs=None):
    """Main split: run index 1 -> fit, index >= 2 -> held out. `damaged` is excluded.
    grip_low has only one run: it goes to the fit set (it is the only unsuffixed track lap with heavy slip)."""
    runs = runs or all_runs()
    fit = [r for r in runs if kind_of(r) != "excluded" and idx_of(r) == 1]
    test = [r for r in runs if kind_of(r) != "excluded" and idx_of(r) >= 2]
    return fit, test
