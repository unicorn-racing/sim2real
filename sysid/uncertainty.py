"""Parameter spread from the bootstrap refits (runs resampled with replacement): out/uncertainty.json

    python uncertainty.py
"""
import glob
import json
import os

import numpy as np

import common as C


def collect(pattern, point):
    P = json.load(open(point))["params"]
    B = [json.load(open(f))["params"] for f in sorted(glob.glob(pattern))]
    out = {}
    for k, v in P.items():
        vals = np.array([b[k] for b in B], float) if B else np.zeros((0,) + np.shape(v))
        out[k] = dict(value=v, boot_mean=vals.mean(0).tolist() if len(B) else None, boot_std=vals.std(0).tolist() if len(B) else None, n_boot=len(B))
    return out


def main():
    res = {}
    e = os.path.join(C.OUT, "exp")
    veh = collect(os.path.join(e, "boot2_[0-9].json"), os.path.join(e, "c2_do.json"))
    res["vehicle_tire_steering (measured wheel speed fit)"] = {k: v for k, v in veh.items() if not k.startswith("dr_") and k not in ("mu_scale", "kerpm_scale", "yawdrag", "sig_rel", "sc3")}
    if glob.glob(os.path.join(e, "bootc_[0-9].json")):
        drv = collect(os.path.join(e, "bootc_[0-9].json"), os.path.join(e, "d2_cmd.json"))
        res["drivetrain (command-mode fit)"] = {k: v for k, v in drv.items() if k.startswith("dr_")}
    json.dump(res, open(os.path.join(C.OUT, "uncertainty.json"), "w"), indent=1)
    for g, d in res.items():
        print("==", g)
        for k, v in d.items():
            fmt = lambda x: np.round(x, 4).tolist() if x is not None else None
            print(f"  {k:10s} {fmt(v['value'])}  boot mean {fmt(v['boot_mean'])} std {fmt(v['boot_std'])} (n={v['n_boot']})")


if __name__ == "__main__":
    main()
