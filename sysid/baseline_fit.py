"""Fit the kinematic-bicycle baseline (its own steering map, delay, lag, lever arm; speed lag in command mode) with the
same rollout loss and the same fit runs as the dynamic model.

    python baseline_fit.py   ->  out/final/kin_meas.pt, out/final/kin_cmd.pt
"""
import json
import os

import torch

import baselines as BL
import common as C
import fit as F
from data import RunSet


def main(iters=250, threads=2):
    torch.set_num_threads(threads)
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    rs = RunSet(runs); fit_runs, test_runs = C.split_runs(runs)
    os.makedirs(os.path.join(C.OUT, "final"), exist_ok=True)
    for mode in ("meas", "cmd"):
        m = BL.Kinematic().double()
        w = rs.windows(fit_runs, 100, 100, 40)
        if mode == "cmd":                                  # the steering part is taken from the 'meas' fit, only the speed lag is fitted
            m.load_state_dict(torch.load(os.path.join(C.OUT, "final", "kin_meas.pt"), weights_only=False)["state"])
            params = [m.v_tau.raw, m.v_ramp.raw, m.v_delay.raw]
        else:
            params = [p for n, p in m.named_parameters() if not n.startswith("v_")]
        F.fit(m, rs, w, mode, iters=iters, lr=0.03, bs=8192, params=params, keys=("vxm", "vym", "r"))
        summ = {n: (float(mod()) if mod().ndim == 0 else mod().tolist()) for n, mod in m.named_children()}
        torch.save(dict(state=m.state_dict(), summary=summ), os.path.join(C.OUT, "final", f"kin_{mode}.pt"))
        print(mode, json.dumps({k: round(v, 5) for k, v in summ.items()}), flush=True)


if __name__ == "__main__":
    main()
