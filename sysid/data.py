"""Window datasets for the rollout fits: prepared runs (sysid/prep.py) -> 100 Hz tensors -> (history + horizon) windows."""
import numpy as np
import torch

import common as C
from model import CONDS, K_ERPM

DEC = 2            # 200 Hz -> 100 Hz
DT = C.DT * DEC    # model grid 10 ms
CH = ["vxm", "vym", "r", "yaw", "px", "py", "erpm", "vw_meas", "cur", "servo", "cmd", "ax", "ay", "duty", "t"]


class RunSet:
    """All runs concatenated on the 100 Hz grid. Windows are (run, start index) pairs, gathered on demand."""

    def __init__(self, runs=None, device="cpu", dtype=torch.float64):
        self.runs = runs or [r for r in C.all_runs()]
        self.device, self.dtype = device, dtype
        arrs, self.off, self.len = [], {}, {}
        o = 0
        for run in self.runs:
            d = C.load(run)
            sl = slice(0, None, DEC)
            t = d["t"][sl]
            vxm, vym = d["vx_i"][sl], d["vy_i"][sl]
            r = d["r_lp"][sl]
            ax = np.gradient(vxm, t) - r * vym; ay = np.gradient(vym, t) + r * vxm
            a = dict(vxm=vxm, vym=vym, r=r, yaw=d["yaw"][sl], px=d["pos"][sl, 0], py=d["pos"][sl, 1], erpm=d["erpm"][sl],
                     vw_meas=d["erpm"][sl] / K_ERPM[C.cond_of(run)], cur=d["cur"][sl], servo=d["servo"][sl], cmd=d["cmd_erpm"][sl],
                     ax=ax, ay=ay, duty=d["duty"][sl], t=t)
            arrs.append(np.stack([a[k] for k in CH], 1))
            self.off[run] = o; self.len[run] = len(t); o += len(t)
        self.X = torch.as_tensor(np.concatenate(arrs), dtype=dtype, device=device)
        self.ci = {k: i for i, k in enumerate(CH)}

    def windows(self, runs, H, n_hist, stride, min_speed=0.3):
        """Start indices (global, of the history start) of all windows of the given runs. A window is kept if the car
        moves somewhere in the horizon (max |v| or wheel speed > min_speed)."""
        T = n_hist + H + 1
        st, cond, rid = [], [], []
        vx = self.X[:, self.ci["vxm"]].cpu().numpy(); vy = self.X[:, self.ci["vym"]].cpu().numpy(); vw = self.X[:, self.ci["vw_meas"]].cpu().numpy()
        sp = np.maximum(np.hypot(vx, vy), np.abs(vw))
        for run in runs:
            o, n = self.off[run], self.len[run]
            s = np.arange(0, n - T, stride)
            if len(s) == 0:
                continue
            mv = np.array([sp[o + i + n_hist:o + i + T].max() > min_speed for i in s])
            s = s[mv]
            st.append(o + s); cond.append(np.full(len(s), CONDS.index(C.cond_of(run)))); rid.append(np.full(len(s), self.runs.index(run)))
        if not st:
            return dict(start=torch.zeros(0, dtype=torch.long), cond=torch.zeros(0, dtype=torch.long), rid=torch.zeros(0, dtype=torch.long), H=H, n_hist=n_hist)
        return dict(start=torch.as_tensor(np.concatenate(st), device=self.device), cond=torch.as_tensor(np.concatenate(cond), device=self.device),
                    rid=torch.as_tensor(np.concatenate(rid), device=self.device), H=H, n_hist=n_hist)

    def batch(self, w, sel=None):
        """Gather a batch. w: windows dict, sel: indices into it (tensor) or None for all."""
        start = w["start"] if sel is None else w["start"][sel]
        cond = w["cond"] if sel is None else w["cond"][sel]
        rid = w["rid"] if sel is None else w["rid"][sel]
        n_hist, H = w["n_hist"], w["H"]; T = n_hist + H + 1
        idx = start[:, None] + torch.arange(T, device=self.device)[None]
        Xb = self.X[idx]                                             # (B, T, CH)
        g = lambda k: Xb[:, :, self.ci[k]]
        b = dict(servo=g("servo"), vw_meas=g("vw_meas"), erpm=g("erpm"), cmd=g("cmd"), cur=g("cur"), cond=cond, rid=rid, n_hist=n_hist, H=H,
                 vxm0=g("vxm")[:, n_hist], vym0=g("vym")[:, n_hist], r0=g("r")[:, n_hist], ax0=g("ax")[:, n_hist], ay0=g("ay")[:, n_hist])
        # targets over the horizon (index n_hist .. T-1)
        yaw0 = g("yaw")[:, n_hist:n_hist + 1]
        dx = g("px")[:, n_hist:] - g("px")[:, n_hist:n_hist + 1]; dy = g("py")[:, n_hist:] - g("py")[:, n_hist:n_hist + 1]
        c0, s0 = torch.cos(yaw0), torch.sin(yaw0)
        b["tgt"] = dict(vxm=g("vxm")[:, n_hist:], vym=g("vym")[:, n_hist:], r=g("r")[:, n_hist:], x=c0 * dx + s0 * dy, y=-s0 * dx + c0 * dy,
                        psi=g("yaw")[:, n_hist:] - yaw0, vw=g("vw_meas")[:, n_hist:], cur=g("cur")[:, n_hist:])
        b["t0"] = g("t")[:, n_hist]
        return b
