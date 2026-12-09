"""Real-car data and evaluation windows for the validation harness (scripts/validate/).

Everything here follows sysid/ exactly (sysid/README.md section 6, sysid/data.py, sysid/evaluate.py,
sysid/replay_real_commands.py), so that a backend scored here is scored the way the fitted model was:

* data: the prepared runs of the 2026-11-11 dataset (`sysid/out/prep/<run>.npz`, 200 Hz), built into the channels of
  `data.RunSet` (velocity of the IMU point in the IMU-derived axes, 10 Hz low-passed gyro, GLIM pose of the IMU,
  ERPM, motor current, the two VESC commands). A grid of 100 Hz is the 200 Hz arrays decimated by 2.
* split: run index >= 2 is held out (19 runs), `damaged_*` never used (`common.split_runs`).
* windows: a window is a reset index k on a grid (100 Hz or 200 Hz). The backend starts at the measured state at k with
  the actuator history of the HIST_S seconds before k and runs H samples with the recorded commands. A window is kept if
  the car moves (max(|v|, wheel speed) > 0.3 m/s over [k, k + H]).

Protocols (`PROTOCOLS`):
  w2      the sysid held-out table (README section 6, out/metrics.json): 2 s windows started every 0.25 s,
          horizons 0.5 / 1 / 2 s, 100 Hz (data.RunSet.windows(test, 200, 100, 25)). Reproduces the 11-12 numbers.
  w5      the plan's long windows: 5 s windows started every 0.4 s, horizons 1 / 2 / 5 s, 100 Hz.
  reset2, reset5   whole-run replay with a reset to the measured state every 2 / 5 s from t = 1 s
          (sysid/replay_real_commands.py, 2026-11-14, its "full" grid), 100 Hz.
  h1115   the 2026-11-15 handling replay (results/2026-11-15-handling/tools/prep_windows.py): the six held-out
          normal-tire runs, 2 s windows every 1 s from t = 2 s, 200 Hz grid, pooled over windows.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field

sys.dont_write_bytecode = True

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SYSID = os.path.join(REPO, "sysid")
if SYSID not in sys.path:
    sys.path.insert(0, SYSID)

import common as C  # noqa: E402  (sysid/common.py: run lists, split, run classes)

PARAMS_FILE = os.path.join(SYSID, "out", "vehicle_params.yaml")
METRICS_FILE = os.path.join(SYSID, "out", "metrics.json")
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import s2r_paths  # noqa: E402

MAIN_PREP = s2r_paths.optional("SIM2REAL_PREP")   # another checkout's sysid/out/prep (prep is not in git); "" = none
MIN_SPEED = 0.3
DT200 = 0.005
HIST_S = 1.0
SPIN_BETA_DEG = 45.0       # a window is a "spin" window if |sideslip| exceeds this somewhere in it (at > 1 m/s) ...
SPIN_R = 4.0               # ... or |yaw rate| exceeds this [rad/s]. GLIM's accuracy there is unknown.


def set_prep(path: str | None = None) -> str:
    """Point sysid's common.load at the prepared runs. Default: <repo>/sysid/out/prep, else $SIM2REAL_PREP."""
    if not path:
        path = C.PREP if os.path.isdir(C.PREP) or not MAIN_PREP else MAIN_PREP
    if not os.path.isdir(path):
        raise FileNotFoundError(f"prepared runs not found: {path} (run sysid/prep.py or pass --prep)")
    C.PREP = path
    return path


def load_params(path: str = PARAMS_FILE) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


SESSION: dict | None = None
"""Another recording session (session.py, `run_validate.py --session`); None = 2026-11-11 with sysid's split."""


def set_session(s: dict | None) -> None:
    global SESSION
    SESSION = s
    if s:
        set_prep(s["prep"])
        _CACHE.clear()


def cond_of(run: str) -> str:
    return SESSION["runs"][run]["cond"] if SESSION else C.cond_of(run)


def kind_of(run: str) -> str:
    return SESSION["runs"][run]["kind"] if SESSION else C.kind_of(run)


# ----------------------------------------------------------------------------------------------------------------------
# runs
# ----------------------------------------------------------------------------------------------------------------------
_CACHE: dict = {}


def load_run(run: str, dec: int, kerpm: dict) -> dict:
    """Arrays of one prepared run on the grid 200 Hz / dec, built like sysid replay_real_commands.load_run (and so like
    data.RunSet: the 100 Hz accelerations are differentiated on the 100 Hz grid). Cached; each npz is read once."""
    key = (run, dec)
    if key in _CACHE:
        return _CACHE[key]
    if run not in _CACHE:
        _CACHE[run] = C.load(run)
    d = _CACHE[run]
    sl = slice(0, None, dec)
    t = d["t"][sl]
    vxm, vym = d["vx_i"][sl], d["vy_i"][sl]
    r = d["r_lp"][sl]
    ax = np.gradient(vxm, t) - r * vym
    ay = np.gradient(vym, t) + r * vxm
    a = dict(t=t, vxm=vxm, vym=vym, r=r, r_raw=d["r"][sl], yaw=d["yaw"][sl], px=d["pos"][sl, 0], py=d["pos"][sl, 1],
             erpm=d["erpm"][sl], vw_meas=d["erpm"][sl] / kerpm[cond_of(run)], cur=d["cur"][sl], servo=d["servo"][sl],
             cmd=d["cmd_erpm"][sl], ax=ax, ay=ay)
    a["speed"] = np.maximum(np.hypot(vxm, vym), np.abs(a["vw_meas"]))
    _CACHE[key] = a
    return a


def heldout_runs() -> list[str]:
    if SESSION:
        return sorted(SESSION["runs"])                    # every run of another session is held out
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    return C.split_runs(runs)[1]


def fit_runs() -> list[str]:
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]
    return C.split_runs(runs)[0]


# ----------------------------------------------------------------------------------------------------------------------
# protocols and windows
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Protocol:
    name: str
    H_s: float                       # window length [s]
    stride_s: float                  # time between window starts [s]
    first_s: float                   # first window start [s] (>= HIST_S)
    horizons: tuple                  # horizons scored [s]
    grid_dt: float = 0.01            # grid of the window starts and of the metrics
    end: str = "sysid"               # 'sysid': start + H + 1 < n (RunSet.windows), 'replay': start + H < n
    runs: str = "heldout"            # 'heldout' | 'heldout_normal'
    summary: str = "across_runs"     # headline: 'across_runs' (mean +- std of per-run values) or 'pooled'
    note: str = ""
    extra: dict = field(default_factory=dict)


PROTOCOLS = {
    "w2": Protocol("w2", 2.0, 0.25, 1.0, (0.5, 1.0, 2.0), note="sysid held-out table: 2 s windows every 0.25 s (README section 6)"),
    "w5": Protocol("w5", 5.0, 0.4, 1.0, (1.0, 2.0, 5.0), note="plan section 3: 5 s windows every 0.4 s, horizons 1 / 2 / 5 s"),
    "reset2": Protocol("reset2", 2.0, 2.0, 1.0, (2.0,), end="replay", summary="pooled",
                       note="whole-run replay, reset to the measured state every 2 s from t = 1 s (2026-11-14)"),
    "reset5": Protocol("reset5", 5.0, 5.0, 1.0, (5.0,), end="replay", summary="pooled",
                       note="whole-run replay, reset to the measured state every 5 s from t = 1 s (2026-11-14)"),
    "h1115": Protocol("h1115", 2.0, 1.0, 2.0, (1.0, 2.0), grid_dt=0.005, end="sysid", runs="heldout_normal", summary="pooled",
                      note="2026-11-15 handling replay: held-out normal-tire runs, 2 s windows every 1 s from t = 2 s, 200 Hz"),
}


def protocol_runs(p: Protocol, runs: list[str] | None = None) -> list[str]:
    rr = heldout_runs()
    if p.runs == "heldout_normal":
        rr = [r for r in rr if cond_of(r) == "normal"]
    if runs:
        rr = [r for r in rr if r in runs]
    return rr


def window_starts(p: Protocol, run: str, kerpm: dict) -> np.ndarray:
    """Reset indices of the protocol's windows in one run, on the protocol grid (as sysid / 11-14 / 11-15)."""
    dec = int(round(p.grid_dt / DT200))
    a = load_run(run, dec, kerpm)
    n = len(a["t"])
    H = int(round(p.H_s / p.grid_dt))
    k0 = int(round(p.first_s / p.grid_dt)); st = int(round(p.stride_s / p.grid_dt))
    kmax = n - H - 1 if p.end == "sysid" else n - H
    ks = np.arange(k0, kmax, st)
    keep = np.array([a["speed"][k:k + H + 1].max() > MIN_SPEED for k in ks], dtype=bool) if len(ks) else np.zeros(0, bool)
    return ks[keep]


@dataclass
class WindowSet:
    """All windows of one protocol. Index arrays are per window; `start` is on the protocol grid."""
    protocol: Protocol
    run: np.ndarray
    start: np.ndarray
    cond: np.ndarray
    kind: np.ndarray
    spin: np.ndarray
    t0: np.ndarray

    def __len__(self):
        return len(self.run)

    def keys(self) -> list[str]:
        return [f"{self.protocol.name}|{r}|{int(s)}" for r, s in zip(self.run, self.start)]


def build_windows(p: Protocol, kerpm: dict, runs: list[str] | None = None, subset: int = 1, max_windows: int = 0) -> WindowSet:
    rr = protocol_runs(p, runs)
    dec = int(round(p.grid_dt / DT200)); H = int(round(p.H_s / p.grid_dt))
    out = {k: [] for k in ("run", "start", "cond", "kind", "spin", "t0")}
    for run in rr:
        a = load_run(run, dec, kerpm)
        ks = window_starts(p, run, kerpm)
        if subset > 1:
            ks = ks[::subset]
        for k in ks:
            sl = slice(k, k + H + 1)
            sp = np.hypot(a["vxm"][sl], a["vym"][sl])
            beta = np.degrees(np.abs(np.arctan2(a["vym"][sl], np.abs(a["vxm"][sl]))))
            spin = bool(np.any((beta > SPIN_BETA_DEG) & (sp > 1.0)) or np.max(np.abs(a["r"][sl])) > SPIN_R)
            out["run"].append(run); out["start"].append(int(k)); out["cond"].append(cond_of(run)); out["kind"].append(kind_of(run))
            out["spin"].append(spin); out["t0"].append(float(a["t"][k]))
    ws = WindowSet(p, *(np.array(out[k]) for k in ("run", "start", "cond", "kind", "spin", "t0")))
    if max_windows and len(ws) > max_windows:
        idx = np.linspace(0, len(ws) - 1, max_windows).round().astype(int)
        ws = WindowSet(p, *(getattr(ws, k)[idx] for k in ("run", "start", "cond", "kind", "spin", "t0")))
    return ws


# ----------------------------------------------------------------------------------------------------------------------
# initial states and commands for a batch of windows on a backend grid
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class InitBatch:
    """Measured state at the window start (index n_hist of every history array) for N windows, all on the backend grid.

    Rear-axle state (the ROS base_link of the simulator, vehicle axes; from the IMU measurement with the identified lever
    arm and axis yaw, as 2026-11-15): x, y, yaw, vx, vy, r. Wheel speed vw [m/s] (measured ERPM / ERPM per m/s of the tire
    set). delta: identified front wheel angle [rad] (servo map of the delayed and lagged servo command, global zero).

    hist: arrays (N, n_hist + 1) over [k - n_hist, k] (the last column is the window start): servo, cmd (ERPM), erpm
    (measured), and the same rear-axle state series x, y, yaw, vx, vy, r, vw, delta, plus the IMU-frame measurement
    vxm, vym, px, py, yawm. meas0: IMU-frame measurement at the start (vxm, vym, r, ax, ay, cur, px, py, yaw).
    cmds: (N, H) recorded commands over the horizon (cmd_erpm, servo).
    """
    cond: str
    n_hist: int
    dt: float
    state: dict
    hist: dict
    meas0: dict
    cmd_erpm: np.ndarray
    servo: np.ndarray

    def __len__(self):
        return len(self.state["x"])


HEADING_SIGN = -1.0
"""Default -1 since 2026-11-23 (the fix; +1 = the old, wrong convention, kept with --heading-legacy to reproduce older numbers).
Sign with which the IMU axis yaw `eps` enters the heading: vehicle heading = IMU-axes heading + HEADING_SIGN * eps.
+1 (default) = sysid's convention (model.py, single_track_model.imu_pose). The velocity is rotated by R(+eps) (IMU axes
+eps from the vehicle axes), which makes the consistent heading IMU-axes heading - eps (-1): on 2026-11-11 straights the
rear-axle path runs 2 eps = 2.9 deg off psi with +1 and along psi with -1 (2026-11-23 ifac session). `run_validate.py
--heading-fix` sets -1; nothing else changes."""


def calib(params: dict) -> dict:
    p = params["model"]
    im, st = p["imu"], p["steering"]
    return dict(x_i=im["x_ahead_of_cg"], y_i=im["y_left_of_cg"], eps=im["axis_yaw"], x_ra=im["x_ahead_of_rear_axle"],
                lr=p["geometry"]["lr"], sg=st["gain"], s0=st["servo_zero"], delay=st["delay"], lag=st["lag"],
                smin=st["servo_min"], smax=st["servo_max"], kerpm=p["erpm_per_mps"])


def imu_to_rear(cal: dict, px, py, yawm, vxm, vym, r):
    """IMU point pose / velocity (IMU-derived axes) -> rear-axle centre pose / velocity in vehicle axes."""
    ce, se = math.cos(cal["eps"]), math.sin(cal["eps"])
    vxi = vxm * ce - vym * se; vyi = vxm * se + vym * ce
    vx = vxi + r * cal["y_i"]; vy = vyi - r * cal["x_ra"]
    psi = yawm + HEADING_SIGN * cal["eps"]
    c, s = np.cos(psi), np.sin(psi)
    x = px - (c * cal["x_ra"] - s * cal["y_i"]); y = py - (s * cal["x_ra"] + c * cal["y_i"])
    return x, y, psi, vx, vy


def rear_to_imu(cal: dict, x, y, yaw, vx, vy, r):
    """Inverse of imu_to_rear: rear-axle state -> IMU point pose, heading of the IMU axes, IMU-frame velocity."""
    c, s = np.cos(yaw), np.sin(yaw)
    px = x + c * cal["x_ra"] - s * cal["y_i"]; py = y + s * cal["x_ra"] + c * cal["y_i"]
    vxi = vx - r * cal["y_i"]; vyi = vy + r * cal["x_ra"]
    ce, se = math.cos(cal["eps"]), math.sin(cal["eps"])
    return px, py, yaw - HEADING_SIGN * cal["eps"], vxi * ce + vyi * se, -vxi * se + vyi * ce


def steer_series(cal: dict, servo: np.ndarray, dt: float) -> np.ndarray:
    """Identified wheel angle of a whole run's servo command: delay, first-order lag, map (as 2026-11-15 prep_windows)."""
    t = np.arange(len(servo)) * dt
    sv = np.clip(servo, cal["smin"], cal["smax"])
    sd = np.interp(t - cal["delay"], t, sv, left=sv[0])
    sf = np.empty_like(sd); sf[0] = sd[0]
    al = 1.0 - math.exp(-dt / cal["lag"])
    for k in range(1, len(sd)):
        sf[k] = sf[k - 1] + al * (sd[k] - sf[k - 1])
    return cal["sg"] * (sf - cal["s0"])


_DELTA: dict = {}


def make_batch(ws: WindowSet, idx: np.ndarray, params: dict, dt: float, hist_s: float = HIST_S) -> InitBatch:
    """Initial states, histories and horizon commands of the windows idx (one tire set) on the backend grid dt."""
    cal = calib(params); kerpm = cal["kerpm"]
    conds = set(ws.cond[idx].tolist())
    if len(conds) != 1:
        raise ValueError(f"one tire set per batch, got {conds}")
    cond = conds.pop()
    p = ws.protocol
    dec = int(round(dt / DT200)); per = int(round(p.grid_dt / dt))
    if per < 1 or abs(per * dt - p.grid_dt) > 1e-9:
        raise ValueError(f"backend step {dt} must divide the protocol grid {p.grid_dt}")
    n_hist = int(round(hist_s / dt)); H = int(round(p.H_s / dt))
    keys_h = ("servo", "cmd", "erpm", "x", "y", "yaw", "vx", "vy", "r", "vw", "delta", "vxm", "vym", "px", "py", "yawm")
    hist = {k: [] for k in keys_h}; meas0 = {k: [] for k in ("vxm", "vym", "r", "ax", "ay", "cur", "px", "py", "yaw")}
    cmd, servo = [], []
    for i in idx:
        run = str(ws.run[i]); a = load_run(run, dec, kerpm)
        if (run, dec) not in _DELTA:
            _DELTA[(run, dec)] = steer_series(cal, a["servo"], dt)
        dl = _DELTA[(run, dec)]
        k = int(ws.start[i]) * per
        sl = slice(k - n_hist, k + 1)
        x, y, psi, vx, vy = imu_to_rear(cal, a["px"][sl], a["py"][sl], a["yaw"][sl], a["vxm"][sl], a["vym"][sl], a["r"][sl])
        for kk, v in (("servo", a["servo"][sl]), ("cmd", a["cmd"][sl]), ("erpm", a["erpm"][sl]), ("x", x), ("y", y), ("yaw", psi),
                      ("vx", vx), ("vy", vy), ("r", a["r"][sl]), ("vw", a["vw_meas"][sl]), ("delta", dl[sl]), ("vxm", a["vxm"][sl]),
                      ("vym", a["vym"][sl]), ("px", a["px"][sl]), ("py", a["py"][sl]), ("yawm", a["yaw"][sl])):
            hist[kk].append(v)
        for kk in meas0:
            meas0[kk].append(a[kk][k])
        cmd.append(a["cmd"][k:k + H]); servo.append(a["servo"][k:k + H])
    hist = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}
    state = {k: hist[k][:, -1].copy() for k in ("x", "y", "yaw", "vx", "vy", "r", "vw", "delta")}
    return InitBatch(cond, n_hist, dt, state, hist, {k: np.array(v, dtype=np.float64) for k, v in meas0.items()},
                     np.array(cmd, dtype=np.float64), np.array(servo, dtype=np.float64))


def truth(ws: WindowSet, idx: np.ndarray, kerpm: dict) -> dict:
    """Ground truth over the horizon on the protocol grid (IMU point, IMU axes): px, py, yaw, r, vxm, vym, vw (N, H + 1)."""
    p = ws.protocol
    dec = int(round(p.grid_dt / DT200)); H = int(round(p.H_s / p.grid_dt))
    out = {k: [] for k in ("px", "py", "yaw", "r", "vxm", "vym", "vw")}
    for i in idx:
        a = load_run(str(ws.run[i]), dec, kerpm); k = int(ws.start[i])
        sl = slice(k, k + H + 1)
        for kk, src in (("px", "px"), ("py", "py"), ("yaw", "yaw"), ("r", "r"), ("vxm", "vxm"), ("vym", "vym"), ("vw", "vw_meas")):
            out[kk].append(a[src][sl])
    return {k: np.array(v) for k, v in out.items()}
