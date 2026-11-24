"""Pose comparison helpers: Umeyama similarity fit, translation / rotation errors (numpy only)."""

import numpy as np


def umeyama(src, dst, with_scale=True):
    """dst ~ s R src + t (least squares). src, dst (n, 3). Returns s, R, t."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    t = md - s * R @ ms
    return s, R, t


def rot_err_deg(Ra, Rb):
    """Angle of Ra^T Rb per pair; Ra, Rb (n, 3, 3)."""
    M = np.einsum("nji,njk->nik", Ra, Rb)
    c = (np.trace(M, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def summary(x, unit_scale=1.0):
    x = np.asarray(x) * unit_scale
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(np.mean(x)),
            "rmse": float(np.sqrt(np.mean(x ** 2))), "p90": float(np.percentile(x, 90)), "max": float(np.max(x))}


def compare(T_est, T_gt):
    """T_est, T_gt (n, 4, 4) camera -> world, same world. Returns dict of translation (cm) and rotation (deg)."""
    te = np.linalg.norm(T_est[:, :3, 3] - T_gt[:, :3, 3], axis=1)
    re = rot_err_deg(T_est[:, :3, :3], T_gt[:, :3, :3])
    return {"trans_cm": summary(te, 100.0), "rot_deg": summary(re)}


def sim3_apply(s, R, t, T):
    out = T.copy()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = s * T[:, :3, 3] @ R.T + t
    return out
