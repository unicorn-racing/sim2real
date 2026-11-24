"""Geometry helpers for pcd -> scene_spec (planes, polygons, boxes, cylinders, point-to-primitive distances).

Conventions
- All coordinates are metres. Planes are (a, b, c, d) with unit normal (a, b, c): n.p + d = 0.
- A plane's 2D frame: origin o (on the plane), axes u, v (orthonormal, in the plane). For non-horizontal
  planes v is the in-plane "up" (projection of +z), u = v x n, and o is at z = 0 (so v is the height above
  the floor up to the plane's lean). For horizontal planes u = +x projected, v = n x u.
- Polygons in a plane are stored both as 2D (u, v) and 3D vertex lists, counter-clockwise in (u, v).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

EZ = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------- planes
def fit_plane(p: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted least-squares plane through points p (N,3). Returns (a, b, c, d), unit normal."""
    if w is None:
        w = np.ones(len(p))
    w = w / w.sum()
    c = (w[:, None] * p).sum(0)
    q = p - c
    cov = (w[:, None, None] * (q[:, :, None] * q[:, None, :])).sum(0) if len(p) < 2000 else (q * w[:, None]).T @ q
    evals, evecs = np.linalg.eigh(cov)
    n = evecs[:, 0]
    if n[2] < -1e-9 or (abs(n[2]) <= 1e-9 and (n[0] < 0 or (n[0] == 0 and n[1] < 0))):
        n = -n
    return np.r_[n, -n @ c]


def plane_dist(plane: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ plane[:3] + plane[3]


def plane_frame(plane: np.ndarray, anchor: np.ndarray):
    """Origin (projection of anchor onto the plane), u, v axes."""
    n = plane[:3]
    o = anchor - plane_dist(plane, anchor[None])[0] * n
    if abs(n[2]) > 0.9:  # horizontal
        u = np.array([1.0, 0.0, 0.0]) - n[0] * n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
    else:
        v = EZ - n[2] * n
        v /= np.linalg.norm(v)
        u = np.cross(v, n)
        # slide the origin along v down to z = 0 so that v is (close to) height above the floor
        o = o - (o[2] / v[2]) * v
    return o, u, v


def to_uv(p, o, u, v):
    q = p - o
    return np.c_[q @ u, q @ v]


def from_uv(uv, o, u, v):
    return o + uv[:, :1] * u + uv[:, 1:2] * v


# ----------------------------------------------------------------------------- rasters / polygons
class PlaneMask:
    """Occupancy raster of a planar segment in its (u, v) frame, with an outside-distance transform."""

    def __init__(self, uv: np.ndarray, res: float = 0.05, close_cells: int = 3, pad: int = 4):
        self.res = res
        lo = uv.min(0) - pad * res
        hi = uv.max(0) + pad * res
        self.lo = lo
        shape = np.maximum(np.ceil((hi - lo) / res).astype(int), 1)
        m = np.zeros(shape, bool)
        ij = np.floor((uv - lo) / res).astype(int)
        m[ij[:, 0], ij[:, 1]] = True
        self.raw = m
        if close_cells > 0:
            st = ndimage.generate_binary_structure(2, 1)
            m = ndimage.binary_closing(m, st, iterations=close_cells)
        m = ndimage.binary_fill_holes(m)
        # keep the components that hold >= 2 % of the points (the main sheet plus big detached pieces)
        lab, nl = ndimage.label(m)
        if nl > 1:
            cnt = np.bincount(lab[ij[:, 0], ij[:, 1]], minlength=nl + 1)
            keep = np.where(cnt >= 0.02 * len(uv))[0]
            keep = keep[keep > 0]
            m = np.isin(lab, keep)
        self.mask = m
        self.edt = ndimage.distance_transform_edt(~m) * res  # 0 inside, distance to mask outside
        self.hi = lo + np.array(m.shape) * res

    @property
    def area(self) -> float:
        return float(self.mask.sum() * self.res ** 2)

    def outside_dist(self, uv: np.ndarray) -> np.ndarray:
        """In-plane distance from (u, v) to the occupied mask (0 inside)."""
        ij = np.floor((uv - self.lo) / self.res).astype(int)
        sh = np.array(self.mask.shape)
        ijc = np.clip(ij, 0, sh - 1)
        d = self.edt[ijc[:, 0], ijc[:, 1]]
        # outside the raster: add the distance from the raster box
        extra = np.linalg.norm(np.maximum(0, np.maximum(self.lo - uv, uv - self.hi)), axis=1)
        return d + extra

    def polygons(self, simplify: float = 0.05):
        """Outer boundary polygons (u, v) of the mask components, simplified (RDP)."""
        import contourpy

        z = np.pad(self.mask.astype(float), 1)
        gen = contourpy.contour_generator(z=z.T, name="serial", line_type="Separate")
        out = []
        for line in gen.lines(0.5):
            if len(line) < 4:
                continue
            uv = (line - 1 + 0.5) * self.res + self.lo  # pixel centre coords -> (u, v)
            uv = rdp(uv, simplify)
            if len(uv) >= 4:
                if polygon_area(uv) < 0:
                    uv = uv[::-1]
                out.append(uv)
        out.sort(key=lambda a: -abs(polygon_area(a)))
        return out


def polygon_area(uv: np.ndarray) -> float:
    x, y = uv[:, 0], uv[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker for a closed or open polyline (iterative)."""
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.linalg.norm(ab)
        seg = pts[i + 1:j]
        if L < 1e-12:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            d = np.abs(np.cross(ab, seg - a)) / L
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return pts[keep]


# ----------------------------------------------------------------------------- 2D boxes, circles
def min_area_rect(xy: np.ndarray):
    """Minimum-area rectangle of 2D points: centre (2,), size (2,) [along axis0, axis1], yaw of axis0."""
    from scipy.spatial import ConvexHull

    if len(xy) < 3:
        c = xy.mean(0)
        return c, np.array([0.0, 0.0]), 0.0
    try:
        hull = xy[ConvexHull(xy).vertices]
    except Exception:
        hull = xy
    best = None
    for k in range(len(hull)):
        e = hull[(k + 1) % len(hull)] - hull[k]
        L = np.linalg.norm(e)
        if L < 1e-9:
            continue
        a = e / L
        b = np.array([-a[1], a[0]])
        pa, pb = hull @ a, hull @ b
        area = (pa.max() - pa.min()) * (pb.max() - pb.min())
        if best is None or area < best[0]:
            c = a * (pa.max() + pa.min()) / 2 + b * (pb.max() + pb.min()) / 2
            best = (area, c, np.array([pa.max() - pa.min(), pb.max() - pb.min()]), np.arctan2(a[1], a[0]))
    _, c, s, yaw = best
    if s[1] > s[0]:  # axis0 = long side
        s = s[::-1]
        yaw += np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return c, s, float(yaw)


def fit_circle(xy: np.ndarray):
    """Algebraic (Kasa) circle fit, then 10 Gauss-Newton steps on geometric distance."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    c = sol[:2]
    r = np.sqrt(max(sol[2] + c @ c, 1e-12))
    for _ in range(10):
        dvec = xy - c
        di = np.linalg.norm(dvec, axis=1) + 1e-12
        res = di - r
        J = np.c_[-dvec / di[:, None], -np.ones(len(x))]
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + step[:2]
        r = r + step[2]
    return c, float(abs(r))


# ----------------------------------------------------------------------------- distances to primitives
def dist_box_surface(p: np.ndarray, center, size, yaw) -> np.ndarray:
    """Unsigned distance from points to the surface of a z-aligned box rotated by yaw about z."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    q = p - np.asarray(center)
    loc = np.c_[cy * q[:, 0] + sy * q[:, 1], -sy * q[:, 0] + cy * q[:, 1], q[:, 2]]
    h = np.asarray(size) / 2
    a = np.abs(loc) - h
    outside = np.linalg.norm(np.maximum(a, 0), axis=1)
    inside = np.minimum(np.max(a, axis=1), 0)
    return np.abs(outside + inside)


def dist_cylinder_surface(p: np.ndarray, cxy, r, z0, z1) -> np.ndarray:
    """Unsigned distance to the side surface of a vertical cylinder (open tube from z0 to z1)."""
    rho = np.linalg.norm(p[:, :2] - np.asarray(cxy), axis=1)
    dz = np.maximum(0, np.maximum(z0 - p[:, 2], p[:, 2] - z1))
    return np.sqrt((rho - r) ** 2 + dz ** 2)


def stats(d: np.ndarray) -> dict:
    d = np.abs(np.asarray(d, float))
    if len(d) == 0:
        return {"n": 0}
    return {
        "n": int(len(d)),
        "median_m": float(np.median(d)),
        "p95_m": float(np.percentile(d, 95)),
        "rms_m": float(np.sqrt(np.mean(d ** 2))),
        "max_m": float(d.max()),
    }


def rot_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix taking unit vector a onto unit vector b (Rodrigues)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
