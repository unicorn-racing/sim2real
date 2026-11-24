"""Procedural "truth" colour of the synthetic hall as a function of 3D position (numpy only).

Used by ``blender/render_synthetic_video.py`` (to paint the hall that is rendered into the synthetic phone
video) and by ``scripts/video/eval_synthetic.py`` (to score the baked textures against the same field at the
baked texel positions). Both import this file, so the two sides agree bit for bit.

The field is band-limited on purpose: the finest structure is ~6 cm, i.e. >= 4 texels of the truth atlas
(1.5 cm) and >= 3 texels of the default bake (2 cm), so atlas sampling does not dominate the comparison.
It is far more textured than a real hall (feature-rich for SIFT); see docs/video_pipeline.md.

    rgb_linear = truth_rgb(points_xyz)      # (N, 3) float32 in [0, 1], linear (not sRGB)
"""

import numpy as np

_P1, _P2, _P3 = np.uint64(73856093), np.uint64(19349663), np.uint64(83492791)


def _hash(ix, iy, iz, seed):
    """Integer lattice coordinates -> uniform [0, 1) (vectorised, deterministic)."""
    h = (ix.astype(np.int64).astype(np.uint64) * _P1) ^ (iy.astype(np.int64).astype(np.uint64) * _P2) \
        ^ (iz.astype(np.int64).astype(np.uint64) * _P3) ^ np.uint64(seed * 2654435761 % (1 << 32))
    h ^= h >> np.uint64(13)
    h *= np.uint64(0x5bd1e995)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(1 << 24)


def value_noise(p, cell, seed):
    """Trilinear value noise with smoothstep weights, values in [-1, 1]; p (N, 3) metres."""
    q = p / cell
    i0 = np.floor(q)
    f = q - i0
    w = f * f * (3 - 2 * f)
    i0 = i0.astype(np.int64)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = w[:, 0] if dx else 1 - w[:, 0]
        for dy in (0, 1):
            wy = w[:, 1] if dy else 1 - w[:, 1]
            for dz in (0, 1):
                wz = w[:, 2] if dz else 1 - w[:, 2]
                out += wx * wy * wz * _hash(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz, seed)
    return 2 * out - 1


def spots(p, cell, seed, rmax=0.22):
    """One disc-like blob per lattice cell (centre kept inside so only the own cell matters).

    Returns (mask in [0, 1] with a soft 30 % edge, per-cell random colour (N, 3))."""
    q = p / cell
    i = np.floor(q).astype(np.int64)
    c = np.stack([0.3 + 0.4 * _hash(i[:, 0], i[:, 1], i[:, 2], seed + k) for k in range(3)], -1)
    r = (0.08 + (rmax - 0.08) * _hash(i[:, 0], i[:, 1], i[:, 2], seed + 3))
    on = _hash(i[:, 0], i[:, 1], i[:, 2], seed + 4) < 0.6
    d = np.linalg.norm(q - i - c, axis=1)
    m = np.clip((r - d) / (0.3 * r) + 0.5, 0, 1) * on
    col = np.stack([_hash(i[:, 0], i[:, 1], i[:, 2], seed + 5 + k) for k in range(3)], -1)
    return m, col


def _rot0():
    a, b, c = 0.61, 0.37, 0.83
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return rz @ ry @ rx


_R0 = _rot0()


def truth_rgb(p, chunk=1_000_000):
    """Linear RGB in [0, 1] at points p (N, 3) in the floor frame F (metres)."""
    p = np.asarray(p, np.float64)
    out = np.empty((len(p), 3), np.float32)
    for s in range(0, len(p), chunk):
        q = p[s:s + chunk] @ _R0.T + 0.123      # oblique lattice: no grid lines along the hall's planes
        base = np.zeros((len(q), 3))
        for k in range(3):                      # colour fields at 2 m, 0.6 m, 0.2 m
            base[:, k] = 0.45 + 0.16 * value_noise(q, 2.0, 11 + k) + 0.12 * value_noise(q, 0.6, 21 + k) \
                + 0.08 * value_noise(q, 0.2, 31 + k)
        lum = 0.10 * value_noise(q, 0.07, 41)   # fine grey detail (~6-7 cm)
        base += lum[:, None]
        m1, c1 = spots(q, 0.45, 101)            # blobs 7-20 cm
        m2, c2 = spots(q, 0.16, 201, rmax=0.3)  # small blobs, radius 1.3-4.8 cm (cell 16 cm)
        base = base * (1 - m1[:, None]) + (0.1 + 0.8 * c1) * m1[:, None]
        base = base * (1 - 0.8 * m2[:, None]) + (0.05 + 0.9 * c2) * 0.8 * m2[:, None]
        out[s:s + chunk] = np.clip(base, 0.02, 0.98) ** 2.2   # stored as linear albedo
    return out


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
