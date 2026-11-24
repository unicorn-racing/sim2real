"""Wall texture of hall v2: one 0.9 m wide, 7.0 m tall elevation strip (repeats along the wall, not up it).

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/scene/hall_v2_wall_elevation.py --tex <tex dir> [--ppm 200]

Bands from the frames (heights scaled with the 2.1 m door; frame 40 and 82; estimates, no tape measure):
0-0.08 m wood skirting (door colour), 0.08-0.71 m white panels, 0.71-3.84 m wood veneer panels with horizontal
joints at 1.10 and 2.47 m and a vertical joint every ``--module`` m, above 3.84 m white upper panels (joint at
5.20 m). Material samples: ``white_panel``, ``wood_veneer``, ``white_upper``, ``door_leaf`` of
``hall_textures_from_frames.py``; joints 3 mm dark grooves; wood bands +-4 % brightness each.
Writes ``wall_elevation_{albedo,roughness,normal}.png`` and adds it to ``textures.json``.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy import ndimage


def load(tex, name, kind):
    im = cv2.imread(os.path.join(tex, f"{name}_{kind}.png"), cv2.IMREAD_UNCHANGED)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im.astype(np.float32) / 255


def tile_to(im, h, w, rng):
    ih, iw = im.shape[:2]
    y0, x0 = rng.integers(0, ih), rng.integers(0, iw)
    ys = (y0 + np.arange(h)) % ih
    xs = (x0 + np.arange(w)) % iw
    return im[ys][:, xs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--ppm", type=int, default=200)
    ap.add_argument("--module", type=float, default=0.9)
    ap.add_argument("--height", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--wood-top", type=float, default=3.84, help="top of the wood band (north wall behind the stage: 5.2)")
    ap.add_argument("--name", default="wall_elevation")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    W, H = int(round(a.module * a.ppm)), int(round(a.height * a.ppm))
    bands = [(0.0, 0.08, "door_leaf", 0.45), (0.08, 0.71, "white_panel", 0.55), (0.71, 1.10, "wood_veneer", 0.38),
             (1.10, 2.47, "wood_veneer", 0.38), (2.47, 3.84, "wood_veneer", 0.38)]
    if a.wood_top > 3.84:
        bands += [(3.84, a.wood_top, "wood_veneer", 0.38), (a.wood_top, a.height, "white_upper", 0.7)]
    else:
        bands += [(3.84, 5.20, "white_upper", 0.7), (5.20, a.height, "white_upper", 0.7)]
    alb = np.zeros((H, W, 3), np.float32)
    rough = np.zeros((H, W), np.float32)
    joint = np.zeros((H, W), np.float32)
    for z0, z1, name, r in bands:
        r0, r1 = H - int(round(z1 * a.ppm)), H - int(round(z0 * a.ppm))          # image row 0 = top
        src = load(a.tex, name, "albedo")
        if name == "door_leaf":                     # skirting: the door wood colour, no door features
            src = np.ones((8, 8, 3), np.float32) * src.reshape(-1, 3).mean(0)
        if name == "wood_veneer":                   # the veneer sample is 0.78 x 1.02 m at 256 px/m: resample
            s = a.ppm / 256
            src = cv2.resize(src, (max(8, int(src.shape[1] * s)), max(8, int(src.shape[0] * s))), interpolation=cv2.INTER_AREA)
        patch = tile_to(src, r1 - r0, W, rng) * (np.exp(rng.normal(0, 0.04)) if name == "wood_veneer" else 1.0)
        alb[r0:r1] = patch
        rough[r0:r1] = r
        jw = max(1, int(0.003 * a.ppm))
        if name != "door_leaf":
            joint[r0:r0 + jw] = 1
            joint[:, :jw][r0:r1] = 1
    joint = ndimage.gaussian_filter(joint, 0.6)
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4) * (1 - 0.6 * joint[..., None])
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    rough = np.clip(rough + 0.2 * joint, 0, 1)
    h = -2.0 * joint
    gy, gx = np.gradient(h)
    n = np.stack([-gx, gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cv2.imwrite(os.path.join(a.tex, f"{a.name}_albedo.png"), cv2.cvtColor((np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(a.tex, f"{a.name}_roughness.png"), (rough * 255 + 0.5).astype(np.uint8))
    cv2.imwrite(os.path.join(a.tex, f"{a.name}_normal.png"), cv2.cvtColor(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    tj = os.path.join(a.tex, "textures.json")
    T = json.load(open(tj))
    T["textures"][a.name] = {"size_m": [a.module, a.height], "px_per_m": a.ppm, "bands_m": [b[:3] for b in bands],
                                       "note": "band heights scaled from the frames with the 2.1 m door (estimates)"}
    json.dump(T, open(tj, "w"), indent=1)
    print(a.name, srgb.shape)


if __name__ == "__main__":
    main()
