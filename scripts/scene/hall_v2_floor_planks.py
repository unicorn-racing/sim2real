"""Floor texture of hall v2: laminate boards laid out procedurally, every board filled with the photo grain.

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/scene/hall_v2_floor_planks.py --tex <tex dir> \
        [--board-w 0.19] [--board-l 0.9 1.4] [--boards 8] [--length 2.4] [--ppm 400] [--seed 3]

The video frames of the floor are motion-blurred (handheld pans), so a rectified crop keeps the colour and the
grain but not the board joints. Here the joints are laid out (boards ``--board-w`` wide, random lengths in
``--board-l``, staggered rows; sizes estimated from frame 360, where the end joints are visible, no tape
measure) and every board takes a random window of the de-lit grain source (``floor_laminate_albedo.png`` of
``hall_textures_from_frames.py``, grain turned along the board), with a per-board brightness change (std
``--board-var``, from the photo). Joints: 1.5 mm dark grooves (albedo x0.75, roughness +0.25, normal groove).
The tile repeats exactly (``--boards`` x ``--board-w`` by ``--length``). Writes ``floor_boards_{albedo,
roughness,normal}.png`` next to the source and adds an entry to ``textures.json``.
"""
import argparse
import json
import os

import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hall_textures_from_frames import align_grain  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--board-w", type=float, default=0.19)
    ap.add_argument("--board-l", type=float, nargs=2, default=[0.9, 1.4])
    ap.add_argument("--boards", type=int, default=8)
    ap.add_argument("--length", type=float, default=2.4)
    ap.add_argument("--ppm", type=int, default=400)
    ap.add_argument("--board-var", type=float, default=0.08)
    ap.add_argument("--roughness", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    src = cv2.cvtColor(cv2.imread(os.path.join(a.tex, "floor_laminate_albedo.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    lin = np.where(src <= 0.04045, src / 12.92, ((src + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lin, rot = align_grain(lin, "horizontal")                 # second pass: the grain exactly along u
    # keep only the fine grain (lamp and window reflections are broad, bright and grey in the source)
    Ls = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    det = np.clip(Ls / np.maximum(ndimage.gaussian_filter(Ls, 8), 1e-4), 0.7, 1.3)
    lin = lin.reshape(-1, 3).mean(0)[None, None, :] * det[..., None]
    H = int(round(a.boards * a.board_w * a.ppm))            # rows across the boards (v)
    Wd = int(round(a.length * a.ppm))                       # along the boards (u)
    bw = H // a.boards
    out = np.zeros((H, Wd, 3), np.float32)
    joint = np.zeros((H, Wd), np.float32)
    sh, sw = lin.shape[:2]
    gw = max(4, int(0.0015 * a.ppm * 2))
    layout = []
    def grain_strip(L, rows):
        """A board-long strip from random windows of the grain source, cross-faded over 60 px (no mirror seams)."""
        w = min(sw, 260)
        fade = min(60, w // 3)
        ys = rng.integers(0, max(1, sh - rows))
        strip = lin[ys:ys + rows, (xs := rng.integers(0, max(1, sw - w + 1))):xs + w]
        while strip.shape[1] < L:
            ys = rng.integers(0, max(1, sh - rows))
            xs = rng.integers(0, max(1, sw - w + 1))
            nxt = lin[ys:ys + rows, xs:xs + w]
            t = np.linspace(0, 1, fade)[None, :, None]
            strip = np.concatenate([strip[:, :-fade], strip[:, -fade:] * (1 - t) + nxt[:, :fade] * t, nxt[:, fade:]], 1)
        return strip[:, :L]
    for r in range(a.boards):
        y0 = r * bw
        x0 = rng.uniform(0, a.board_l[1]) * a.ppm
        lengths = []
        while sum(lengths) < Wd - a.board_l[0] * a.ppm:
            lengths.append(int(rng.uniform(*a.board_l) * a.ppm))
        rest = Wd - sum(lengths)
        if rest < a.board_l[0] * a.ppm * 0.6 and lengths:     # no slivers: share the remainder
            lengths[-1] += rest
        else:
            lengths.append(rest)
        x = x0
        for L in lengths:
            patch = grain_strip(L, bw)
            if rng.random() < 0.5:
                patch = patch[:, ::-1]
            patch = patch * np.exp(rng.normal(0, a.board_var))
            cols = (int(x) + np.arange(L)) % Wd
            out[y0:y0 + bw, cols] = patch
            xe = int(x + L) % Wd
            joint[y0:y0 + bw, np.arange(xe - gw // 2, xe + gw // 2 + 1) % Wd] = 1
            layout.append([r, round(float(x) / a.ppm, 3), round(L / a.ppm, 3)])
            x += L
        joint[y0:y0 + gw // 2 + 1, :] = 1
    joint = ndimage.gaussian_filter(joint, 0.7, mode="wrap")
    alb = np.clip(out * (1 - 0.25 * joint[..., None]), 0.005, 0.95)
    srgb = np.where(alb <= 0.0031308, 12.92 * alb, 1.055 * alb ** (1 / 2.4) - 0.055)
    Lm = alb @ np.array([0.2126, 0.7152, 0.0722])
    hp = Lm - ndimage.gaussian_filter(Lm, 6, mode="wrap")
    rough = np.clip(a.roughness + 0.03 * hp / (hp.std() + 1e-6) + 0.25 * joint, 0.05, 1)
    h = -1.5 * joint + 0.3 * ndimage.gaussian_filter(Lm, 1, mode="wrap") / Lm.mean()
    gy, gx = np.gradient(h)
    n = np.stack([-gx, gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cv2.imwrite(os.path.join(a.tex, "floor_boards_albedo.png"), cv2.cvtColor((srgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(a.tex, "floor_boards_roughness.png"), (rough * 255 + 0.5).astype(np.uint8))
    cv2.imwrite(os.path.join(a.tex, "floor_boards_normal.png"), cv2.cvtColor(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    tj = os.path.join(a.tex, "textures.json")
    T = json.load(open(tj))
    T["textures"]["floor_boards"] = {"source": "floor_laminate (grain) + procedural board layout", "size_m": [a.length, a.boards * a.board_w],
                                     "px_per_m": a.ppm, "board_w_m": a.board_w, "board_l_m": a.board_l, "board_var": a.board_var,
                                     "roughness_mean": float(rough.mean()), "albedo_mean_lin": alb.reshape(-1, 3).mean(0).round(4).tolist(),
                                     "note": "board width/length: estimates from frame 360 (no tape measure)", "boards": len(layout)}
    json.dump(T, open(tj, "w"), indent=1)
    print("floor_boards", alb.shape, "boards", len(layout))


if __name__ == "__main__":
    main()
