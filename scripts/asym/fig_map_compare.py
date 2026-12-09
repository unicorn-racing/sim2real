"""Two or more SLAM maps (slam_node /slam/write_map .pgm + .yaml) side by side, each in its own frame, same scale.

    python scripts/asym/fig_map_compare.py --out fig.png "label A=<stem A>" "label B=<stem B>" ...

Per map: occupied-cell count (value < 50). Maps of the same track have the same wall length, so more occupied cells means
doubled or smeared walls.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image


def load(stem):
    y = yaml.safe_load(open(stem + ".yaml"))
    im = np.asarray(Image.open(stem + ".pgm").convert("L"))
    return im, float(y["resolution"]), y["origin"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("maps", nargs="+")
    a = ap.parse_args()
    fig, axs = plt.subplots(1, len(a.maps), figsize=(6 * len(a.maps), 6))
    stats = {}
    for ax, m in zip(np.atleast_1d(axs), a.maps):
        lab, stem = m.split("=", 1)
        im, res, org = load(stem)
        occ = im < 50
        stats[lab] = dict(occupied=int(occ.sum()), occupied_m2=round(float(occ.sum() * res * res), 3), res=res)
        h, w = im.shape
        ext = [org[0], org[0] + w * res, org[1], org[1] + h * res]
        ax.imshow(im, cmap="gray", extent=ext, interpolation="nearest")
        ax.set_title(f"{lab}\noccupied {occ.sum()} cells ({occ.sum() * res * res:.2f} m²)", fontsize=10)
        rr, cc = np.nonzero(occ)    # crop to the walls + 0.5 m
        ax.set_xlim(org[0] + cc.min() * res - 0.5, org[0] + (cc.max() + 1) * res + 0.5)
        ax.set_ylim(org[1] + (h - rr.max() - 1) * res - 0.5, org[1] + (h - rr.min()) * res + 0.5)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(a.out, dpi=130)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
