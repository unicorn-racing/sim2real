"""Top-view GIF of one lap: the real car and the two sim cars, each from its own lap start (compare_closedloop.py output).

    ~/miniforge3/envs/rsim/bin/python -I scripts/closedloop/make_lap_gif.py <results dir> [level] [speedup]

Uses <results>/laps_for_gif.npz (the median-time lap of every source). Writes <results>/gif_lap_<level>.gif:
<= 640 px wide, 10 frames per second, played at `speedup` x real time (default 1.25, so an 11.5 s lap fits in 10 s).
"""
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_closedloop import CARS, COLOR, LABEL, hall_background  # noqa: E402


def main():
    R = sys.argv[1]
    lv = sys.argv[2] if len(sys.argv) > 2 else "fast"
    speed = float(sys.argv[3]) if len(sys.argv) > 3 else 1.25
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from PIL import Image

    d = np.load(os.path.join(R, "laps_for_gif.npz"))
    srcs = [s for s in ("real", *CARS) if f"{lv}__{s}__xy" in d.files]
    rl = d[f"{lv}__raceline"]
    laps = {s: (d[f"{lv}__{s}__t"], d[f"{lv}__{s}__xy"], d[f"{lv}__{s}__v"], float(d[f"{lv}__{s}__meta"][0]),
                str(d[f"{lv}__{s}__run"])) for s in srcs}
    T = max(v[3] for v in laps.values())
    fps = 10.0
    frames = int(np.ceil(T / (speed / fps))) + 6
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=100)
    hall_background(ax)
    px, py, dl, dr, tx, ty = rl.T
    for sgn, w in ((1, dl), (-1, dr)):
        ax.plot(px - sgn * w * ty, py + sgn * w * tx, color="#999999", lw=0.6, ls="--")
    ax.plot(px, py, color="#bbbbbb", lw=0.5, ls=":")
    ax.set_aspect("equal")
    ax.set_xlim(px.min() - 3.0, px.max() + 3.0)
    ax.set_ylim(py.min() - 3.0, py.max() + 3.0)
    ax.set_xticks([])
    ax.set_yticks([])
    lines, cars, texts = {}, {}, {}
    for k, s in enumerate(srcs):
        lines[s], = ax.plot([], [], color=COLOR[s], lw=1.6, alpha=0.85)
        cars[s] = ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, color=COLOR[s], zorder=5))
        texts[s] = ax.text(0.01, 0.97 - 0.05 * k, "", transform=ax.transAxes, color=COLOR[s], fontsize=9, va="top",
                           family="monospace")
    clock = ax.text(0.99, 0.02, "", transform=ax.transAxes, ha="right", fontsize=9)
    ax.set_title(f"one {lv} lap, top view of the 11-11 hall ({speed:g}x)", fontsize=10)
    fig.tight_layout()
    imgs = []
    box = np.array([[-0.08, -0.15], [0.44, -0.15], [0.44, 0.15], [-0.08, 0.15]])
    for f in range(frames):
        t = min(f * speed / fps, T)
        for s in srcs:
            tt, xy, vv, lt, run = laps[s]
            i = int(np.searchsorted(tt, min(t, tt[-1])))
            i = min(i, len(tt) - 1)
            lines[s].set_data(xy[: i + 1, 0], xy[: i + 1, 1])
            j0, j1 = max(i - 2, 0), min(i + 2, len(tt) - 1)
            h = np.arctan2(xy[j1, 1] - xy[j0, 1], xy[j1, 0] - xy[j0, 0])
            c, sn = np.cos(h), np.sin(h)
            cars[s].set_xy(xy[i] + box @ np.array([[c, sn], [-sn, c]]))
            done = t >= lt
            texts[s].set_text(f"{LABEL[s].split(' (')[0]:<10} {'lap ' + format(lt, '.2f') + ' s' if done else format(vv[i], '4.1f') + ' m/s'}")
        clock.set_text(f"t = {t:5.2f} s")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    out = os.path.join(R, f"gif_lap_{lv}.gif")
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    w, h = imgs[0].size
    print(f"{out}: {w}x{h}, {len(imgs)} frames, {len(imgs) / fps:.1f} s, {os.path.getsize(out) / 1e6:.2f} MB; laps "
          + ", ".join(f"{s} {laps[s][4]} {laps[s][3]:.2f} s" for s in srcs))


if __name__ == "__main__":
    main()
