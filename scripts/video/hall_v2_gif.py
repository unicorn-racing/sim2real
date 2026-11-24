"""Side-by-side stills and a GIF: video frame | render(s) from the same camera pose (exposure-normalised).

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/video/hall_v2_gif.py --labels <eval>/labels \
        --render v1=<dir>:<k> v2=<dir>:<k> --names <names.txt> [--gains <project_report.json>] \
        [--gif out.gif --fps 5 --width 640] [--stills out.png --stills-n 6]

``--render name=dir:k``: ``<dir>/<stem>.npy`` linear HdrColor, k = exposure (the ``exposure_k`` of the score json).
Photos come from the label files (render size), divided by the frame's bake gain. Panels are labelled; masked
(transient / occluder) pixels are not hidden. GIF: palette per frame (adaptive), size printed.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def stem(n):
    return os.path.splitext(os.path.basename(n))[0]


def panel_row(n, a, renders, gains, pw):
    lab = np.load(os.path.join(a.labels, stem(n) + ".npz"))
    g = gains.get(n, 1.0)
    ph = lin_to_srgb(srgb_to_lin(lab["photo_srgb"].astype(np.float32) / 255) / g)
    ims = [("video", ph)]
    for name, d, k in renders:
        r = np.load(os.path.join(d, stem(n) + ".npy")).astype(np.float32)
        ims.append((name, lin_to_srgb(r * k)))
    H, W = ph.shape[:2]
    ph_h = int(round(pw * H / W))
    row = Image.new("RGB", (pw * len(ims), ph_h))
    d = ImageDraw.Draw(row)
    for i, (name, im) in enumerate(ims):
        p = Image.fromarray((im * 255 + 0.5).astype(np.uint8)).resize((pw, ph_h), Image.LANCZOS)
        row.paste(p, (i * pw, 0))
        d.rectangle([i * pw, 0, i * pw + 7 * len(name) + 6, 14], fill=(0, 0, 0))
        d.text((i * pw + 3, 1), name, fill=(255, 255, 0))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--render", nargs="+", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--gains", default=None)
    ap.add_argument("--gif", default="")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=50)
    ap.add_argument("--stills", default="")
    ap.add_argument("--stills-n", type=int, default=6)
    ap.add_argument("--stills-width", type=int, default=1200)
    a = ap.parse_args()
    names = [l.strip() for l in open(a.names) if l.strip()]
    gains = json.load(open(a.gains))["gains"] if a.gains else {}
    renders = []
    for s in a.render:
        name, rest = s.split("=", 1)
        d, k = rest.rsplit(":", 1)
        renders.append((name, d, float(k)))
    npan = 1 + len(renders)
    if a.gif:
        sel = names if len(names) <= a.max_frames else [names[i] for i in np.linspace(0, len(names) - 1, a.max_frames).round().astype(int)]
        frames = [panel_row(n, a, renders, gains, a.width // npan) for n in sel]
        pal = [f.convert("P", palette=Image.ADAPTIVE, colors=192) for f in frames]
        pal[0].save(a.gif, save_all=True, append_images=pal[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
        print("GIF", a.gif, frames[0].size, len(frames), "frames", f"{len(frames) / a.fps:.1f} s",
              f"{os.path.getsize(a.gif) / 1e6:.2f} MB")
    if a.stills:
        sel = [names[i] for i in np.linspace(0, len(names) - 1, a.stills_n).round().astype(int)]
        cols = 2
        rows = [panel_row(n, a, renders, gains, a.stills_width // cols // npan) for n in sel]
        rw, rh = rows[0].size
        G = Image.new("RGB", (rw * cols, rh * int(np.ceil(len(rows) / cols))), (255, 255, 255))
        for i, r in enumerate(rows):
            G.paste(r, ((i % cols) * rw, (i // cols) * rh))
        G.save(a.stills, optimize=True)
        print("STILLS", a.stills, G.size, f"{os.path.getsize(a.stills) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
