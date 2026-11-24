"""Before/after figures: video frame | hall v1 | hall v2 from approximately matching viewpoints, and an orbit GIF.

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/video/hall_v2_compare.py stills --cameras <cams.json> \
        --names <names.txt> --render v1=<dir> v2=<dir> --out <png> [--width 1200]
    ... gif --cameras <cams.json> --names <names_orbit.txt> --render v1=<dir> v2=<dir> --out <gif> [--fps 5 --width 640]

Renders are the linear ``HdrColor`` of ``render_isaac_cameras.py``. Exposure: stills: each render is scaled so its
median luminance equals the frame's (the viewpoints only approximately match, so this is a per-view auto
exposure, like the phone's); GIF: one scale per hall version (median over the orbit) to the median luminance of
the video frames listed with ``--ref-frames`` (default: all frames of the stills cameras). Then sRGB, labels.
Also prints per-view luminance ratios ceiling/walls/floor bands (top/middle/bottom thirds) for photo and renders.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def Y(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(text) + 6, 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 0))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["stills", "gif"])
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--render", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--ref-frames", nargs="*", default=None)
    ap.add_argument("--colors", type=int, default=160)
    a = ap.parse_args()
    cams = {c["name"]: c for c in json.load(open(a.cameras))["cameras"]}
    names = [l.strip() for l in open(a.names) if l.strip()]
    R = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in a.render]
    load = lambda d, n: np.load(os.path.join(d, n + ".npy")).astype(np.float32)   # noqa: E731
    if a.mode == "stills":
        pw = a.width // (1 + len(R))
        rows, stats = [], {}
        for n in names:
            c = cams[n]
            ph = lin(np.asarray(Image.open(c["image"]).convert("RGB").resize((360, 640)), np.float32) / 255)
            ims = [label(Image.fromarray((srgb(ph) * 255).astype(np.uint8)), f"video frame {c.get('frame')}")]
            st = {"photo": [float(np.median(Y(ph[i * 213:(i + 1) * 213]))) for i in range(3)],
                  "photo_rgb": [ph[i * 213:(i + 1) * 213].reshape(-1, 3).mean(0).tolist() for i in range(3)]}
            for nm, d in R:
                r = load(d, n)
                k = np.median(Y(ph)) / max(np.median(Y(r)), 1e-6)
                ims.append(label(Image.fromarray((srgb(r * k) * 255).astype(np.uint8)), f"{nm} (Isaac RTX)"))
                st[nm] = [float(np.median(Y(r[i * 213:(i + 1) * 213]) * k)) for i in range(3)]
                st[nm + "_rgb"] = [(r[i * 213:(i + 1) * 213] * k).reshape(-1, 3).mean(0).tolist() for i in range(3)]
            stats[n] = st
            ph_h = int(pw * 640 / 360)
            row = Image.new("RGB", (pw * len(ims), ph_h))
            for i, im in enumerate(ims):
                row.paste(im.resize((pw, ph_h), Image.LANCZOS), (i * pw, 0))
            rows.append(row)
        cols = 2
        rw, rh = rows[0].size
        G = Image.new("RGB", (rw * cols + 10, rh * ((len(rows) + 1) // cols)), (255, 255, 255))
        for i, r in enumerate(rows):
            G.paste(r, ((i % cols) * (rw + 10), (i // cols) * rh))
        G.save(a.out, optimize=True)
        print("STILLS", a.out, G.size, f"{os.path.getsize(a.out) / 1e6:.2f} MB")
        for n, st in stats.items():
            print(n, {k: [round(x / max(v[1], 1e-6), 2) for x in v] for k, v in st.items() if not k.endswith("_rgb")})
        # scores: band luminance ratios (top/bottom third vs middle) and band colour (CIE76 dE of the mean colours)
        from skimage.color import rgb2lab
        sc = {}
        for nm, _ in R:
            lum_e = [abs(np.log(max(st[nm][i] / st[nm][1], 1e-3) / (st["photo"][i] / st["photo"][1])))
                     for st in stats.values() for i in (0, 2)]
            de = [float(np.linalg.norm(rgb2lab(srgb(np.array(st[nm + "_rgb"][i]))[None, None])[0, 0]
                                       - rgb2lab(srgb(np.array(st["photo_rgb"][i]))[None, None])[0, 0]))
                  for st in stats.values() for i in range(3)]
            sc[nm] = {"band_log_ratio_err": float(np.mean(lum_e)), "band_colour_dE76": float(np.mean(de))}
        json.dump({"scores": sc, "per_view": stats}, open(os.path.splitext(a.out)[0] + "_bands.json", "w"), indent=1)
        print("SCORES", json.dumps({k: {m: round(x, 3) for m, x in v.items()} for k, v in sc.items()}))
    else:
        ref = a.ref_frames or sorted(glob.glob(os.path.join(os.path.dirname(cams[names[0]].get("image") or ""), "*.jpg")))[::10]
        yref = float(np.median([np.median(Y(lin(np.asarray(Image.open(p).convert("RGB").resize((90, 160)), np.float32) / 255)))
                                for p in ref]))
        ks = {nm: yref / float(np.median([np.median(Y(load(d, n))) for n in names])) for nm, d in R}
        pw = a.width // len(R)
        frames = []
        for n in names:
            row = Image.new("RGB", (pw * len(R), int(pw * 640 / 360)))
            for i, (nm, d) in enumerate(R):
                im = Image.fromarray((srgb(load(d, n) * ks[nm]) * 255).astype(np.uint8)).resize((pw, int(pw * 640 / 360)), Image.LANCZOS)
                row.paste(label(im, f"{nm}"), (i * pw, 0))
            frames.append(row.convert("P", palette=Image.ADAPTIVE, colors=a.colors))
        frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
        print("GIF", a.out, frames[0].size, len(frames), f"{len(frames) / a.fps:.1f} s", f"{os.path.getsize(a.out) / 1e6:.2f} MB",
              "exposure", {k: round(v, 3) for k, v in ks.items()})


if __name__ == "__main__":
    main()
