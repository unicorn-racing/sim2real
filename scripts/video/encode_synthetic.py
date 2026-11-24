"""Turn rendered synthetic frames into phone-like videos (mp4) with the faults a phone adds.

    rsim/bin/python scripts/video/encode_synthetic.py --render <render_dir>/render --out <dir> [--clips car stand]

Per clip: auto-exposure drift (smooth, +-``--ev-amp`` EV, applied in linear light), motion blur on a random
``--blur-frac`` of the frames (line kernel 9-21 px, random direction), sensor noise (Gaussian, ``--noise`` in
8-bit units), then HEVC (libx265, yuv420p, BT.709 tags, ``--fps``) with QuickTime-style metadata tags (make,
model, 35 mm-equivalent focal length) so the extraction step's metadata path is exercised. ``--hlg-clip``
also writes an iPhone-like 10-bit HLG / BT.2020 HEVC copy of one clip to test the HDR tone-mapping path.
Writes ``<out>/<clip>.mp4`` and ``<out>/synthetic_video_truth.json`` (gain and blur per frame).
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_texture import linear_to_srgb, srgb_to_linear  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--render", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--clips", nargs="+", default=["car", "stand"])
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--ev-amp", type=float, default=0.3)
ap.add_argument("--blur-frac", type=float, default=0.15)
ap.add_argument("--noise", type=float, default=1.5)
ap.add_argument("--crf", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--focal35", type=float, default=26.0, help="35 mm-equivalent focal written as metadata")
ap.add_argument("--hlg-clip", default="car")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)
truth = {"fps": args.fps, "ev_amp": args.ev_amp, "noise": args.noise, "crf": args.crf, "clips": {}}


def line_kernel(length, ang):
    k = np.zeros((length, length))
    c = (length - 1) / 2
    for t in np.linspace(-c, c, 4 * length):
        k[int(round(c + t * math.sin(ang))), int(round(c + t * math.cos(ang)))] = 1
    return k / k.sum()


for clip in args.clips:
    files = sorted(glob.glob(os.path.join(args.render, clip, "*.png")))
    n = len(files)
    W, H = Image.open(files[0]).size
    t = np.arange(n) / args.fps
    ph = rng.uniform(0, 2 * math.pi, 2)
    ev = args.ev_amp * (0.6 * np.sin(2 * math.pi * t / 3.1 + ph[0]) + 0.4 * np.sin(2 * math.pi * t / 1.3 + ph[1]))
    blur = rng.random(n) < args.blur_frac
    out = os.path.join(args.out, f"{clip}.mp4")
    cmd = ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx265", "-crf", str(args.crf), "-preset", "medium",
           "-pix_fmt", "yuv420p", "-tag:v", "hvc1", "-x265-params", "log-level=error",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-movflags", "use_metadata_tags", "-metadata", "com.apple.quicktime.make=synthetic",
           "-metadata", "com.apple.quicktime.model=hall_v1_flat render",
           "-metadata", f"com.apple.quicktime.camera.focal_length.35mm_equivalent={args.focal35:g}", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = []
    for k, f in enumerate(files):
        img = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
        lin = srgb_to_linear(img) * 2.0 ** ev[k]
        b = None
        if blur[k]:
            L = int(rng.integers(9, 22))
            a = float(rng.uniform(0, math.pi))
            ker = line_kernel(L, a)
            lin = np.stack([ndimage.convolve(lin[..., c], ker, mode="nearest") for c in range(3)], -1)
            b = {"length_px": L, "angle_rad": a}
        s = linear_to_srgb(lin) * 255.0 + rng.normal(0, args.noise, lin.shape)
        p.stdin.write(np.clip(np.round(s), 0, 255).astype(np.uint8).tobytes())
        frames.append({"index": k, "src": os.path.basename(f), "ev": float(ev[k]), "gain": float(2.0 ** ev[k]), "blur": b})
    p.stdin.close()
    assert p.wait() == 0
    truth["clips"][clip] = {"mp4": out, "n": n, "width": W, "height": H, "frames": frames,
                            "n_blurred": int(blur.sum()), "bytes": os.path.getsize(out)}
    print(f"{clip}: {n} frames, {blur.sum()} blurred, {os.path.getsize(out) / 1e6:.1f} MB")
    if clip == args.hlg_clip:
        hlg = os.path.join(args.out, f"{clip}_hlg10.mp4")
        subprocess.run(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-i", out, "-vf",
                        "zscale=tin=bt709:pin=bt709:min=bt709:rin=tv:t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv:npl=203,"
                        "format=yuv420p10le", "-c:v", "libx265", "-crf", str(args.crf), "-tag:v", "hvc1",
                        "-x265-params", "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
                        "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
                        "-movflags", "use_metadata_tags", "-metadata", "com.apple.quicktime.make=synthetic-hlg",
                        hlg], check=True)
        truth["clips"][clip]["hlg_mp4"] = hlg
        print(f"{clip}: HLG copy {os.path.getsize(hlg) / 1e6:.1f} MB")
json.dump(truth, open(os.path.join(args.out, "synthetic_video_truth.json"), "w"), indent=1)
