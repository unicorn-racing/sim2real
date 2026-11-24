"""Two frame folders of scripts/scene/drive_hall_demo.py side by side as one GIF (GIF A of 2026-11-23).

    ~/miniforge3/envs/rsim/bin/python scripts/scene/make_side_by_side_gif.py <frames_flat> <frames_mapped> <out.gif> [fps 10] [colours 64]

Frames are resampled from 12.5 fps to ``fps``, lightly smoothed (PIL SMOOTH, keeps the GIF small), labelled, and
quantised to one shared palette (``colours``) built from four frames, without dithering.
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
fps = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
colors = int(sys.argv[5]) if len(sys.argv) > 5 else 64
ta, tb = json.load(open(os.path.join(a, 'track.json'))), json.load(open(os.path.join(b, 'track.json')))
n = min(len(ta['frames']), len(tb['frames']))
src_fps = 12.5
idx = np.unique(np.round(np.arange(0, n, src_fps / fps)).astype(int))
idx = idx[idx < n]
raw = []
for k in idx:
    A = Image.open(os.path.join(a, f'frame_{k:04d}.png')).convert('RGB').filter(ImageFilter.SMOOTH)
    B = Image.open(os.path.join(b, f'frame_{k:04d}.png')).convert('RGB').filter(ImageFilter.SMOOTH)
    W = Image.new('RGB', (A.width + B.width, A.height + 18), (255, 255, 255))
    W.paste(A, (0, 18)); W.paste(B, (A.width, 18))
    d = ImageDraw.Draw(W)
    fa, fb = ta['frames'][k], tb['frames'][k]
    d.text((4, 3), f"v1-flat  t={fa['t']:.1f}s v={fa['v']:.1f}m/s", fill=(0, 0, 0))
    d.text((A.width + 4, 3), f"v1-as-mapped  t={fb['t']:.1f}s v={fb['v']:.1f}m/s", fill=(0, 0, 0))
    raw.append(W)
# one shared palette from a few frames
probe = Image.new('RGB', (raw[0].width, raw[0].height * 4))
for i, k in enumerate(np.linspace(0, len(raw) - 1, 4).astype(int)):
    probe.paste(raw[k], (0, i * raw[0].height))
pal = probe.quantize(colors=colors, method=Image.MEDIANCUT)
frames = [r.quantize(palette=pal, dither=Image.Dither.NONE) for r in raw]
frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(round(1000 / fps)), loop=0, optimize=True)
print(out, len(frames), 'frames', raw[0].size, os.path.getsize(out), 'bytes')
