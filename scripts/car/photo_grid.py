"""Overlay a labelled pixel grid on a photo (or a crop of it) so positions can be read off by eye.

    python scripts/car/photo_grid.py <photo> <out.png> [--crop x0 y0 x1 y1] [--step 100] [--scale 0.5]
Coordinates are pixels of the original photo.
"""
import argparse

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("photo"); ap.add_argument("out")
ap.add_argument("--crop", type=int, nargs=4); ap.add_argument("--step", type=int, default=100)
ap.add_argument("--scale", type=float, default=0.5)
a = ap.parse_args()
im = Image.open(a.photo).convert("RGB")
x0, y0, x1, y1 = a.crop or (0, 0, im.width, im.height)
im = im.crop((x0, y0, x1, y1))
s = a.scale
im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
d = ImageDraw.Draw(im)
for x in range((x0 // a.step + 1) * a.step, x1, a.step):
    X = (x - x0) * s
    d.line([(X, 0), (X, im.height)], fill=(255, 0, 0), width=1)
    d.text((X + 2, 2), str(x), fill=(255, 0, 0))
for y in range((y0 // a.step + 1) * a.step, y1, a.step):
    Y = (y - y0) * s
    d.line([(0, Y), (im.width, Y)], fill=(0, 160, 255), width=1)
    d.text((2, Y + 2), str(y), fill=(0, 160, 255))
im.save(a.out)
