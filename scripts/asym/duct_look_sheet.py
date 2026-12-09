"""Duct look sheet: crops of the hall video frames that show the real ducts (only the lower part of each frame: floor and
ducts, no people) next to the simulator's front-camera stills with --duct-look grey and yellow.

    python scripts/asym/duct_look_sheet.py --frames <hall frames dir> --stills <dir with grey/ yellow/> --out sheet.png
"""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--stills", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--s", default="13,30")
a = ap.parse_args()
W = 640
tiles = []
for f in ("hall_000548", "hall_000700"):          # lower 42 % of the frame: ducts on the floor only
    im = Image.open(os.path.join(a.frames, f + ".jpg")).convert("RGB")
    w, h = im.size
    c = im.crop((0, int(h * 0.58), w, h))
    tiles.append((f"video frame {f[-4:]} (lower part)", c.resize((W, int(c.size[1] * W / c.size[0])))))
for s in a.s.split(","):
    for look in ("grey", "yellow"):
        im = Image.open(os.path.join(a.stills, look, f"still_s{s}_front.png")).convert("RGB")
        tiles.append((f"sim --duct-look {look}, s={s} m (front camera)", im.resize((W, int(im.size[1] * W / im.size[0])))))
cols = 2
rows = (len(tiles) + 1) // 2
hrow = [max(t[1].size[1] for t in tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
sheet = Image.new("RGB", (cols * W, sum(hrow)), "white")
y = 0
for r in range(rows):
    for c in range(cols):
        k = r * cols + c
        if k >= len(tiles):
            break
        lab, im = tiles[k]
        sheet.paste(im, (c * W, y))
        d = ImageDraw.Draw(sheet)
        d.rectangle((c * W, y, c * W + 7 * len(lab) + 8, y + 16), fill="black")
        d.text((c * W + 4, y + 2), lab, fill="yellow")
    y += hrow[r]
sheet.save(a.out)
print(a.out, sheet.size)
