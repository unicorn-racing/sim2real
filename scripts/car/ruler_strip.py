"""Cut a ruler out of a photo as one image with pixel marks, to read the printed labels (mm) against photo pixels.

    python scripts/car/ruler_strip.py <photo> <out.png> --box x0 y0 x1 y1 [--axis y|x] [--mark 20] [--seg 300] [--zoom 2]

--box: the ruler (original photo pixels); --axis: the direction the ruler runs. The strip is cut into segments of --seg px
along the ruler, each zoomed and laid side by side, with a red mark and the photo coordinate every --mark px. Read off
"label L at pixel p" for several labels, then fit p(L) (scripts/car/ruler_fit.py) for the scale and the perspective.
"""
import argparse

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("photo"); ap.add_argument("out")
ap.add_argument("--box", type=int, nargs=4, required=True); ap.add_argument("--axis", default="y", choices=["x", "y"])
ap.add_argument("--mark", type=int, default=20); ap.add_argument("--seg", type=int, default=300)
ap.add_argument("--zoom", type=float, default=2.0)
a = ap.parse_args()
im = Image.open(a.photo).convert("RGB")
x0, y0, x1, y1 = a.box
tiles = []
if a.axis == "y":
    for s in range(y0, y1, a.seg):
        e = min(s + a.seg, y1)
        c = im.crop((x0, s, x1, e)); d = ImageDraw.Draw(c)
        for p in range((s // a.mark + 1) * a.mark, e, a.mark):
            d.line([(0, p - s), (12, p - s)], fill=(255, 0, 0), width=1); d.text((14, p - s - 6), str(p), fill=(255, 70, 70))
        tiles.append(c.resize((int(c.width * a.zoom), int(c.height * a.zoom))))
    W = sum(t.width + 8 for t in tiles); H = max(t.height for t in tiles)
    S = Image.new("RGB", (W, H), "white"); x = 0
    for t in tiles:
        S.paste(t, (x, 0)); x += t.width + 8
else:
    for s in range(x0, x1, a.seg):
        e = min(s + a.seg, x1)
        c = im.crop((s, y0, e, y1)); d = ImageDraw.Draw(c)
        for p in range((s // a.mark + 1) * a.mark, e, a.mark):
            d.line([(p - s, 0), (p - s, 12)], fill=(255, 0, 0), width=1); d.text((p - s - 8, 14), str(p), fill=(255, 70, 70))
        tiles.append(c.resize((int(c.width * a.zoom), int(c.height * a.zoom))))
    W = max(t.width for t in tiles); H = sum(t.height + 8 for t in tiles)
    S = Image.new("RGB", (W, H), "white"); y = 0
    for t in tiles:
        S.paste(t, (0, y)); y += t.height + 8
S.save(a.out)
print(S.size)
