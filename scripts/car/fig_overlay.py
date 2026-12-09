"""Size check of the carbon-plate car model: the assembly photos and the model's top view resampled into the car frame at the
same scale, the model's edges drawn over the photos.

    python scripts/car/fig_overlay.py <results dir> <render dir with view_top_chassis.png + views_chassis.json> <out.png>

Photo -> car frame (mm, x forward, y left): img15 (rear half) x = rear_x + (row - 900) / 4.739, y = (col - 595.6) / 4.739;
img14 (front half) x = front_x + (row - 1125) / 4.243, y = (col - 617.7) / 4.243 (rows of the axle lines, the plate centre
column; scales from the 1 mm ruler ticks). Render: orthographic top view, centre (0, 0), views_chassis.json m_per_px.
"""
import json
import os
import sys

import cv2
import numpy as np

R, REN, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FX, RX = 162.5, -162.5
PPM = 4.0
X = np.arange(-215, 215, 1 / PPM); Y = np.arange(170, -170, -1 / PPM)      # image rows = y (left up), cols = x (front right)
xx, yy = np.meshgrid(X, Y)


def sample(img, col, row):
    return cv2.remap(img, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderValue=(255, 255, 255))


p15 = cv2.imread(os.path.join(R, "photos", "img15.jpg")); p14 = cv2.imread(os.path.join(R, "photos", "img14.jpg"))
rear = sample(p15, 595.6 + yy * 4.739, 900 + (xx - RX) * 4.739)
front = sample(p14, 617.7 + yy * 4.243, 1125 + (xx - FX) * 4.243)
photo = np.where((xx > 0)[..., None], front, rear)
v = json.load(open(os.path.join(REN, "views_chassis.json")))["top"]
ren = cv2.imread(os.path.join(REN, "view_top_chassis.png"))
H, W = ren.shape[:2]
rimg = sample(ren, W / 2 + xx / 1000 / v["m_per_px"], H / 2 - yy / 1000 / v["m_per_px"])
# model outlines from the spec (vectors, top view): plate outline, flat parts lying in the xy plane, boxes and cylinders
spec_dir = os.environ.get("CARBON_SPEC", os.path.join(os.path.dirname(REN), "..", "..", "..", "unicorn-racing-local", "sim-assets", "tools", "carbon"))
sys.path.insert(0, spec_dir)
import carbon_spec as cs  # noqa: E402

to_px = lambda x, y: (int(round((x - X[0]) * PPM)), int(round((Y[0] - y) * PPM)))   # noqa: E731
over = photo.copy()
for gx in range(-210, 211, 10):
    c = (215, 215, 215) if gx % 50 else (150, 150, 150)
    cv2.line(over, to_px(gx, Y[0]), to_px(gx, Y[-1]), c, 1)
for gy in range(-160, 161, 10):
    c = (215, 215, 215) if gy % 50 else (150, 150, 150)
    cv2.line(over, to_px(X[0], gy), to_px(X[-1], gy), c, 1)
for gx in range(-200, 201, 50):
    cv2.putText(over, str(gx), to_px(gx + 1, -165), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
for gy in range(-150, 151, 50):
    cv2.putText(over, str(gy), to_px(-213, gy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
outer, _ = cs.plate_polygons()
cv2.polylines(over, [np.array([to_px(x, y) for x, y in outer], np.int32)], True, (0, 0, 255), 2)
AXV = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
for p in cs.PARTS:
    if not p["visual"] or p["body"] not in cs.BODIES:
        continue
    x0, y0, z0 = p["pos"]
    col = (0, 0, 255) if p["src"].startswith(("photo", "derived")) else (255, 0, 255)
    if p["shape"] == "extrude":
        d = json.load(open(os.path.join(cs.HERE, "parts", f"{p['outline']}.json")))
        if p["u"] in AXV and p["v"] in AXV:
            u, v = np.array(AXV[p["u"]]), np.array(AXV[p["v"]])
            pts = [to_px(*(np.array([x0, y0]) + a * u + b * v)) for a, b in d["outer_mm"]]
        else:      # standing part: its footprint
            u = AXV.get(p["u"], (0, 0)); v = AXV.get(p["v"], (0, 0))
            half = np.abs(np.array(u)) * d["size_mm"][0] / 2 + np.abs(np.array(v)) * d["size_mm"][1] / 2
            n_ = np.array([1, 1]) - np.abs(np.array(u)) - np.abs(np.array(v))
            half = half + n_ * p["size"][0] / 2
            pts = [to_px(x0 - half[0], y0 - half[1]), to_px(x0 + half[0], y0 - half[1]), to_px(x0 + half[0], y0 + half[1]), to_px(x0 - half[0], y0 + half[1])]
        cv2.polylines(over, [np.array(pts, np.int32)], True, col, 2)
    elif p["shape"] in ("box", "cyl"):
        if p["shape"] == "box":
            hx, hy = p["size"][0] / 2, p["size"][1] / 2
        else:
            d_, L_ = p["size"]
            hx, hy = {"x": (L_ / 2, d_ / 2), "y": (d_ / 2, L_ / 2), "z": (d_ / 2, d_ / 2)}[p["axis"]]
        cv2.rectangle(over, to_px(x0 - hx, y0 + hy), to_px(x0 + hx, y0 - hy), col, 1)
    else:
        continue
    cv2.putText(over, p["name"], to_px(x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)
cv2.line(over, (int((0 - X[0]) * PPM), 0), (int((0 - X[0]) * PPM), over.shape[0]), (0, 200, 255), 1)
lab = lambda im, t: cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)   # noqa: E731
a, b, c = photo.copy(), rimg.copy(), over
lab(a, "photos in the car frame (rear: img15, front: img14), 4 px/mm"); lab(b, "model, top view (same frame and scale)")
lab(c, "model outlines from the spec on the photos (red: photo/derived parts, magenta: assumed), 10 mm grid")
cv2.imwrite(OUT, np.vstack([np.hstack([a, b]), np.hstack([c, np.full_like(c, 255)])]))
cv2.imwrite(OUT.replace(".png", "_outlines.png"), c)
print("wrote", OUT)
