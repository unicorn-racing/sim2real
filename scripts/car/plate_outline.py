"""Outline, holes and top texture of a flat chassis plate from a top-down photo next to an L-ruler.

    python scripts/car/plate_outline.py <photo> --scale PX_PER_MM --rear-y Y --center-x X --rear-x-mm XR \
        [--ruler-x X0] [--ruler-y Y0] [--dark 150] --out <dir>

Table pixels are bright and warm (luminance > --bright and hue < 40 or > 165 of 180); everything else is plate (carbon, milled
pockets and glare are bluish grey), outside the ruler (x < --ruler-x or y > --ruler-y are the ruler; set them a few px inside
the ruler edge and give --snap-x / --snap-y, the ruler edge the plate was laid against: outline vertices within 3 px of the
cut are moved onto it), largest connected region after a 5 px closing. Holes are the table pixels the region encloses (cv2 RETR_CCOMP).
Car frame: x forward = down the photo (the plate's rear end is at photo row --rear-y and at car x --rear-x-mm), y left =
photo right of --center-x, mm. Writes <out>/plate_outline.json (outer and holes in car mm, area, photo bbox),
<out>/plate_top.png (the photo inside the outline, RGBA, axis-aligned in the car frame at 4 px/mm, row 0 = front, column 0 = left)
and <out>/plate_check.png (the outline over the photo).
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--rear-y", type=float, required=True); ap.add_argument("--center-x", type=float, required=True)
    ap.add_argument("--rear-x-mm", type=float, required=True)
    ap.add_argument("--ruler-x", type=int, default=0); ap.add_argument("--ruler-y", type=int, default=10 ** 6)
    ap.add_argument("--bright", type=int, default=185); ap.add_argument("--eps", type=float, default=1.2)
    ap.add_argument("--snap-x", type=float); ap.add_argument("--snap-y", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bgr = cv2.imread(a.photo)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    table = (g > a.bright) & ((hsv[..., 0] < 40) | (hsv[..., 0] > 165))
    m = (~table).astype(np.uint8)
    m[:, :a.ruler_x] = 0
    m[a.ruler_y:, :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier = hier[0]
    outer_i = [i for i in range(len(cs)) if hier[i][3] < 0]
    outer_i = max(outer_i, key=lambda i: cv2.contourArea(cs[i]))
    holes_i = [i for i in range(len(cs)) if hier[i][3] == outer_i and cv2.contourArea(cs[i]) > 20]

    def to_car(c):
        c = cv2.approxPolyDP(c, a.eps, True)[:, 0, :].astype(float)
        if a.snap_x is not None:
            c[c[:, 0] <= a.ruler_x + 3, 0] = a.snap_x
        if a.snap_y is not None:
            c[c[:, 1] >= a.ruler_y - 4, 1] = a.snap_y
        x = a.rear_x_mm + (c[:, 1] - a.rear_y) / a.scale
        y = (c[:, 0] - a.center_x) / a.scale
        return np.stack([x, y], 1)

    outer = to_car(cs[outer_i]); holes = [to_car(cs[i]) for i in holes_i]
    area_px = cv2.contourArea(cs[outer_i]) - sum(cv2.contourArea(cs[i]) for i in holes_i)
    out = {"photo": os.path.basename(a.photo), "scale_px_per_mm": a.scale, "outer_mm": outer.round(2).tolist(),
           "holes_mm": [h.round(2).tolist() for h in holes], "area_mm2": round(area_px / a.scale ** 2, 1),
           "length_mm": round(float(np.ptp(outer[:, 0])), 2), "width_mm": round(float(np.ptp(outer[:, 1])), 2),
           "x_range_mm": [round(float(outer[:, 0].min()), 2), round(float(outer[:, 0].max()), 2)],
           "y_range_mm": [round(float(outer[:, 1].min()), 2), round(float(outer[:, 1].max()), 2)]}
    json.dump(out, open(os.path.join(a.out, "plate_outline.json"), "w"), indent=1)
    # texture: car frame, 4 px/mm, row 0 = front (max x), column 0 = left (max y)
    ppm = 4.0
    x0, x1 = out["x_range_mm"]; y0, y1 = out["y_range_mm"]
    W, H = int(np.ceil((y1 - y0) * ppm)), int(np.ceil((x1 - x0) * ppm))
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)
    xc = x1 - (r + 0.5) / ppm; yc = y1 - (c + 0.5) / ppm
    mapx = (a.center_x + yc * a.scale).astype(np.float32)
    mapy = (a.rear_y + (xc - a.rear_x_mm) * a.scale).astype(np.float32)
    tex = cv2.remap(bgr, mapx, mapy, cv2.INTER_AREA if a.scale > ppm else cv2.INTER_LINEAR)
    alpha = cv2.remap(m * 255, mapx, mapy, cv2.INTER_LINEAR)
    cv2.imwrite(os.path.join(a.out, "plate_top.png"), np.dstack([tex, alpha]))
    chk = bgr.copy()
    cv2.drawContours(chk, [cs[outer_i]], -1, (0, 0, 255), 2)
    cv2.drawContours(chk, [cs[i] for i in holes_i], -1, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(a.out, "plate_check.png"), cv2.resize(chk, None, fx=0.5, fy=0.5))
    print(json.dumps({k: v for k, v in out.items() if k not in ("outer_mm", "holes_mm")}), f"holes {len(holes)}")


if __name__ == "__main__":
    main()
