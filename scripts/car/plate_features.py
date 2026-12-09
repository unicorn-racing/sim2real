"""Milled pockets, slots and screw holes of the chassis plate from the top-down photo, in the car frame (mm).

    python scripts/car/plate_features.py <photo> --outline plate_outline.json --scale 4.186 --rear-y 422 --center-x 613.4 \
        --rear-x-mm -196.9 --out plate_features.json [--check check.png]

Inside the plate outline (plate_outline.py), shrunk by 1.5 mm so the edge is not taken:
- pockets: milled (lighter, matte grey) regions, luminance 85-200, area > 150 mm^2, at least 8 mm wide;
- slots: lighter regions 2.5-7 mm wide and > 12 mm long (through, the table shows);
- holes: dark round blobs (luminance < 32), 2-40 mm^2, roughly round (through).
Car frame as plate_outline.py (x forward = down the photo, y left = photo right).
"""
import argparse
import json

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--outline", required=True)
    ap.add_argument("--scale", type=float, required=True); ap.add_argument("--rear-y", type=float, required=True)
    ap.add_argument("--center-x", type=float, required=True); ap.add_argument("--rear-x-mm", type=float, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--check")
    a = ap.parse_args()
    bgr = cv2.imread(a.photo); g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    po = json.load(open(a.outline)); s = a.scale

    def to_px(pts):
        p = np.array(pts, float)
        return np.stack([a.center_x + p[:, 1] * s, a.rear_y + (p[:, 0] - a.rear_x_mm) * s], 1)

    def to_car(c):
        c = c.astype(float)
        return np.stack([a.rear_x_mm + (c[:, 1] - a.rear_y) / s, (c[:, 0] - a.center_x) / s], 1)

    plate = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(plate, [to_px(po["outer_mm"]).astype(np.int32)], 1)
    for h in po["holes_mm"]:
        cv2.fillPoly(plate, [to_px(h).astype(np.int32)], 0)
    inner = cv2.erode(plate, np.ones((int(3 * s), int(3 * s)), np.uint8))
    light = ((g > 85) & (g < 200)).astype(np.uint8) & inner
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = {"pockets": [], "slots": [], "holes": []}
    cs, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        area = cv2.contourArea(c) / s ** 2
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        w, h = sorted((w / s, h / s))
        if area > 150 and w > 8:
            out["pockets"].append(to_car(cv2.approxPolyDP(c, 1.5, True)[:, 0, :]).round(2).tolist())
        elif 2.5 < w < 7 and h > 12:
            box = cv2.boxPoints(cv2.minAreaRect(c))
            out["slots"].append(to_car(box).round(2).tolist())
    dark = ((g < 32).astype(np.uint8)) & inner
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        area = cv2.contourArea(c) / s ** 2
        if not 2 < area < 40:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if area / (np.pi * (r / s) ** 2) < 0.5:
            continue
        p = to_car(np.array([[cx, cy]]))[0]
        out["holes"].append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(np.sqrt(area / np.pi)), 2)])
    json.dump(out, open(a.out, "w"), indent=1)
    print({k: len(v) for k, v in out.items()})
    if a.check:
        chk = bgr.copy()
        for k, col in (("pockets", (0, 200, 0)), ("slots", (255, 0, 255))):
            for poly in out[k]:
                cv2.polylines(chk, [to_px(poly).astype(np.int32)], True, col, 2)
        for x, y, r in out["holes"]:
            q = to_px([[x, y]])[0]
            cv2.circle(chk, (int(q[0]), int(q[1])), max(3, int(r * s)), (0, 0, 255), 2)
        cv2.imwrite(a.check, cv2.resize(chk[350:1850, 250:1000], None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    main()
