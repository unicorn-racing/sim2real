"""Outline, holes and top texture of a flat part photographed from above next to a ruler (generalises plate_outline.py).

    python scripts/car/part_outline.py <photo> --scale PX_PER_MM --roi x0 y0 x1 y1 --name <part> --out <dir>
        [--mode grabcut|blue|dark] [--exclude x0 y0 x1 y1 ...] [--eps 1.0] [--min-hole 15] [--rotate DEG]

Segmentation inside --roi (original photo pixels): ``grabcut`` (OpenCV GrabCut seeded with the ROI as "probably foreground"
and its 6 px border as background: silver and black parts on the beige table), ``blue`` (anodised parts: OpenCV hue 95-125,
saturation > 90) or ``dark`` (luminance < 90). --exclude boxes are forced to background (a ruler edge, a label). Largest
region, its holes (> --min-hole mm^2). Part frame: origin at the outline's bounding-box centre, u = photo right, v = photo
up, mm; --rotate turns the part frame by DEG (counter-clockwise) before the box is taken (to straighten a part lying askew).
Writes <out>/<name>.json (outer, holes, size, area, px/mm) and <out>/<name>.png (RGBA texture, 8 px/mm, axis-aligned
with u right and v up, alpha = the part), and <out>/<name>_check.png (outline over the photo).
"""
import argparse
import json
import math
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--roi", type=int, nargs=4, required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--mode", default="grabcut", choices=["grabcut", "blue", "dark"])
    ap.add_argument("--exclude", type=int, nargs="*", default=[]); ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--min-hole", type=float, default=15.0); ap.add_argument("--rotate", type=float, default=0.0)
    ap.add_argument("--ppm", type=float, default=8.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bgr = cv2.imread(a.photo)
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = a.roi
    m = np.zeros((H, W), np.uint8)
    if a.mode == "grabcut":
        gc = np.full((H, W), cv2.GC_BGD, np.uint8)
        gc[y0:y1, x0:x1] = cv2.GC_PR_FGD
        b = 6
        gc[y0:y0 + b, x0:x1] = gc[y1 - b:y1, x0:x1] = cv2.GC_BGD
        gc[y0:y1, x0:x0 + b] = gc[y0:y1, x1 - b:x1] = cv2.GC_BGD
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, gc, None, bg, fg, 8, cv2.GC_INIT_WITH_MASK)
        m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if a.mode == "blue":
            sel = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 125) & (hsv[..., 1] > 90)
        else:
            sel = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 90
        m[y0:y1, x0:x1] = sel[y0:y1, x0:x1]
    for i in range(0, len(a.exclude), 4):
        ex0, ey0, ex1, ey1 = a.exclude[i:i + 4]
        m[ey0:ey1, ex0:ex1] = 0
    m[:y0] = 0; m[y1:] = 0; m[:, :x0] = 0; m[:, x1:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier = hier[0]
    oi = max((i for i in range(len(cs)) if hier[i][3] < 0), key=lambda i: cv2.contourArea(cs[i]))
    hi = [i for i in range(len(cs)) if hier[i][3] == oi and cv2.contourArea(cs[i]) / a.scale ** 2 > a.min_hole]
    th = math.radians(a.rotate)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    def uv(c):     # photo px -> part mm (u right, v up), rotated, not yet centred
        p = np.stack([c[:, 0] / a.scale, -c[:, 1] / a.scale], 1)
        return p @ R.T

    out_all = uv(cs[oi][:, 0, :].astype(float))
    ctr = 0.5 * (out_all.min(0) + out_all.max(0))

    def poly(c):
        c = cv2.approxPolyDP(c, a.eps, True)[:, 0, :].astype(float)
        return (uv(c) - ctr).round(3)

    outer = poly(cs[oi]); holes = [poly(cs[i]) for i in hi]
    size = (out_all.max(0) - out_all.min(0)).round(2)
    area = (cv2.contourArea(cs[oi]) - sum(cv2.contourArea(cs[i]) for i in hi)) / a.scale ** 2
    cpx = ctr @ R                                 # bbox centre back in unrotated mm -> photo px
    js = {"photo": os.path.basename(a.photo), "scale_px_per_mm": a.scale, "roi": a.roi, "mode": a.mode, "rotate_deg": a.rotate,
          "center_px": [round(float(cpx[0] * a.scale), 1), round(float(-cpx[1] * a.scale), 1)],
          "size_mm": size.tolist(), "area_mm2": round(float(area), 1), "outer_mm": outer.tolist(),
          "holes_mm": [h.tolist() for h in holes], "texture": f"{a.name}.png", "texture_ppm": a.ppm}
    json.dump(js, open(os.path.join(a.out, f"{a.name}.json"), "w"), indent=1)
    # texture: u right, v up, centred, a.ppm px/mm
    Wt, Ht = int(math.ceil(size[0] * a.ppm)), int(math.ceil(size[1] * a.ppm))
    r, c = np.mgrid[0:Ht, 0:Wt].astype(np.float64)
    u = (c + 0.5) / a.ppm - size[0] / 2; v = size[1] / 2 - (r + 0.5) / a.ppm
    p = (np.stack([u, v], -1) + ctr) @ R          # back to unrotated mm
    mapx = (p[..., 0] * a.scale).astype(np.float32); mapy = (-p[..., 1] * a.scale).astype(np.float32)
    tex = cv2.remap(bgr, mapx, mapy, cv2.INTER_AREA if a.scale > a.ppm else cv2.INTER_LINEAR)
    al = cv2.remap(m * 255, mapx, mapy, cv2.INTER_LINEAR)
    cv2.imwrite(os.path.join(a.out, f"{a.name}.png"), np.dstack([tex, al]))
    chk = bgr[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20].copy()
    off = np.array([max(0, x0 - 20), max(0, y0 - 20)])
    cv2.drawContours(chk, [cs[oi] - off], -1, (0, 0, 255), 2)
    cv2.drawContours(chk, [cs[i] - off for i in hi], -1, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(a.out, f"{a.name}_check.png"), chk)
    print(json.dumps({k: v for k, v in js.items() if k not in ("outer_mm", "holes_mm")}), f"holes {len(holes)}")


if __name__ == "__main__":
    main()
