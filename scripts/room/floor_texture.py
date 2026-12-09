"""Seamless floor texture from camera frames of the floor (no calibration needed): crops -> lights removed -> quilted tile.

    python scripts/room/floor_texture.py --frames <dir of frames> --crops crops.json --out <dir> [--size 2048] [--seed 0]

crops.json: {"crops": [{"frame": "f_065.25.jpg", "box": [x, y, w, h]}, ...], "tile_m": 4.0} - squares of plain floor
(no cables, objects, people) near the bottom of the view, where the fisheye looks almost straight down.
Per crop (resized to 512 px): 1) everything wider than ~60 px is divided out (each channel over its Gaussian blur,
sigma 32 px): the light falloff and the ceiling lights' soft reflections; 2) what is still > 6 % brighter (reflection
cores) is filled from around it (OpenCV Telea inpainting, mask grown by 3 px); 3) brought to the median colour of all
crops. What is left is the
floor's own pattern: scuffs, cracks, speckle. 3) Quilting on a torus: 6 x the crop count patches, each a crop turned
by 0/90/180/270 deg and mirrored at random, pasted at random places with a soft round mask and wrap-around, so the tile
repeats without seams. Writes floor_photo_albedo.png (sRGB), floor_photo_rough.png (roughness from the pattern: scuffs
rougher, smoothed), crops_used.png (the cleaned crops) and floor_texture.json (median colour, crops, tile size).
The colour is the camera's (auto exposure and white balance, no grey card): an estimate, not a measured albedo.
"""
import argparse
import json
import os

import cv2
import numpy as np


def clean(img, size):
    """Divide out everything wider than ~size/8 (light falloff and the lights' soft reflections, 100-200 px blobs),
    then fill what is still > 6 % over the median (the reflections' cores) from around it."""
    out = np.empty_like(img)
    for c in range(3):
        low = cv2.GaussianBlur(img[..., c], (0, 0), size / 16)
        out[..., c] = img[..., c] / np.maximum(low, 1e-3)
    lum = out.mean(2)
    mask = (lum > 1.06).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    u8 = (np.clip(out * 0.5, 0, 1) * 255).astype(np.uint8)
    filled = cv2.inpaint(u8, mask * 255, 7, cv2.INPAINT_TELEA).astype(float) / 255 / 0.5
    return filled, float(mask.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = json.load(open(a.crops))
    rng = np.random.default_rng(a.seed)
    crops, meds, info = [], [], []
    for c in spec["crops"]:
        x, y, w, h = c["box"]
        im = cv2.imread(os.path.join(a.frames, c["frame"]))[..., ::-1].astype(float) / 255
        cr = im[y:y + h, x:x + w]
        cr = cv2.resize(cr, (512, 512), interpolation=cv2.INTER_AREA)
        meds.append(np.median(cr.reshape(-1, 3), axis=0))
        flat, frac = clean(cr, 512)
        crops.append(flat); info.append({**c, "light_reflection_share": round(frac, 3)})
    col = np.median(np.array(meds), axis=0)
    crops = [np.clip(f * col, 0, 1) for f in crops]
    N = a.size
    acc = np.zeros((N, N, 3)); wsum = np.zeros((N, N))
    yy, xx = np.mgrid[0:512, 0:512]
    r = np.hypot(xx - 255.5, yy - 255.5) / 256
    soft = np.clip((1 - r) / 0.35, 0, 1) ** 2
    for k in range(6 * len(crops) * (N // 1024) ** 2 + 8):
        p = crops[rng.integers(len(crops))]
        p = np.rot90(p, rng.integers(4))
        if rng.random() < 0.5:
            p = p[:, ::-1]
        oy, ox = rng.integers(N), rng.integers(N)
        ys = (np.arange(512) + oy) % N; xs = (np.arange(512) + ox) % N
        acc[np.ix_(ys, xs)] += p * soft[..., None]
        wsum[np.ix_(ys, xs)] += soft
    tile = acc / np.maximum(wsum, 1e-6)[..., None]
    holes = wsum < 1e-3
    if holes.any():
        tile[holes] = col
    tile = cv2.GaussianBlur(tile, (0, 0), 0.8)          # the crops' JPEG and sensor noise (sparkles in RTX)
    srgb = (np.clip(tile, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, "floor_photo_albedo.png"), srgb[..., ::-1])
    lum = tile.mean(2)
    dev = cv2.GaussianBlur(np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 8)), (0, 0), 3)
    rough = np.clip(0.60 + 3.0 * dev, 0.55, 0.85)      # smooth: a per-pixel roughness made RTX sparkle
    cv2.imwrite(os.path.join(a.out, "floor_photo_rough.png"), (rough * 255).astype(np.uint8))
    sheet = np.concatenate([np.concatenate(crops[i:i + 4] + [np.ones_like(crops[0])] * (4 - len(crops[i:i + 4])), 1)
                            for i in range(0, len(crops), 4)], 0)
    cv2.imwrite(os.path.join(a.out, "crops_used.png"), (cv2.resize(sheet, None, fx=0.5, fy=0.5) * 255).astype(np.uint8)[..., ::-1])
    json.dump({"median_colour_srgb": [round(float(v), 4) for v in col], "tile_m": spec.get("tile_m", 4.0), "size": N,
               "crops": info, "seed": a.seed}, open(os.path.join(a.out, "floor_texture.json"), "w"), indent=1)
    print("median colour (sRGB 0-1):", np.round(col, 3), "crops", len(crops))


if __name__ == "__main__":
    main()
