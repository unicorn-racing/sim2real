"""Tileable PBR textures for the hall from video frames: rectified crops -> de-lit albedo, roughness, normal.

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/scene/hall_textures_from_frames.py \
        --spec scripts/scene/hall_v2_texture_crops.json --frames <work>/frames/hall --out <tex dir> \
        [--cameras <align>/cameras_F.json] [--sheet <png>]

Image-based ("artist") path of hall v2, no SfM needed for the walls: every crop in ``--spec`` is a planar patch
of one surface in one frame.
- ``"quad"``: four pixel corners (TL, TR, BR, BL, full-resolution frame) of a rectangle of known size
  ``size_m`` (from the lidar or a known object, e.g. the 2.1 x 1.15 m door) -> perspective-rectified (cv2).
- ``"plane"``: the frame's camera pose (``cameras_F.json`` of the COLMAP alignment; only its attitude and height
  above the plane matter) and a horizontal plane ``z`` (floor 0, ceiling); a square ``size_m`` on the plane
  centred where pixel ``centre_px`` looks is resampled from the undistorted frame. Used for floor and ceiling.
De-lighting: the slowly varying part of the luminance (Gaussian, ``delight_sigma_m``) is divided out (shading,
lamp fall-off, exposure); saturated specular highlights (luminance above ``clip_highlights`` x median) are
replaced by the local median first. The mean colour is set to ``albedo_srgb`` when given (else the crop's own
mean after de-lighting, scaled by the global ``albedo_scale`` that maps the photo's white panel to ``white_albedo``).
``albedo_lin`` (per-channel mean, linear) is used because the phone's white balance and exposure change from frame
to frame and no grey card was in the video: the targets are judged from in-frame ratios against the white panels
(estimates; see the README).
Tiling (``tile``: ``xy``, ``x`` or ``none``): the crop is blended with its half-period shifted copy under a
smooth window (seams move to the copy's centre, so opposite edges match). Roughness: ``roughness`` +
``roughness_var`` x the normalised fine detail. Normal: height = high-passed luminance x ``normal_strength``.
Outputs ``<out>/<name>_{albedo,roughness,normal}.png`` and ``textures.json`` (provenance per texture).
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy import ndimage


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def rectify_quad(img, q, size_m, ppm):
    w, h = int(round(size_m[0] * ppm)), int(round(size_m[1] * ppm))
    M = cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_AREA if ppm < 300 else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)


def rectify_plane(img, cam, z, centre_px, size_m, ppm):
    K = np.array(cam["K"])
    T = np.array(cam["T_F_cam"])
    sx = img.shape[1] / cam["width"]
    sy = img.shape[0] / cam["height"]
    d = np.array([(centre_px[0] / sx - K[0, 2]) / K[0, 0], (centre_px[1] / sy - K[1, 2]) / K[1, 1], 1.0])
    dw = T[:3, :3] @ d
    o = T[:3, 3]
    t = (z - o[2]) / dw[2]
    c = o + t * dw
    fwd = T[:3, :3] @ np.array([0, 0, 1.0])
    ex = np.array([fwd[0], fwd[1], 0.0])
    ex /= np.linalg.norm(ex)
    ey = np.array([-ex[1], ex[0], 0.0])
    n = int(round(size_m * ppm))
    g = (np.arange(n) + 0.5) / ppm - size_m / 2
    X = c + g[None, :, None] * ey + (-g[:, None, None]) * ex          # rows: away -> near
    Xc = (X - o) @ T[:3, :3]
    u = (K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2]) * sx
    v = (K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]) * sy
    return cv2.remap(img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), \
        {"centre_F": c.tolist(), "distance_m": float(t), "ground_px_per_m_at_centre": float(K[0, 0] * sx / max(t, 1e-6))}


def grain_angle(L):
    """Dominant stripe direction (deg, image x axis = 0, counter-clockwise) from the structure tensor."""
    gx = ndimage.sobel(L, 1)
    gy = ndimage.sobel(L, 0)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    th = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))        # gradient direction
    return th + 90.0                                               # stripes run across the gradient


def align_grain(x, target):
    """Rotate so the stripes run ``vertical`` or ``horizontal``; keep the largest inner rectangle."""
    L = lum(x)
    ang = grain_angle(L)
    want = 90.0 if target == "vertical" else 0.0
    rot = ((ang - want) + 90) % 180 - 90          # cv2 angle (counter-clockwise on screen): a -> a - rot
    h, w = L.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
    y = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    a = abs(np.radians(rot))
    cw = int((w * np.cos(a) - h * np.sin(a)) / np.cos(2 * a)) if np.cos(2 * a) > 0.2 else w // 2
    ch = int((h * np.cos(a) - w * np.sin(a)) / np.cos(2 * a)) if np.cos(2 * a) > 0.2 else h // 2
    cw, ch = max(16, min(w, cw)), max(16, min(h, ch))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return y[y0:y0 + ch, x0:x0 + cw], float(rot)


def make_tileable(x, axes):
    h, w = x.shape[:2]
    out = x.copy()
    if "x" in axes:
        s = np.roll(out, w // 2, axis=1)
        wx = np.sin(np.pi * (np.arange(w) + 0.5) / w) ** 2
        out = out * wx[None, :, None] + s * (1 - wx[None, :, None])
    if "y" in axes:
        s = np.roll(out, h // 2, axis=0)
        wy = np.sin(np.pi * (np.arange(h) + 0.5) / h) ** 2
        out = out * wy[:, None, None] + s * (1 - wy[:, None, None])
    return out


def build(c, img_lin, ppm, args, cams):
    if c["kind"] == "quad":
        r = rectify_quad(img_lin, c["quad_px"], c["size_m"], ppm)
        meta = {}
    else:
        r, meta = rectify_plane(img_lin, cams[c["frame_name"]], c["z"], c["centre_px"], c["size_m"], ppm)
    L = lum(r)
    if c.get("clip_highlights"):
        med = ndimage.median_filter(L, size=int(0.08 * ppm) | 1)
        hi = L > c["clip_highlights"] * np.median(L)
        r[hi] = r[hi] * (med[hi] / np.maximum(L[hi], 1e-6))[:, None]
        L = lum(r)
    sig = c.get("delight_sigma_m", 0.25) * ppm
    low = ndimage.gaussian_filter(L, sig, mode="reflect")
    det = r / np.maximum(low, 1e-4)[..., None] * np.mean(low)
    return det, meta, float(np.mean(lum(r)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--frames", required=True, help="folder with the extracted frames (hall_<n>.jpg)")
    ap.add_argument("--undist", default=None, help="folder of the undistorted frames (plane crops)")
    ap.add_argument("--cameras", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="")
    a = ap.parse_args()
    S = json.load(open(a.spec))
    os.makedirs(a.out, exist_ok=True)
    cams = {}
    if a.cameras:
        cams = {c["name"]: c for c in json.load(open(a.cameras))["cameras"]}
    prov = {"spec": os.path.abspath(a.spec), "white_albedo": S["white_albedo"], "textures": {}}
    # global photo -> albedo scale: the white wall panel of the reference crop
    out_imgs = {}
    raw_mean = {}
    for c in S["crops"]:
        if c["kind"] == "plane":
            p = cams[c["frame_name"]]["image"]
        else:
            p = os.path.join(a.frames, f"hall_{c['frame']:06d}.jpg")
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lin = srgb_to_lin(img).astype(np.float32)
        ppm = c.get("ppm", S.get("ppm", 256))
        det, meta, m_raw = build(c, lin, ppm, a, cams)
        raw_mean[c["name"]] = m_raw
        out_imgs[c["name"]] = (det, ppm, meta, p)
    ref = S.get("white_reference")
    scale = S["white_albedo"] / np.mean(lum(out_imgs[ref][0])) if ref else 1.0
    prov["albedo_scale_from_white_reference"] = float(scale)
    tiles = []
    for c in S["crops"]:
        det, ppm, meta, src = out_imgs[c["name"]]
        if c.get("align"):
            det, rot = align_grain(det, c["align"])
            meta = dict(meta, grain_rotation_deg=rot, grain_angle_after_deg=grain_angle(lum(det)))
        alb = det * scale * c.get("albedo_gain", 1.0)
        if "albedo_srgb" in c or "albedo_lin" in c:
            tgt = np.array(c["albedo_lin"], np.float32) if "albedo_lin" in c else srgb_to_lin(np.array(c["albedo_srgb"], np.float32))
            mu = alb.reshape(-1, 3).mean(0)
            if c.get("keep_chroma"):                 # keep the crop's colour, set only the luminance
                alb = alb / max(lum(mu), 1e-4) * lum(tgt)
            else:                                    # per-channel: the crop's white balance cast goes
                alb = alb / np.maximum(mu, 1e-4) * tgt
        if c.get("flat"):                             # painted panels: the colour + only the finest detail
            Lf = lum(alb)
            hpf = Lf / np.maximum(ndimage.gaussian_filter(Lf, 2), 1e-4)
            alb = alb.reshape(-1, 3).mean(0)[None, None, :] * np.clip(hpf, 0.95, 1.05)[..., None]
        alb = make_tileable(alb, c.get("tile", "xy")) if c.get("tile", "xy") != "none" else alb
        alb = np.clip(alb, 0.005, 0.95)
        L = lum(alb)
        hp = L - ndimage.gaussian_filter(L, max(1.0, 0.02 * ppm), mode="wrap")
        hpn = hp / (np.std(hp) + 1e-6)
        rough = np.clip(c.get("roughness", 0.5) + c.get("roughness_var", 0.05) * hpn, 0.03, 1.0)
        h = ndimage.gaussian_filter(L, 1.0, mode="wrap") * c.get("normal_strength", 1.0) / max(np.mean(L), 1e-4)
        gy, gx = np.gradient(h)
        nrm = np.stack([-gx, gy, np.ones_like(h)], -1)          # OpenGL style (+y up), as Blender
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        name = c["name"]
        cv2.imwrite(os.path.join(a.out, f"{name}_albedo.png"), cv2.cvtColor((lin_to_srgb(alb) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(a.out, f"{name}_roughness.png"), (rough * 255 + 0.5).astype(np.uint8))
        cv2.imwrite(os.path.join(a.out, f"{name}_normal.png"), cv2.cvtColor(((nrm * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        prov["textures"][name] = {"source_frame": os.path.basename(src), "kind": c["kind"], "size_m": c["size_m"],
                                  "px_per_m": ppm, "pixels": list(alb.shape[1::-1]), "tile": c.get("tile", "xy"),
                                  "albedo_mean_srgb": lin_to_srgb(alb.reshape(-1, 3).mean(0)).round(3).tolist(),
                                  "albedo_mean_lin": alb.reshape(-1, 3).mean(0).round(4).tolist(),
                                  "roughness_mean": float(rough.mean()), "note": c.get("note", ""), **meta}
        tiles.append((name, lin_to_srgb(alb)))
        print(name, alb.shape, "albedo sRGB", prov["textures"][name]["albedo_mean_srgb"], flush=True)
    json.dump(prov, open(os.path.join(a.out, "textures.json"), "w"), indent=1)
    if a.sheet:
        th = 300
        ims = []
        for name, im in tiles:
            w = max(40, int(im.shape[1] * th / im.shape[0]))
            t = cv2.resize((im * 255).astype(np.uint8), (min(w, 600), th))
            t = np.concatenate([t, t], 1) if w < 300 else t          # show the wrap
            cv2.putText(t, name, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            ims.append(t)
        cv2.imwrite(a.sheet, cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
