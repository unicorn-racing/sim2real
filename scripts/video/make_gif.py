"""GIF: input video frames next to the baked hall seen from the estimated camera pose (CPU, open3d ray casting).

    rsim/bin/python scripts/video/make_gif.py --bake <bake> --baked baked_pcd --cameras <align>/cameras_F.json \
        --out <results>/gif_synthetic.gif [--clips car stand] [--n 50] [--width 320]

Each row is one clip: left the extracted (undistorted) frame, right the baked texture of the hall mesh ray-cast
from that frame's estimated pose in F (nearest texel to every hit point, i.e. the bake re-projected). If the
pose, the alignment and the bake agree, the two halves match.
"""

import argparse
import glob
import json
import os

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", required=True)
    ap.add_argument("--baked", default="baked")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", nargs="+", default=["car", "stand"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--colors", type=int, default=64)
    args = ap.parse_args()
    B = args.bake
    P, C = [], []
    for f in sorted(glob.glob(os.path.join(B, "texels", "*.npz"))):
        if f.endswith("mesh_tris.npz"):
            continue
        g = os.path.splitext(os.path.basename(f))[0]
        t = np.load(f)
        b = np.load(os.path.join(B, args.baked, f"{g}_texels.npz"))
        P.append(t["pos"])
        col = b["rgb_srgb"].astype(np.float32)
        col[~b["seen"]] = 0.25                      # unseen texels grey
        C.append(col)
    P, C = np.concatenate(P), np.concatenate(C)
    tree = cKDTree(P)
    m = np.load(os.path.join(B, "texels", "mesh_tris.npz"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(m["vertices"].astype(np.float32)), o3d.core.Tensor(m["triangles"].astype(np.uint32)))
    cams = json.load(open(args.cameras))["cameras"]
    rows = []
    for clip in args.clips:
        cc = [c for c in cams if c["name"].startswith(clip + "/")]
        sel = np.linspace(0, len(cc) - 1, min(args.n, len(cc))).round().astype(int)
        frames = []
        for i in sel:
            c = cc[i]
            K = np.array(c["K"])
            T = np.array(c["T_F_cam"])
            W, H = c["width"], c["height"]
            w = args.width
            h = int(round(H * w / W))
            s = w / W
            u, v = np.meshgrid((np.arange(w) + 0.5) / s, (np.arange(h) + 0.5) / s)
            d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            dw = d @ T[:3, :3].T
            o = np.broadcast_to(T[:3, 3], dw.shape)
            hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, dw], 1).astype(np.float32)))["t_hit"].numpy()
            ok = np.isfinite(hit)
            img = np.zeros((h * w, 3), np.float32)
            _, j = tree.query(o[ok] + dw[ok] * hit[ok, None])
            img[ok] = C[j]
            rend = Image.fromarray((img.reshape(h, w, 3) * 255).clip(0, 255).astype(np.uint8))
            src = Image.open(c["image"]).convert("RGB").resize((w, h), Image.BILINEAR)
            fr = Image.new("RGB", (2 * w, h))
            fr.paste(src, (0, 0))
            fr.paste(rend, (w, 0))
            dr = ImageDraw.Draw(fr)
            dr.text((4, 3), f"{clip}: video frame", fill=(255, 255, 255))
            dr.text((w + 4, 3), "bake, from estimated pose", fill=(255, 255, 255))
            frames.append(fr)
        rows.append(frames)
    n = min(len(r) for r in rows)
    out = []
    for k in range(n):
        im = Image.new("RGB", (rows[0][0].width, sum(r[0].height for r in rows)))
        y = 0
        for r in rows:
            im.paste(r[k], (0, y))
            y += r[k].height
        out.append(im.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT))
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(args.out, out[0].size, n, "frames", os.path.getsize(args.out), "bytes")


if __name__ == "__main__":
    main()
