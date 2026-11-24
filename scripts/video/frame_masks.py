"""Masks of transient things in video frames (people and what they carry, chairs, desks) with a COCO Mask R-CNN.

    ~/miniforge3/envs/rsim-hallv2/bin/python scripts/video/frame_masks.py --frames <work>/frames \
        --out <work>/masks [--scale 0.5] [--score 0.5] [--dilate 15] [--device cpu|cuda]

Output, per image ``<frames>/<sub>/<img>.jpg``:
- ``<out>/colmap/<sub>/<img>.jpg.png``: COLMAP mask convention (0 = ignore, 255 = use; ``--ImageReader.mask_path``),
- ``<out>/transient/<sub>/<img>.png``: 255 = transient (the same mask, inverted), for the bake and the metrics,
- ``<out>/masks.json``: per image the masked share and the detected classes.
Model: torchvision ``maskrcnn_resnet50_fpn_v2`` (COCO weights, downloaded once to the torch cache). Classes kept:
person and things people carry or sit at (see ``KEEP``). Masks are dilated by ``--dilate`` px (full resolution)
so the motion-blurred edges of people go too. Things that are not COCO classes (the duct track on the floor)
are not found here; see ``occluder_masks`` in ``scripts/video/hall_v2_eval.py`` (photo depth in front of the mesh).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torchvision
from PIL import Image
from scipy import ndimage

KEEP = {1: "person", 25: "umbrella", 27: "backpack", 31: "handbag", 33: "suitcase", 44: "bottle", 47: "cup",
        62: "chair", 67: "dining table", 72: "tv", 73: "laptop", 74: "mouse", 76: "keyboard", 77: "cell phone",
        84: "book"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w).eval().to(args.device)
    files = sorted(glob.glob(os.path.join(args.frames, "*", "*.jpg")))
    rep = {"model": "maskrcnn_resnet50_fpn_v2 COCO_V1", "score": args.score, "dilate_px": args.dilate,
           "scale": args.scale, "images": {}}
    for k, f in enumerate(files):
        rel = os.path.relpath(f, args.frames)
        im = Image.open(f).convert("RGB")
        W, H = im.size
        small = im.resize((int(W * args.scale), int(H * args.scale)), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(small, np.float32) / 255.0).permute(2, 0, 1).to(args.device)
        with torch.no_grad():
            o = model([x])[0]
        m = np.zeros((small.height, small.width), bool)
        found = []
        for lab, sc, mk in zip(o["labels"].cpu().numpy(), o["scores"].cpu().numpy(), o["masks"].cpu().numpy()):
            if sc >= args.score and int(lab) in KEEP:
                m |= mk[0] > 0.5
                found.append([KEEP[int(lab)], round(float(sc), 3)])
        mm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
        if args.dilate and mm.any():
            mm = ndimage.binary_dilation(mm, iterations=args.dilate)
        for kind, arr in (("colmap", np.where(mm, 0, 255)), ("transient", np.where(mm, 255, 0))):
            name = rel + ".png" if kind == "colmap" else os.path.splitext(rel)[0] + ".png"
            p = os.path.join(args.out, kind, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.fromarray(arr.astype(np.uint8)).save(p)
        rep["images"][rel] = {"masked_share": round(float(mm.mean()), 4), "found": found}
        if k % 20 == 0:
            print(f"{k}/{len(files)} {rel}: {mm.mean():.3f} {found}", flush=True)
    sh = np.array([v["masked_share"] for v in rep["images"].values()])
    rep["summary"] = {"images": len(sh), "with_mask": int((sh > 0).sum()), "mean_share": float(sh.mean()),
                      "max_share": float(sh.max())}
    json.dump(rep, open(os.path.join(args.out, "masks.json"), "w"), indent=1)
    print("SUMMARY", rep["summary"])


if __name__ == "__main__":
    main()
