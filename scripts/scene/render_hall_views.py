"""Isaac Sim 6.2 RTX stills of hall USDs from the same viewpoints at car height, side by side.

    OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/racing-sim/bin/python scripts/scene/render_hall_views.py \
        --usd v0=<room_v0.usda> v1-flat=<hall_v1_flat.usda> v1-as-mapped=<hall_v1_mapped.usda> \
        --layout <hall_v1_layout.json> --out <dir> [--grid <grid.png>] [--grid-width 1400]

Viewpoints are given in the room frame (a, b) of the layout (``--views a b z ta tb tz ...``; default three views
at 0.3 m). Every asset is referenced into a fresh stage; an asset without lights of its own gets the placeholder
lamp rig of the first asset that has one (so v0 and v1 are lit the same way). One RTX frame per view
(16 subframes), saved as ``<out>/<name>_view<k>.png``; ``--grid`` writes one PNG with a column per asset and a
row per view, labelled.
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--usd", nargs="+", required=True, help="name=path ...")
parser.add_argument("--layout", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--grid", default="")
parser.add_argument("--grid-width", type=int, default=1400)
parser.add_argument("--size", type=int, nargs=2, default=[640, 420])
parser.add_argument("--focal", type=float, default=11.0)
parser.add_argument("--views", type=float, nargs="*",
                    default=[3.0, -2.0, 0.3, 14.0, 15.0, 0.9,
                             6.0, 6.0, 0.3, 18.0, 4.0, 1.1,
                             14.0, 13.0, 0.3, 6.0, -6.0, 0.9])
parser.add_argument("--labels", nargs="*", default=["view 1: SW -> NE", "view 2: centre -> east curtain",
                                                    "view 3: NE -> south wall"])
args = parser.parse_args()
assets = [tuple(s.split("=", 1)) for s in args.usd]
L = json.load(open(args.layout))
os.makedirs(args.out, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.size[0], "height": args.size[1]})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402

e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])


def F(a, b, z):
    p = a * e1 + b * e2
    return Gf.Vec3d(float(p[0]), float(p[1]), float(z))


def lights_of(path):
    st = Usd.Stage.Open(path)
    out = []
    for p in st.Traverse():
        if p.IsA(UsdLux.SphereLight):
            sl = UsdLux.SphereLight(p)
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            out.append((m.ExtractTranslation(), sl.GetIntensityAttr().Get(), sl.GetRadiusAttr().Get(),
                        sl.GetColorAttr().Get()))
    return out


rig = next((lights_of(p) for _, p in assets if lights_of(p)), [])
views = [args.views[i:i + 6] for i in range(0, len(args.views), 6)]
ctx = omni.usd.get_context()
images = {}
for name, path in assets:
    ctx.new_stage()
    for _ in range(3):
        app.update()
    st = ctx.get_stage()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")
    st.DefinePrim("/World/asset", "Xform").GetReferences().AddReference(os.path.abspath(path))
    own = lights_of(path)
    if not own:
        for k, (pos, inten, rad, col) in enumerate(rig):
            sl = UsdLux.SphereLight.Define(st, f"/World/rig_{k:02d}")
            sl.CreateIntensityAttr(inten)
            sl.CreateRadiusAttr(rad)
            sl.CreateColorAttr(col)
            UsdGeom.Xformable(sl).AddTranslateOp().Set(Gf.Vec3d(pos))
    cam = UsdGeom.Camera.Define(st, "/World/cam")
    cam.CreateFocalLengthAttr(args.focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    xop = UsdGeom.Xformable(cam).AddTransformOp()
    for _ in range(10):
        app.update()
    rp = rep.create.render_product("/World/cam", tuple(args.size))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])
    for k, v in enumerate(views):
        eye, tgt = F(*v[:3]), F(*v[3:])
        xop.Set(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0, 0, 1)).GetInverse())
        for _ in range(20):
            app.update()
        rep.orchestrator.step(rt_subframes=16)
        img = np.asarray(annot.get_data())[..., :3].astype(np.uint8)
        png = os.path.join(args.out, f"{name}_view{k + 1}.png")
        Image.fromarray(img).save(png)
        images[(name, k)] = png
        print("RENDERED", png, "mean", float(img.mean()), flush=True)
    annot.detach()
    rp.destroy()

if args.grid:
    ncol, nrow = len(assets), len(views)
    tw = args.grid_width // ncol
    th = int(round(tw * args.size[1] / args.size[0]))
    head, side = 26, 0
    G = Image.new("RGB", (tw * ncol, head + th * nrow), (255, 255, 255))
    d = ImageDraw.Draw(G)
    for c, (name, _) in enumerate(assets):
        d.text((c * tw + 6, 6), name, fill=(0, 0, 0))
        for r in range(nrow):
            im = Image.open(images[(name, r)]).resize((tw, th), Image.LANCZOS)
            G.paste(im, (c * tw, head + r * th))
            if c == 0 and r < len(args.labels):
                d.text((6, head + r * th + 4), args.labels[r], fill=(255, 255, 0))
    G.save(args.grid, optimize=True)
    print("GRID", args.grid, G.size, os.path.getsize(args.grid), flush=True)
sys.stdout.flush()
os._exit(0)
