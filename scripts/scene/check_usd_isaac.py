"""Open a Blender-exported USD headless in Isaac Sim 6.2 and check units, axis, size, textures, materials.

    OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/racing-sim/bin/python scripts/scene/check_usd_isaac.py \
        --usd <file.usda> [--size 1 1 1] [--render out.png] [--json out.json]

Checks (each printed as [OK]/[FAIL]):
  1. stage metersPerUnit == 1.0           (opened directly with omni.usd)
  2. stage upAxis == "Z"
  3. world bounding box size == --size (tolerance 1 mm)
  4. every UsdUVTexture inputs:file is a relative path, resolves through the Kit asset resolver,
     and the resolved file exists
  5. every Mesh has a bound material (ComputeBoundMaterial) whose surface is a UsdPreviewSurface,
     and no MaterialX shader is present
  6. (optional --render) the USD is referenced into a fresh stage with a light and camera, one RTX frame
     is rendered; the texture is "seen" if 40x40 patches on the faces (--patches) are lit, not clipped,
     and their luminance std is at least 2x that of a control frame with the texture inputs disconnected
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--usd", required=True)
parser.add_argument("--size", type=float, nargs=3, default=None)
parser.add_argument("--render", default=None, help="PNG path for one rendered frame")
parser.add_argument("--json", default=None)
parser.add_argument("--dome", type=float, default=150.0, help="dome light intensity for --render")
parser.add_argument("--sun", type=float, default=500.0, help="distant light intensity for --render")
parser.add_argument("--patches", type=int, nargs="*", default=[380, 260, 265, 270],
                    help="pixel centres x y [x y ...] of 40x40 patches on textured faces for --render")
parser.add_argument("--no-textures", action="store_true",
                    help="the asset has no textures yet (flat materials): skip the texture checks, keep the rest")
parser.add_argument("--eye", type=float, nargs=3, default=[2.2, -2.2, 1.8], help="render camera position")
parser.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 0.5], help="render camera target")
parser.add_argument("--focal", type=float, default=18.0, help="render camera focal length (mm, 20.955 mm aperture)")
parser.add_argument("--sphere-light", type=float, nargs="*", default=[],
                    help="x y z intensity [x y z intensity ...]: sphere lights (r 0.5 m) for interiors")
args = parser.parse_args()
usd_path = os.path.abspath(args.usd)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 480})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

results = {"usd": usd_path, "checks": {}}


def report(name, ok, detail):
    results["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}", flush=True)


ctx = omni.usd.get_context()
ctx.open_stage(usd_path)
for _ in range(5):
    app.update()
stage = ctx.get_stage()
report("opened", stage is not None and stage.GetRootLayer().realPath == usd_path, stage.GetRootLayer().realPath)

mpu = UsdGeom.GetStageMetersPerUnit(stage)
report("metersPerUnit", abs(mpu - 1.0) < 1e-12, mpu)
up = UsdGeom.GetStageUpAxis(stage)
report("upAxis", up == UsdGeom.Tokens.z, up)

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
rng = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
size = list(rng.GetSize())
detail = {"min": list(rng.GetMin()), "max": list(rng.GetMax()), "size_m": size}
if args.size is not None:
    report("size", all(abs(a - b) < 1e-3 for a, b in zip(size, args.size)), detail)
else:
    report("size", True, detail)

tex = []
mtlx = []
for prim in stage.Traverse():
    sh = UsdShade.Shader(prim)
    if not sh:
        continue
    sid = sh.GetIdAttr().Get() or ""
    if "mtlx" in sid.lower() or "materialx" in sid.lower() or sid.startswith("ND_"):
        mtlx.append(str(prim.GetPath()))
    if sid == "UsdUVTexture":
        a = sh.GetInput("file").Get()
        tex.append({
            "prim": str(prim.GetPath()),
            "authored": a.path,
            "relative": not os.path.isabs(a.path),
            "resolved": a.resolvedPath,
            "exists": bool(a.resolvedPath) and os.path.exists(a.resolvedPath),
            "inside_usd_dir": bool(a.resolvedPath) and os.path.abspath(a.resolvedPath).startswith(os.path.dirname(usd_path) + os.sep),
        })
if args.no_textures:
    report("textures_none_expected", len(tex) == 0, [t["authored"] for t in tex])
else:
    report("textures_relative", len(tex) > 0 and all(t["relative"] for t in tex), [t["authored"] for t in tex])
    report("textures_resolved", len(tex) > 0 and all(t["exists"] and t["inside_usd_dir"] for t in tex),
           [t["resolved"] for t in tex])
n_guide = sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Imageable)
              and UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide)
results["guide_purpose_prims"] = n_guide
report("no_materialx", len(mtlx) == 0, mtlx)

meshes = []
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mat, rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    surf_id = None
    inputs = []
    if mat:
        src = mat.ComputeSurfaceSource()
        if src and src[0]:
            surf_id = src[0].GetIdAttr().Get()
            inputs = sorted(i.GetBaseName() for i in src[0].GetInputs() if i.HasConnectedSource())
    meshes.append({"mesh": str(prim.GetPath()), "material": str(mat.GetPath()) if mat else None,
                   "surface": surf_id, "textured_inputs": inputs})
report("material_bound", len(meshes) > 0 and all(m["surface"] == "UsdPreviewSurface" for m in meshes),
       meshes if len(meshes) <= 10 else {"n_meshes": len(meshes),
                                          "unbound_or_not_preview": [m["mesh"] for m in meshes if m["surface"] != "UsdPreviewSurface"][:20],
                                          "materials": sorted(set(str(m["material"]) for m in meshes))})

if args.render:
    # fresh stage, reference the asset, light + camera, render one RTX frame
    ctx.new_stage()
    for _ in range(3):
        app.update()
    st = ctx.get_stage()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")
    ref = st.DefinePrim("/World/asset", "Xform")
    ref.GetReferences().AddReference(usd_path)
    UsdLux.DomeLight.Define(st, "/World/dome").CreateIntensityAttr(args.dome)
    dl = UsdLux.DistantLight.Define(st, "/World/sun")
    dl.CreateIntensityAttr(args.sun)
    UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(45, 0, 30))
    for k, (lx, ly, lz, li) in enumerate(zip(*[iter(args.sphere_light)] * 4)):
        sl = UsdLux.SphereLight.Define(st, f"/World/lamp{k}")
        sl.CreateIntensityAttr(li)
        sl.CreateRadiusAttr(0.5)
        UsdGeom.Xformable(sl).AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))
    cam = UsdGeom.Camera.Define(st, "/World/cam")
    cam.CreateFocalLengthAttr(args.focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    eye, target = Gf.Vec3d(*args.eye), Gf.Vec3d(*args.target)
    m = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(m)
    for _ in range(10):
        app.update()
    import omni.replicator.core as rep

    rp = rep.create.render_product("/World/cam", (640, 480))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])
    from PIL import Image

    def grab(png):
        for _ in range(30):
            app.update()
        rep.orchestrator.step(rt_subframes=16)
        img = np.asarray(annot.get_data())[..., :3]
        Image.fromarray(img.astype(np.uint8)).save(png)
        lum = img.astype(np.float32).mean(axis=2)
        ps = []
        for cx, cy in zip(args.patches[0::2], args.patches[1::2]):
            p = lum[cy - 20: cy + 20, cx - 20: cx + 20]
            ps.append({"centre_xy": [cx, cy], "mean": float(p.mean()), "std": float(p.std()),
                       "saturated_frac": float((p >= 254).mean())})
        return ps

    tex_stats = grab(args.render)
    if args.no_textures:
        img = np.asarray(Image.open(args.render)).astype(np.float32).mean(axis=2)
        detail = {"png": args.render, "mean": float(img.mean()), "nonblack_frac": float((img > 5).mean()),
                  "saturated_frac": float((img >= 254).mean())}
        report("render_nonblank", img.mean() > 5 and (img > 5).mean() > 0.5, detail)
    else:
        # control: same scene with every texture input of every UsdPreviewSurface disconnected (flat colour)
        for prim in st.Traverse():
            sh = UsdShade.Shader(prim)
            if sh and sh.GetIdAttr().Get() == "UsdPreviewSurface":
                for inp in sh.GetInputs():
                    if inp.HasConnectedSource():
                        inp.GetAttr().SetConnections([])  # explicit empty list overrides the referenced one
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.43, 0.40))
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        flat_png = os.path.splitext(args.render)[0] + "_flat_control.png"
        flat_stats = grab(flat_png)
        detail = {"png": args.render, "flat_control_png": flat_png, "textured": tex_stats, "flat": flat_stats}
        # textured = every face patch lit, not clipped, and its std at least 2x the flat-colour control's
        tex_ok = all(5 < t["mean"] < 245 and t["saturated_frac"] < 0.01 and t["std"] > 2.0 * max(f["std"], 0.1)
                     for t, f in zip(tex_stats, flat_stats))
        report("render_textured", tex_ok, detail)

ok = all(c["ok"] for c in results["checks"].values())
results["all_ok"] = ok
print("ALL_OK" if ok else "SOME_FAILED", flush=True)
if args.json:
    with open(args.json, "w") as f:
        json.dump(results, f, indent=1, default=str)
sys.stdout.flush()
os._exit(0 if ok else 1)  # closing Kit can hang; end the process directly
