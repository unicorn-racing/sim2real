"""Isaac Sim 6.2 RTX renders of a hall USD from video camera poses (pinhole K, OpenCV pose in F), linear HDR out.

    OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/racing-sim/bin/python scripts/video/render_isaac_cameras.py \
        --usd <hall.usda> --cameras <cameras_F.json> --names <names.txt> --out <dir> \
        [--size 360 640] [--params <lookdev.json>] [--subframes 16]

Every look change is made on the stage *before* the first frame is rendered (the 2026-11-23 video-pipeline test
crashed the RTX device when a texture input was disconnected after a render).

``--params`` (json, all optional):
- ``mode``: ``lit`` (default; the USD's materials and lights) or ``emissive`` (every material that has a baked
  ``*_baked_albedo`` texture shows it as emission and has no diffuse; all lights off: the camera sees the baked
  radiance itself, no relighting);
- ``light_scale``: {prim-name prefix: factor} on the UsdLux intensities (e.g. ``{"downlight": 1.5, "cove": 0.7}``);
- ``lens_emission``: emissive intensity (linear) of the ``light_lens`` material (visible lamp lenses / cove strips);
- ``roughness``: {material group: value} overrides the roughness map with a constant (e.g. ``{"floor_glossy": 0.15}``);
- ``specular``: {material group: value} sets ``useSpecularWorkflow``=0 metallic 0 and the ``ior``-like reflectance
  through ``specularColor`` is not used; kept for the record only;
- ``dome``: intensity of a uniform white dome light (ambient fill; 0 = none);
- ``bounce``: intensity of an upward rect light over the whole floor at ``bounce_z`` (floor-bounce stand-in),
  ``bounce_color``.
Output per name: ``<out>/<stem>.npy`` (float16 linear HdrColor, H x W x 3) and ``<out>/<stem>.png`` (sRGB preview,
clipped, exposure ``--preview-gain``), ``<out>/render_info.json`` (params, K scaling, times).
Camera: USD camera with apertures from K (pixel pitch 0.01 mm), principal point offset applied; pose
T_F_cam (OpenCV, x right, y down, z forward) -> USD camera (x right, y up, looking -z).
"""
import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--usd", required=True)
parser.add_argument("--cameras", required=True)
parser.add_argument("--names", default=None, help="text file: one image name (cameras_F 'name') per line")
parser.add_argument("--out", required=True)
parser.add_argument("--size", type=int, nargs=2, default=[360, 640], help="W H of the render")
parser.add_argument("--params", default=None)
parser.add_argument("--subframes", type=int, default=16)
parser.add_argument("--preview-gain", type=float, default=1.0)
parser.add_argument("--path-tracing", action="store_true")
parser.add_argument("--spp", type=int, default=64, help="path tracing samples per pixel")
parser.add_argument("--gi", action="store_true", help="RTX real-time: indirect diffuse lighting on (/rtx/indirectDiffuse/enabled)")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
P = json.load(open(args.params)) if args.params else {}
cams = json.load(open(args.cameras))["cameras"]
if args.names:
    want = [l.strip() for l in open(args.names) if l.strip()]
    byname = {c["name"]: c for c in cams}
    cams = [byname[n] for n in want if n in byname]
W, H = args.size

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

t0 = time.time()
if args.path_tracing:
    carb.settings.get_settings().set("/rtx/rendermode", "PathTracing")
    carb.settings.get_settings().set("/rtx/pathtracing/spp", args.spp)
    carb.settings.get_settings().set("/rtx/pathtracing/totalSpp", args.spp)
if args.gi:
    carb.settings.get_settings().set("/rtx/indirectDiffuse/enabled", True)
ctx = omni.usd.get_context()
ctx.new_stage()
for _ in range(3):
    app.update()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World")
st.DefinePrim("/World/asset", "Xform").GetReferences().AddReference(os.path.abspath(args.usd))
for _ in range(5):
    app.update()

mode = P.get("mode", "lit")
info = {"usd": os.path.abspath(args.usd), "params": P, "mode": mode, "path_tracing": args.path_tracing, "gi": args.gi, "n": len(cams), "size": [W, H],
        "edits": {"emissive": 0, "roughness": 0, "lights_scaled": 0, "lights_off": 0, "lens": 0}}


def group_of_material(path):
    nm = path.name
    return nm[:-len("_baked")] if nm.endswith("_baked") else nm


for prim in st.Traverse():
    if prim.IsA(UsdShade.Material):
        g = group_of_material(prim.GetPath())
        for ch in Usd.PrimRange(prim):
            sh = UsdShade.Shader(ch)
            if not sh or sh.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            dif = sh.GetInput("diffuseColor")
            src = dif.GetConnectedSource() if dif else None
            tex_out = None
            if src and src[0]:
                tsh = UsdShade.Shader(src[0].GetPrim())
                f = tsh.GetInput("file").Get() if tsh and tsh.GetInput("file") else None
                if f is not None and "_baked_albedo" in str(f.path):
                    tex_out = src[0].GetOutput(src[1])
            if mode == "emissive" and tex_out is not None:
                em = sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
                em.ConnectToSource(tex_out)
                dif.DisconnectSource()
                dif.Set(Gf.Vec3f(0, 0, 0))
                sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
                sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
                info["edits"]["emissive"] += 1
            if g in P.get("roughness", {}):
                r = sh.GetInput("roughness")
                if r:
                    r.DisconnectSource()
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(P["roughness"][g]))
                info["edits"]["roughness"] += 1
            if g == "light_lens":
                e = float(P.get("lens_emission", 0.0 if mode == "emissive" else 20.0))
                sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(e, e, e * 0.97))
                info["edits"]["lens"] += 1
    if prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase):
        la = UsdLux.LightAPI(prim)
        if mode == "emissive":
            prim.SetActive(False)
            info["edits"]["lights_off"] += 1
            continue
        for pre, fac in P.get("light_scale", {}).items():
            if prim.GetName().startswith(pre):
                la.GetIntensityAttr().Set(float(la.GetIntensityAttr().Get()) * float(fac))
                info["edits"]["lights_scaled"] += 1
if P.get("bounce", 0) > 0:
    # floor bounce fill (RTX real-time has little indirect light here): one large rect light just above the floor,
    # facing up, tinted like the floor. A lighting-artist stand-in for the light the glossy floor sends to the ceiling.
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(st.GetPrimAtPath("/World/asset"))
    rng_ = bb.ComputeAlignedRange()
    lo, hi = rng_.GetMin(), rng_.GetMax()
    bl = UsdLux.RectLight.Define(st, "/World/floor_bounce")
    bl.CreateWidthAttr(float(hi[0] - lo[0]) * 0.9)
    bl.CreateHeightAttr(float(hi[1] - lo[1]) * 0.9)
    bl.CreateIntensityAttr(float(P["bounce"]))
    bl.CreateColorAttr(Gf.Vec3f(*P.get("bounce_color", [1.0, 0.82, 0.62])))
    xf = UsdGeom.Xformable(bl)
    xf.AddTranslateOp().Set(Gf.Vec3d(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), float(P.get("bounce_z", 0.05))))
    xf.AddRotateXOp().Set(180.0)
    info["edits"]["bounce"] = float(P["bounce"])
if P.get("dome", 0) > 0:
    d = UsdLux.DomeLight.Define(st, "/World/fill_dome")
    d.CreateIntensityAttr(float(P["dome"]))
print("EDITS", json.dumps(info["edits"]), flush=True)

pitch = 0.01   # mm per pixel of the render
cam = UsdGeom.Camera.Define(st, "/World/cam")
cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 1000.0))
cam.CreateHorizontalApertureAttr(W * pitch)
cam.CreateVerticalApertureAttr(H * pitch)
xop = UsdGeom.Xformable(cam).AddTransformOp()
for _ in range(10):
    app.update()
rp = rep.create.render_product("/World/cam", (W, H))
annot = rep.AnnotatorRegistry.get_annotator("HdrColor")
annot.attach([rp])
flip = np.diag([1.0, -1.0, -1.0])
times = []
for k, c in enumerate(cams):
    K = np.array(c["K"], float)
    sx, sy = W / c["width"], H / c["height"]
    fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
    cam.GetFocalLengthAttr().Set(float(0.5 * (fx + fy) * pitch))
    cam.CreateHorizontalApertureOffsetAttr(float((W / 2 - cx) * pitch))
    cam.CreateVerticalApertureOffsetAttr(float((cy - H / 2) * pitch))
    T = np.array(c["T_F_cam"], float)
    Rm = T[:3, :3] @ flip
    M = np.eye(4)
    M[:3, :3] = Rm.T
    M[3, :3] = T[:3, 3]
    xop.Set(Gf.Matrix4d(M.tolist()))
    t1 = time.time()
    for _ in range(4):
        app.update()
    rep.orchestrator.step(rt_subframes=args.subframes)
    img = np.asarray(annot.get_data(), np.float32)[..., :3]
    stem = os.path.splitext(os.path.basename(c["name"]))[0]
    np.save(os.path.join(args.out, stem + ".npy"), img.astype(np.float16))
    lin = np.clip(img * args.preview_gain, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    Image.fromarray((srgb * 255 + 0.5).astype(np.uint8)).save(os.path.join(args.out, stem + ".png"))
    times.append(time.time() - t1)
    print("RENDERED", stem, "mean", float(img.mean()), f"{times[-1]:.2f} s", flush=True)
annot.detach()
rp.destroy()
info.update({"seconds_total": time.time() - t0, "seconds_per_view": float(np.mean(times)) if times else None,
             "names": [c["name"] for c in cams]})
json.dump(info, open(os.path.join(args.out, "render_info.json"), "w"), indent=1)
print("DONE", len(cams), flush=True)
sys.stdout.flush()
os._exit(0)
