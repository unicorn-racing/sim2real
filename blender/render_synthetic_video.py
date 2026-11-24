"""Synthetic phone video through hall v1 with known camera poses (ground truth for the video pipeline test).

    ~/opt/blender-5.2.4/blender -b --factory-startup -P blender/render_synthetic_video.py -- \
        <hall_v1_flat.blend> <gt_paths.json> <out_dir> [--samples 8] [--clips car,stand] [--texel 0.015]

The hall meshes get a unique-UV atlas per material group (``uv_atlas.make_atlas``, UV layer ``truth``) painted
with the procedural truth colour ``scripts/video/synth_texture.truth_rgb`` evaluated at every texel centre
(1.5 cm texels, ceiling 5 cm). Shading is emission only (no lights, no bounces) and the view transform is
"Standard", so a rendered pixel is the sRGB encoding of the truth colour: the baked texture can be scored
against the same field. Cameras follow ``gt_paths.json`` (``scripts/video/make_synthetic_paths.py``,
OpenCV convention, T_F_cam). Output: ``render/<clip>/%04d.png`` (frame k of the clip = file k+1),
``truth_textures/<group>.png``, ``render_info.json``. Collision prims are not rendered.
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "video"))
import synth_texture as stx  # noqa: E402
import uv_atlas  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
blend, paths_json, out_dir = (os.path.abspath(a) for a in argv[:3])


def opt(name, default, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


SAMPLES = opt("--samples", 8, int)
CLIPS = opt("--clips", "car,stand").split(",")
TEXEL = opt("--texel", 0.015, float)
MAXF = opt("--max-frames", 0, int)
os.makedirs(os.path.join(out_dir, "truth_textures"), exist_ok=True)
t0 = time.time()

bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
for o in list(bpy.data.objects):
    if o.type == "LIGHT":
        o.hide_render = True
col = bpy.data.objects.get("collision")
if col is not None:
    for c in col.children_recursive:
        c.hide_render = True

info = {"blend": blend, "texel_target_m": TEXEL, "groups": {}}
objs = uv_atlas.visual_meshes()
for g, members in uv_atlas.groups(objs).items():
    texel = uv_atlas.DEFAULT_TEXEL.get(g, TEXEL) if g == "ceiling_panel" else TEXEL
    res, gi = uv_atlas.make_atlas(members, "truth", texel)
    pix, pos, nrm, _ = uv_atlas.rasterize(members, "truth", res)
    rgb = np.zeros((res * res, 3), np.float32)
    rgb[pix] = stx.linear_to_srgb(stx.truth_rgb(pos))
    mask = np.zeros(res * res, bool)
    mask[pix] = True
    img, _ = uv_atlas.dilate_fill(rgb.reshape(res, res, 3), mask.reshape(res, res), iters=6)
    path = os.path.join(out_dir, "truth_textures", f"{g}.png")
    uv_atlas.save_rgb_png(path, img)
    gi.update({"texels": int(len(pix)), "png": path})
    info["groups"][g] = gi
    m = bpy.data.materials.new(f"truth_{g}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path)
    tex.image.colorspace_settings.name = "sRGB"
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "truth"
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    for o in members:
        o.data.materials.clear()
        o.data.materials.append(m)
    print(f"truth {g}: res {res}, texel {gi['texel_m'] * 100:.2f} cm, {len(pix)} texels", flush=True)
info["t_textures_s"] = time.time() - t0

# ------------------------------------------------------------------ render settings
G = json.load(open(paths_json))
W, H = G["width"], G["height"]
K = np.array(G["K"])
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev_type
        prefs.get_devices()
        if any(d.type == dev_type for d in prefs.devices):
            break
    except TypeError:
        continue
for d in prefs.devices:
    d.use = d.type != "CPU"
scene.cycles.device = "GPU"
info["device"] = prefs.compute_device_type
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False
scene.cycles.max_bounces = 0
scene.cycles.filter_width = 1.2
scene.render.use_persistent_data = True
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "8"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
if scene.world is None:
    scene.world = bpy.data.worlds.new("World")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)

cam_data = bpy.data.cameras.new("phone")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 36.0
cam_data.lens = K[0, 0] * 36.0 / W
cam_data.shift_x = -(K[0, 2] - W / 2) / W
cam_data.shift_y = (K[1, 2] - H / 2) / W
cam_data.clip_start, cam_data.clip_end = 0.02, 200.0
cam = bpy.data.objects.new("phone", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam.rotation_mode = "QUATERNION"
CV2BL = np.diag([1.0, -1.0, -1.0])
import mathutils  # noqa: E402

info["clips"] = {}
for clip in CLIPS:
    poses = [np.array(m) for m in G["paths"][clip]]
    if MAXF:
        poses = poses[:MAXF]
    cam.animation_data_clear()
    for k, T in enumerate(poses):
        Rb = T[:3, :3] @ CV2BL
        cam.location = mathutils.Vector(T[:3, 3].tolist())
        cam.rotation_quaternion = mathutils.Matrix(Rb.tolist()).to_quaternion()
        cam.keyframe_insert("location", frame=k + 1)
        cam.keyframe_insert("rotation_quaternion", frame=k + 1)
    for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
    scene.frame_start, scene.frame_end = 1, len(poses)
    odir = os.path.join(out_dir, "render", clip)
    os.makedirs(odir, exist_ok=True)
    scene.render.filepath = os.path.join(odir, "")
    t1 = time.time()
    bpy.ops.render.render(animation=True)
    info["clips"][clip] = {"frames": len(poses), "render_s": time.time() - t1}
    print(f"rendered {clip}: {len(poses)} frames in {time.time() - t1:.1f} s", flush=True)

info["total_s"] = time.time() - t0
json.dump(info, open(os.path.join(out_dir, "render_info.json"), "w"), indent=1)
print("RENDER_INFO", json.dumps(info))
