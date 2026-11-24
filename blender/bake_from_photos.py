"""Bake registered photos / video frames onto the clean hall mesh (B6), in two Blender stages around a numpy step.

    B=~/opt/blender-5.2.4/blender
    # 1. unique-UV atlas per material group + texel positions (writes <bake>/texels/*.npz, <bake>/hall_bake_uv.blend)
    $B -b --factory-startup -P blender/bake_from_photos.py -- prepare <hall_v1_flat.blend> <bake> [--texel 0.02]
    # 2. project the frames (rsim env, open3d ray casting; writes <bake>/baked/<group>.png)
    rsim/bin/python scripts/video/project_texels.py --bake <bake> --cameras <align>/cameras_F.json
    # 3. materials with the baked albedo -> USD (UsdPreviewSurface, Z-up, m, textures next to the USD)
    $B -b --factory-startup -P blender/bake_from_photos.py -- apply <bake> [--name hall_v1_flat_baked] \
        [--baked baked] [--usd-dir usd]

Why the projection is not in Blender: per texel and per frame it needs a visibility test; open3d's ray caster
(``rsim`` env) does a 640x360 depth image in milliseconds, Blender's Python BVH would take hours for ~5 M
texels x 200 frames. Blender keeps what it is good at: UV atlases and the USD export (B0/B2 rules).

prepare: every visual mesh (children of ``visual``) gets a UV layer ``bake`` (Smart UV Project per material group,
one square atlas per group, ``--texel`` m per texel, ceiling ``--ceiling-texel``); texel centres -> F position and
face normal (``uv_atlas.rasterize``); all visual triangles -> ``texels/mesh_tris.npz`` for the ray caster.

apply: for each group with ``baked/<group>.png`` the Principled BSDF base colour becomes that image through the
``bake`` UV map; roughness and normal keep the placeholder tiling maps of hall v1 (UV ``st``; photos do not give
them). Export as in B2: ``generate_preview_surface``, no MaterialX, textures relative (``./textures``),
metres, Z-up; collision prims ``purpose guide`` + UsdPhysics triangle-mesh colliders. No lights are written:
the baked colour is what the camera saw under the hall's own lighting (radiance, not albedo; see
docs/video_pipeline.md); B7 decides the lighting.
"""

import json
import os
import shutil
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_atlas  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
stage = argv[0]


def opt(name, default, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def hide_collision():
    col = bpy.data.objects.get("collision")
    if col is not None:
        for c in col.children_recursive:
            c.hide_render = True


def prepare(blend, bake):
    texel = opt("--texel", 0.02, float)
    ceil_texel = opt("--ceiling-texel", 0.05, float)
    os.makedirs(os.path.join(bake, "texels"), exist_ok=True)
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=blend)
    hide_collision()
    objs = uv_atlas.visual_meshes()
    atlas = {"source_blend": blend, "texel_m": texel, "ceiling_texel_m": ceil_texel, "groups": {}}
    for g, members in uv_atlas.groups(objs).items():
        tx = ceil_texel if g == "ceiling_panel" else texel
        res, gi = uv_atlas.make_atlas(members, "bake", tx)
        pix, pos, nrm, obj = uv_atlas.rasterize(members, "bake", res)
        np.savez(os.path.join(bake, "texels", f"{g}.npz"), res=res, pix=pix, pos=pos, nrm=nrm, obj=obj,
                 objects=np.array([o.name for o in members]))
        gi.update({"texels": int(len(pix)), "objects": [o.name for o in members]})
        atlas["groups"][g] = gi
        print(f"atlas {g}: res {res}, texel {gi['texel_m'] * 100:.2f} cm, {len(pix)} texels", flush=True)
    # triangles of all visual meshes (world = F) for the ray caster
    V, T, off = [], [], 0
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        tv = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tv)
        V.append(co)
        T.append(tv.reshape(-1, 3) + off)
        off += len(co)
    np.savez(os.path.join(bake, "texels", "mesh_tris.npz"), vertices=np.concatenate(V), triangles=np.concatenate(T))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(bake, "hall_bake_uv.blend"))
    atlas["seconds"] = time.time() - t0
    json.dump(atlas, open(os.path.join(bake, "atlas.json"), "w"), indent=1)


def apply(bake):
    name = opt("--name", "hall_baked")
    baked = opt("--baked", "baked")
    usd_dir = os.path.join(bake, opt("--usd-dir", "usd"))
    tex_dir = os.path.join(usd_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(bake, "hall_bake_uv.blend"))
    objs = uv_atlas.visual_meshes()
    done = {}
    for g, members in uv_atlas.groups(objs).items():
        src = os.path.join(bake, baked, f"{g}.png")
        if not os.path.exists(src):
            continue
        dst = os.path.join(tex_dir, f"{g}_baked_albedo.png")
        shutil.copyfile(src, dst)
        old = members[0].data.materials[0]
        m = old.copy()
        m.name = f"{g}_baked"
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        for lk in list(bsdf.inputs["Base Color"].links):
            nt.nodes.remove(lk.from_node)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(dst)
        tex.image.colorspace_settings.name = "sRGB"
        tex.extension = "EXTEND"
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "bake"
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        # the tiling maps keep reading the metre UVs
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n is not tex and not n.inputs["Vector"].links:
                u = nt.nodes.new("ShaderNodeUVMap")
                u.uv_map = "st"
                nt.links.new(u.outputs["UV"], n.inputs["Vector"])
                if n.image is not None:
                    p = bpy.path.abspath(n.image.filepath)
                    q = os.path.join(tex_dir, os.path.basename(p))
                    if os.path.exists(p) and not os.path.exists(q):
                        shutil.copyfile(p, q)
                    n.image.filepath = q
        for o in members:
            o.data.materials.clear()
            o.data.materials.append(m)
            o.data.uv_layers.active = o.data.uv_layers["st"]
            o.data.uv_layers["st"].active_render = True
        done[g] = dst
    for o in list(bpy.data.objects):          # the hall .blend has no lights; keep it that way
        if o.type == "LIGHT":
            bpy.data.objects.remove(o)
    usd_path = os.path.join(usd_dir, name + ".usda")
    bpy.ops.wm.usd_export(filepath=usd_path, export_materials=True, generate_preview_surface=True,
                          generate_materialx_network=False, convert_orientation=False, export_textures_mode="KEEP",
                          relative_paths=True, convert_scene_units="METERS", export_lights=False,
                          export_cameras=False, root_prim_path="/root")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(usd_dir, name + ".blend"))
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    st = Usd.Stage.Open(usd_path)
    n_tex, varnames = 0, {}
    col = st.GetPrimAtPath("/root/collision")
    if col:
        for p in Usd.PrimRange(col):
            if p.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.guide)
            if p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(UsdPhysics.Tokens.none)
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
        sh = UsdShade.Shader(p)
        if not sh:
            continue
        sid = sh.GetIdAttr().Get()
        if sid == "UsdUVTexture":
            f = sh.GetInput("file").Get()
            baked = f is not None and "_baked_albedo" in str(f.path)
            wrap = "clamp" if baked else "repeat"
            sh.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
            sh.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
            n_tex += 1
        if sid == "UsdPrimvarReader_float2":
            v = sh.GetInput("varname").Get()
            varnames[str(v)] = varnames.get(str(v), 0) + 1
    root = st.GetPrimAtPath("/root")
    root.SetCustomDataByKey("racing_isaac_sim", {
        "status": "hall v1 with photo-baked base colour (scripts/video pipeline); roughness/normal placeholder tiles",
        "frame": "floor frame F of scene_spec", "baked_groups": sorted(done)})
    st.SetDefaultPrim(root)
    st.GetRootLayer().Save()
    info = {"usd": usd_path, "baked_groups": done, "uv_textures": n_tex, "primvar_readers": varnames}
    json.dump(info, open(os.path.join(usd_dir, "export_info.json"), "w"), indent=1)
    print("BAKE_EXPORT", json.dumps(info))


if stage == "prepare":
    prepare(os.path.abspath(argv[1]), os.path.abspath(argv[2]))
elif stage == "apply":
    apply(os.path.abspath(argv[1]))
else:
    raise SystemExit(f"unknown stage {stage}")
