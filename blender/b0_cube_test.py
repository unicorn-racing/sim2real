"""B0 export test: a 1 m cube with one baked texture set, exported as USD with UsdPreviewSurface.

Run headless (Blender pinned in blender/VERSION):
    ~/opt/blender-5.2.4/blender -b --factory-startup -P blender/b0_cube_test.py -- <out_dir>

Steps
1. Make a 1 m cube (edge 1.0 m, scene unit metre, scale 1), bottom face on z = 0.
2. UV-unwrap it (Smart UV Project, one island per face).
3. Give it a procedural material (noise albedo, noise roughness, bump) as the "source".
4. Bake with Cycles (CPU) to image files: albedo (DIFFUSE colour only), roughness, normal (tangent),
   AO. 512 px each, written next to the USD in textures/.
5. Replace the material with a plain image-texture material (Principled BSDF fed by the baked images).
6. Export USD: UsdPreviewSurface only (no MaterialX), Z up (no orientation conversion),
   metersPerUnit 1, relative texture paths, textures kept where they are (KEEP).
7. Post-process with Blender's bundled pxr: add the baked AO as UsdPreviewSurface.occlusion
   (Blender's exporter has no AO input because Principled BSDF has none).
"""

import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_dir = os.path.abspath(argv[0] if argv else "./b0_cube_out")
tex_dir = os.path.join(out_dir, "textures")
os.makedirs(tex_dir, exist_ok=True)
RES = 512

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
cube = bpy.context.active_object
cube.name = "cube_1m"
cube.data.name = "cube_1m_mesh"

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
bpy.ops.object.mode_set(mode="OBJECT")

# ---------------------------------------------------------------- procedural source material
src = bpy.data.materials.new("src_procedural")
src.use_nodes = True
nt = src.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 6.0
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.35, 0.33, 0.30, 1.0)  # concrete-ish grey
ramp.color_ramp.elements[1].color = (0.60, 0.55, 0.48, 1.0)
noise2 = nt.nodes.new("ShaderNodeTexNoise")
noise2.inputs["Scale"].default_value = 15.0
rmap = nt.nodes.new("ShaderNodeMapRange")
rmap.inputs["To Min"].default_value = 0.4
rmap.inputs["To Max"].default_value = 0.9
bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.4
nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(noise2.outputs["Fac"], rmap.inputs["Value"])
nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
nt.links.new(noise2.outputs["Fac"], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
cube.data.materials.append(src)


def new_image(name, non_color):
    img = bpy.data.images.new(name, RES, RES, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return img


def bake(kind, img, **kw):
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node
    bpy.context.view_layer.objects.active = cube
    cube.select_set(True)
    bpy.ops.object.bake(type=kind, margin=8, use_clear=True, **kw)
    path = os.path.join(tex_dir, f"{img.name}.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    nt.nodes.remove(node)
    return path


scene.render.bake.use_pass_direct = False
scene.render.bake.use_pass_indirect = False
scene.render.bake.use_pass_color = True
paths = {
    "albedo": bake("DIFFUSE", new_image("cube_albedo", False), pass_filter={"COLOR"}),
    "roughness": bake("ROUGHNESS", new_image("cube_roughness", True)),
    "normal": bake("NORMAL", new_image("cube_normal", True), normal_space="TANGENT"),
    "ao": bake("AO", new_image("cube_ao", True)),
}
print("BAKED", paths)

# ---------------------------------------------------------------- baked material
mat = bpy.data.materials.new("cube_baked")
mat.use_nodes = True
mt = mat.node_tree
mt.nodes.clear()
mout = mt.nodes.new("ShaderNodeOutputMaterial")
mb = mt.nodes.new("ShaderNodeBsdfPrincipled")


def img_node(key, non_color):
    n = mt.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(paths[key])
    n.image.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return n


ta = img_node("albedo", False)
tr = img_node("roughness", True)
tn = img_node("normal", True)
nm = mt.nodes.new("ShaderNodeNormalMap")
mt.links.new(ta.outputs["Color"], mb.inputs["Base Color"])
mt.links.new(tr.outputs["Color"], mb.inputs["Roughness"])
mt.links.new(tn.outputs["Color"], nm.inputs["Color"])
mt.links.new(nm.outputs["Normal"], mb.inputs["Normal"])
mt.links.new(mb.outputs["BSDF"], mout.inputs["Surface"])
cube.data.materials.clear()
cube.data.materials.append(mat)

# ---------------------------------------------------------------- export
usd_path = os.path.join(out_dir, "cube_1m.usda")
bpy.ops.wm.usd_export(
    filepath=usd_path,
    export_materials=True,
    generate_preview_surface=True,
    generate_materialx_network=False,
    convert_orientation=False,          # Blender is Z-up already; keep it
    export_textures_mode="KEEP",        # textures already live in textures/ next to the USD
    relative_paths=True,
    convert_scene_units="METERS",
    export_lights=False,
    export_cameras=False,
    root_prim_path="/root",
)
print("EXPORTED", usd_path)

# ---------------------------------------------------------------- add AO as UsdPreviewSurface.occlusion
from pxr import Sdf, Usd, UsdShade  # noqa: E402  (bundled with Blender)

stage = Usd.Stage.Open(usd_path)
done = False
for prim in stage.Traverse():
    sh = UsdShade.Shader(prim)
    if not sh or sh.GetIdAttr().Get() != "UsdPreviewSurface":
        continue
    # find the st reader that the existing textures use
    st_src = None
    for p in prim.GetParent().GetChildren():
        s = UsdShade.Shader(p)
        if s and s.GetIdAttr().Get() == "UsdUVTexture":
            inp = s.GetInput("st")
            if inp and inp.HasConnectedSource():
                st_src = inp.GetConnectedSource()
                break
    ao = UsdShade.Shader.Define(stage, prim.GetParent().GetPath().AppendChild("cube_ao_tex"))
    ao.CreateIdAttr("UsdUVTexture")
    ao.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./textures/cube_ao.png")
    ao.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    if st_src is not None:
        ao.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_src[0], st_src[1])
    ao.CreateOutput("r", Sdf.ValueTypeNames.Float)
    sh.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(ao.ConnectableAPI(), "r")
    done = True
stage.GetRootLayer().Save()
print("AO_OCCLUSION_ADDED", done)
