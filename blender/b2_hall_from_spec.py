"""B2 prototype: hall meshes from scene_spec.json (bpy only), exported to USD (UsdPreviewSurface, Z-up, m).

    ~/opt/blender-5.2.4/blender -b --factory-startup -P blender/b2_hall_from_spec.py -- \
        <scene_spec.json> <out_dir> [--max-z 7.5]

What it builds (all in the floor frame F of scene_spec, metres):
- visual/floor        : the floor outline polygon at z = 0, triangulated (concave-safe), UV = (x, y) in m
- visual/<Sxxx>_*     : one clean quad per wall-like surface (wall, wall_jog, wall_rough, wall_panel,
                        furniture_face, vertical_misc, slanted_misc) on its fitted plane, spanning the
                        surface's u range and v (height) range; a foot below 0.3 m is extended to z = 0.
                        UV = (u, v) in m along the plane.
- visual/<Sxxx>_ceil  : ceiling planes as their outline polygon, triangulated, UV = (x, y) in m.
- visual/<Oxxx>_*     : objects inside the room: boxes (z-aligned, yaw) and vertical cylinders, UV per face in m.
- collision/*         : separate simple meshes: a 0.2 m floor slab under the floor outline's bounding box,
                        a 0.1 m thick box behind every wall-like quad that reaches below 2 m, and a box for
                        every object that reaches below 2 m. USD purpose "guide" (not rendered), name *_col.
Materials: one flat placeholder per suggested material name (no textures yet; B3 adds lidar reflectance,
B6 the baked photo textures). Everything is flagged as a prototype in the USD customData.
"""

import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec_path, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
MAX_Z = float(argv[argv.index("--max-z") + 1]) if "--max-z" in argv else 7.5
os.makedirs(out_dir, exist_ok=True)
spec = json.load(open(spec_path))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0

COLOURS = {  # placeholder linear albedo per suggested material
    "floor_glossy": (0.30, 0.28, 0.25), "wall_painted": (0.70, 0.70, 0.68),
    "curtain_or_wall_relief": (0.35, 0.30, 0.28), "curtain_fabric_or_uneven_wall": (0.35, 0.30, 0.28),
    "ceiling_panel": (0.80, 0.80, 0.80), "furniture_generic": (0.45, 0.35, 0.25),
    "fixture_metal": (0.55, 0.55, 0.58), "panel_unknown (screen or board?)": (0.10, 0.10, 0.12),
    "unknown": (0.5, 0.5, 0.5), "collision": (1.0, 0.0, 1.0),
}
_mats = {}


def material(name):
    key = name.split(" ")[0]
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*COLOURS.get(name, COLOURS["unknown"]), 1.0)
    b.inputs["Roughness"].default_value = 0.2 if key == "floor_glossy" else 0.8
    _mats[key] = m
    return m


def empty(name, parent=None):
    o = bpy.data.objects.new(name, None)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


ROOT_VIS = empty("visual")
ROOT_COL = empty("collision")


def mesh_obj(name, verts, faces, uvs, mat, parent, triangulate=False):
    """verts: list of 3-tuples; faces: lists of vertex indices; uvs: per face, per corner (u, v) in metres."""
    me = bpy.data.meshes.new(name + "_mesh")
    me.from_pydata([tuple(v) for v in verts], [], [list(f) for f in faces])
    me.update()
    uvl = me.uv_layers.new(name="st")
    for poly, fuv in zip(me.polygons, uvs):
        for li, uv in zip(poly.loop_indices, fuv):
            uvl.data[li].uv = uv
    if triangulate:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="EAR_CLIP")
        bm.to_mesh(me)
        bm.free()
    me.materials.append(material(mat))
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


def frame_pt(fr, u, v):
    o, uu, vv = Vector(fr["origin"]), Vector(fr["u"]), Vector(fr["v"])
    return o + u * uu + v * vv


def box_geom(center, size, yaw):
    cx, cy, cz = center
    hx, hy, hz = (s / 2 for s in size)
    c, s = math.cos(yaw), math.sin(yaw)
    V = []
    for zz in (-hz, hz):
        for (x, y) in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            V.append((cx + c * x - s * y, cy + s * x + c * y, cz + zz))
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    L = [2 * hx, 2 * hy, 2 * hx, 2 * hy]
    UV = [[(0, 0), (0, 2 * hy), (2 * hx, 2 * hy), (2 * hx, 0)], [(0, 0), (2 * hx, 0), (2 * hx, 2 * hy), (0, 2 * hy)]]
    for k in range(4):
        UV.append([(0, 0), (L[k], 0), (L[k], 2 * hz), (0, 2 * hz)])
    return V, F, UV


stats = {"visual": 0, "collision": 0, "skipped": []}

# ---------------------------------------------------------------- floor
fl = spec["floor"]
poly = fl["polygon"][0]
mesh_obj("floor", [(p[0], p[1], 0.0) for p in poly], [list(range(len(poly)))], [[(p[0], p[1]) for p in poly]],
         fl["material"]["suggested"], ROOT_VIS, triangulate=True)
stats["visual"] += 1
xs, ys = [p[0] for p in poly], [p[1] for p in poly]
V, F, UV = box_geom(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, -0.1), (max(xs) - min(xs), max(ys) - min(ys), 0.2), 0.0)
mesh_obj("floor_col", V, F, UV, "collision", ROOT_COL)
stats["collision"] += 1

# ---------------------------------------------------------------- surfaces
QUAD_CLASSES = ("wall", "wall_jog", "wall_rough", "wall_panel", "furniture_face", "vertical_misc", "slanted_misc",
                "wall_jog_rough", "furniture_face_rough", "vertical_misc_rough", "slanted_misc_rough", "wall_panel_rough")
for s in spec["surfaces"]:
    cls = s["class"]
    if s["z_range_m"][0] > MAX_Z:
        continue
    if cls in QUAD_CLASSES:
        u0, u1, v0, v1 = s["uv_range"]
        if v0 < 0.3:
            v0 = 0.0  # the floor band (|h| < 0.12 m) was removed from the fit; the surface reaches the floor
        fr = s["frame"]
        V = [frame_pt(fr, u0, v0), frame_pt(fr, u1, v0), frame_pt(fr, u1, v1), frame_pt(fr, u0, v1)]
        UV = [[(0.0, v0), (u1 - u0, v0), (u1 - u0, v1), (0.0, v1)]]
        mesh_obj(f"{s['id']}_{cls}", V, [(0, 1, 2, 3)], UV, s["material"]["suggested"], ROOT_VIS)
        stats["visual"] += 1
        if v0 < 2.0 and cls.startswith(("wall", "furniture_face", "slanted", "vertical")):
            # 0.1 m thick box behind the face (away from the room)
            nin = Vector(s.get("normal_into_room", s["plane"][:3]))
            back = [p - 0.1 * nin for p in V]
            Vc = [*V, *back]
            Fc = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
            mesh_obj(f"{s['id']}_col", Vc, Fc, [[(0, 0)] * 4] * 6, "collision", ROOT_COL)
            stats["collision"] += 1
    elif cls.startswith(("ceiling", "furniture_top", "horizontal")) and s["polygon"]:
        P = s["polygon"][0]
        mesh_obj(f"{s['id']}_{cls}", P, [list(range(len(P)))], [[(p[0], p[1]) for p in P]],
                 s["material"]["suggested"], ROOT_VIS, triangulate=True)
        stats["visual"] += 1
    else:
        stats["skipped"].append([s["id"], cls])

# ---------------------------------------------------------------- objects
for o in spec["objects"]:
    if o["class"].startswith("outside_"):
        continue
    if o["primitive"] == "cylinder":
        c = o["cylinder"]
        z0, z1 = c["z_range"]
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=c["radius"], depth=z1 - z0,
                                            location=(c["center_xy"][0], c["center_xy"][1], (z0 + z1) / 2))
        ob = bpy.context.active_object
        ob.name = f"{o['id']}_{o['class']}"
        ob.data.materials.append(material(o["material"]["suggested"]))
        ob.parent = ROOT_VIS
        # real-scale UVs: cylinder projection, side length 2 pi r by height
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        uvl = bm.loops.layers.uv.verify()
        for f in bm.faces:
            for lp in f.loops:
                x, y, z = lp.vert.co
                lp[uvl].uv = (math.atan2(y, x) * c["radius"], z + (z0 + z1) / 2)
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.uv_layers[0].name = "st"
        bb_center, bb_size, yaw = (c["center_xy"][0], c["center_xy"][1], (z0 + z1) / 2), (2 * c["radius"], 2 * c["radius"], z1 - z0), 0.0
    else:
        b = o["box"]
        V, F, UV = box_geom(b["center"], b["size"], math.radians(b["yaw_deg"]))
        mesh_obj(f"{o['id']}_{o['class']}", V, F, UV, o["material"]["suggested"], ROOT_VIS)
        bb_center, bb_size, yaw = b["center"], b["size"], math.radians(b["yaw_deg"])
    stats["visual"] += 1
    if o["visible_below_focus"]:
        V, F, UV = box_geom(bb_center, bb_size, yaw)
        mesh_obj(f"{o['id']}_col", V, F, UV, "collision", ROOT_COL)
        stats["collision"] += 1

# ---------------------------------------------------------------- export
usd_path = os.path.join(out_dir, "room_v0.usda")
bpy.ops.wm.usd_export(filepath=usd_path, export_materials=True, generate_preview_surface=True,
                      generate_materialx_network=False, convert_orientation=False, export_textures_mode="KEEP",
                      relative_paths=True, convert_scene_units="METERS", export_lights=False, export_cameras=False,
                      root_prim_path="/root")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "room_v0.blend"))

from pxr import Usd, UsdGeom  # noqa: E402

st = Usd.Stage.Open(usd_path)
col = st.GetPrimAtPath("/root/collision")
n_guide = 0
for p in Usd.PrimRange(col):
    if p.IsA(UsdGeom.Imageable):
        UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.guide)
        n_guide += 1
root = st.GetPrimAtPath("/root")
root.SetCustomDataByKey("racing_isaac_sim", {
    "status": "B2 prototype: geometry from scene_spec, flat placeholder materials, not checked against the pcd",
    "scene_spec": spec_path, "scene_spec_git_commit": str(spec["source"].get("git_commit")),
    "frame": "floor frame F of scene_spec (z = 0 floor, GLIM yaw); T_map_from_floor in scene_spec",
})
st.GetRootLayer().Save()
stats["guide_prims"] = n_guide
print("B2_STATS", json.dumps(stats))
print("EXPORTED", usd_path)
