"""Hall v2 object assets (bpy): one USD per asset, referenced by the hall (hall_v2_<variant>.usda).

    ~/opt/blender-5.2.4/blender -b --factory-startup -P blender/hall_v2_assets.py -- \
        <hall_v2_layout.json> <tex dir> <out_dir>

Every placement of ``v2.placements`` (``scripts/scene/hall_v2_layout.py``) names an asset and its parameters; each
distinct (asset, parameters) pair becomes ``<out_dir>/assets/<key>/<key>.usda`` with its textures in
``<out_dir>/assets/<key>/textures/`` (UsdPreviewSurface, Z-up, metres, no MaterialX, no lights) and
``<key>_tris.npz`` (local triangles + part label, for ray casting). Shapes and colours follow the 2026-11-23 video
(frames listed in ``scripts/scene/hall_v2_objects.json``); sizes from the lidar boxes or, where the lidar does not
see them, estimates written in ``assets.json``. Local frame: origin on the floor (ceiling items: at their hanging
point), +x along the object's width, local -y = the front (into the room), z up.
Assets: stage_steps, door_double, door_single, whiteboard_mobile, whiteboard_stand, fire_extinguisher, round_table,
ring_fixture, light_batten, screen_case. All made here with bpy (licence: own work). External SimReady / free assets
were not searched in this pass (2026-11-23); every asset is one USD file, so one can be swapped later.
"""
import json
import math
import os
import shutil
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
layout_path, tex_src, out_dir = (os.path.abspath(x) for x in argv[:3])
L = json.load(open(layout_path))
V2 = L["v2"]
os.makedirs(os.path.join(out_dir, "assets"), exist_ok=True)


def srgb_to_lin(c):
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


class Asset:
    def __init__(self, key):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.key = key
        self.dir = os.path.join(out_dir, "assets", key)
        os.makedirs(os.path.join(self.dir, "textures"), exist_ok=True)
        self.root = bpy.data.objects.new(key, None)
        bpy.context.scene.collection.objects.link(self.root)
        self.mats = {}
        self.tris = []          # (verts world (n,3), faces, part)

    def tex(self, name, kind):
        src = os.path.join(tex_src, f"{name}_{kind}.png")
        dst = os.path.join(self.dir, "textures", f"{name}_{kind}.png")
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        return dst

    def mat(self, name, color=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, tex=None, emission=None):
        if name in self.mats:
            return self.mats[name]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*srgb_to_lin(color), 1.0)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if tex:
            for kind, inp, nc in (("albedo", "Base Color", False), ("roughness", "Roughness", True), ("normal", None, True)):
                t = nt.nodes.new("ShaderNodeTexImage")
                t.image = bpy.data.images.load(self.tex(tex, kind))
                t.image.colorspace_settings.name = "Non-Color" if nc else "sRGB"
                if inp:
                    nt.links.new(t.outputs["Color"], b.inputs[inp])
                else:
                    nm = nt.nodes.new("ShaderNodeNormalMap")
                    nt.links.new(t.outputs["Color"], nm.inputs["Color"])
                    nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
        if emission is not None:
            b.inputs["Emission Color"].default_value = (*emission, 1.0)
            b.inputs["Emission Strength"].default_value = 1.0
        self.mats[name] = m
        return m

    def add(self, name, verts, faces, mat, uvs=None, part="object"):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in verts], [], [list(f) for f in faces])
        me.update()
        uvl = me.uv_layers.new(name="st")
        if uvs is None:          # box-style UVs: metres on the dominant plane of every face
            for poly in me.polygons:
                n = np.abs(np.array(poly.normal))
                ax = [i for i in range(3) if i != int(np.argmax(n))]
                for li, vi in zip(poly.loop_indices, poly.vertices):
                    co = me.vertices[vi].co
                    uvl.data[li].uv = (co[ax[0]], co[ax[1]])
        else:
            for poly, fuv in zip(me.polygons, uvs):
                for li, uv in zip(poly.loop_indices, fuv):
                    uvl.data[li].uv = uv
        me.materials.append(mat)
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        o.parent = self.root
        self.tris.append((np.array(verts, float), [list(f) for f in faces], part))
        return o

    def box(self, name, x0, x1, y0, y1, z0, z1, mat, part="object", uvs=None):
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        Fc = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return self.add(name, V, Fc, mat, uvs, part)

    def cyl(self, name, cx, cy, z0, z1, r, mat, n=20, part="object", axis="z", cap=True):
        V, Fc = [], []
        for k in range(n):
            t = 2 * math.pi * k / n
            if axis == "z":
                V += [(cx + r * math.cos(t), cy + r * math.sin(t), z0), (cx + r * math.cos(t), cy + r * math.sin(t), z1)]
            else:                # along x from z0 to z1 (used as x0, x1), centred at (cy, cx) = (y, z)
                V += [(z0, cx + r * math.cos(t), cy + r * math.sin(t)), (z1, cx + r * math.cos(t), cy + r * math.sin(t))]
        for k in range(n):
            a, b = 2 * k, 2 * ((k + 1) % n)
            Fc.append((a, b, b + 1, a + 1))
        if cap:
            Fc.append(tuple(range(2 * (n - 1), -1, -2)))
            Fc.append(tuple(range(1, 2 * n, 2)))
        return self.add(name, V, Fc, mat, None, part)

    def torus(self, name, R, r, mat, n=48, m=10, part="fixture"):
        V, Fc = [], []
        for i in range(n):
            u = 2 * math.pi * i / n
            for j in range(m):
                v = 2 * math.pi * j / m
                V.append(((R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)))
        for i in range(n):
            for j in range(m):
                a = i * m + j
                b = ((i + 1) % n) * m + j
                c = ((i + 1) % n) * m + (j + 1) % m
                d = i * m + (j + 1) % m
                Fc.append((a, b, c, d))
        return self.add(name, V, Fc, mat, None, part)

    def export(self, info):
        usd = os.path.join(self.dir, self.key + ".usda")
        bpy.ops.wm.usd_export(filepath=usd, export_materials=True, generate_preview_surface=True,
                              generate_materialx_network=False, convert_orientation=False, export_textures_mode="KEEP",
                              relative_paths=True, convert_scene_units="METERS", export_lights=False,
                              export_cameras=False, root_prim_path="/" + self.key)
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        st = Usd.Stage.Open(usd)
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        for p in st.Traverse():
            if p.IsA(UsdGeom.Mesh):
                UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
            sh = UsdShade.Shader(p)
            if sh and sh.GetIdAttr().Get() == "UsdUVTexture":
                sh.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                sh.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        root = st.GetPrimAtPath("/" + self.key)
        st.SetDefaultPrim(root)
        root.SetCustomDataByKey("racing_isaac_sim", {"asset": self.key, "source": "bpy, blender/hall_v2_assets.py",
                                                     "licence": "own work", **{k: str(v) for k, v in info.items()}})
        st.GetRootLayer().Save()
        parts = sorted(set(p for _, _, p in self.tris))
        tv, tf, tp, nv = [], [], [], 0
        for V, Fc, p in self.tris:
            tv.append(V)
            for f in Fc:
                for k in range(1, len(f) - 1):
                    tf.append((nv + f[0], nv + f[k], nv + f[k + 1]))
                    tp.append(parts.index(p))
            nv += len(V)
        Vall = np.concatenate(tv)
        np.savez_compressed(os.path.join(self.dir, self.key + "_tris.npz"), vertices=Vall, triangles=np.array(tf, np.int32),
                            part=np.array(tp, np.int16), part_names=np.array(parts))
        bb = (Vall.min(0).round(3).tolist(), Vall.max(0).round(3).tolist())
        return {"usd": os.path.relpath(usd, out_dir), "bbox_local_m": bb, "triangles": len(tf), **info}


# ---------------------------------------------------------------------------------------------------- builders
def stage_steps(A, p):
    a0, a1 = p["a_range"]
    rb = p["riser_b"]
    rise, td, back = p["rise_m"], p["tread_depth_m"], p["b_back"]
    n = len(rb)
    wood = A.mat("stage_wood", tex="floor_boards")
    riser = A.mat("stage_riser", tex="wood_veneer")
    for k in range(n):
        x0 = -(n - 1 - k) * td if p.get("west_steps") else 0.0
        y0, y1 = rb[k] - rb[0], back - rb[0]
        z0, z1 = k * rise, (k + 1) * rise
        A.box(f"step_{k}_tread", x0, a1 - a0, y0, y1, z1 - 0.02, z1, wood, part="stage")
        A.box(f"step_{k}_riser", x0, a1 - a0, y0, y1, z0, z1 - 0.02, riser, part="stage")
    return {"size_m": [round(a1 - a0, 2), round(back - rb[0], 2), round(n * rise, 3)], "risers": n,
            "rise_m": round(rise, 3), "tread_m": round(td, 3), "dims_from": "lidar (riser lines, tread heights)"}


def door(A, p, double):
    w, h = p["width"], p["height"]
    leaf = A.mat("door_leaf", tex="door_leaf", rough=0.4)
    casing = A.mat("door_casing", color=(0.45, 0.28, 0.17), rough=0.45)
    steel = A.mat("steel", color=(0.75, 0.75, 0.76), rough=0.25, metal=1.0)
    t = 0.04
    A.box("casing_l", -w / 2 - 0.07, -w / 2, -0.03, 0.0, 0, h + 0.07, casing, part="door")
    A.box("casing_r", w / 2, w / 2 + 0.07, -0.03, 0.0, 0, h + 0.07, casing, part="door")
    A.box("casing_top", -w / 2, w / 2, -0.03, 0.0, h, h + 0.07, casing, part="door")
    leaves = [(-w / 2, 0.0, 0.0, 0.5), (0.0, w / 2, 0.5, 1.0)] if double else [(-w / 2, w / 2, 0.0, 0.5)]
    for k, (x0, x1, u0, u1) in enumerate(leaves):
        q = [(x0, -0.012, 0.0), (x1, -0.012, 0.0), (x1, -0.012, h), (x0, -0.012, h)]
        A.add(f"leaf_{k}", q, [(0, 1, 2, 3)], leaf, uvs=[[(u0, 0), (u1, 0), (u1, 1), (u0, 1)]], part="door")
    if double:
        for xx in (-0.07, 0.07):
            A.cyl(f"bar_{xx:+.2f}", xx, -0.07, 0.62, 1.62, 0.0125, steel, n=10, part="door")
    else:
        A.box("lever", -w / 2 + 0.06, -w / 2 + 0.2, -0.07, -0.05, 1.0, 1.02, steel, part="door")
    return {"size_m": [round(w + 0.14, 2), 0.07, round(h + 0.07, 2)], "leaves": len(leaves),
            "dims_from": "width: lidar door candidate; height 2.1 m from the frames (door vs wall bands)"}


def whiteboard(A, p, mobile):
    w, bh, bz = p["width"], p["board_h"], p["board_bottom"]
    white = A.mat("board_white", color=(0.92, 0.93, 0.93), rough=0.12)
    alu = A.mat("aluminium", color=(0.78, 0.79, 0.8), rough=0.3, metal=1.0)
    A.box("board", -w / 2, w / 2, -0.012, 0.012, bz, bz + bh, white)
    for nm, (x0, x1, z0, z1) in {"frame_b": (-w / 2, w / 2, bz - 0.02, bz), "frame_t": (-w / 2, w / 2, bz + bh, bz + bh + 0.02),
                                 "frame_l": (-w / 2 - 0.02, -w / 2, bz - 0.02, bz + bh + 0.02),
                                 "frame_r": (w / 2, w / 2 + 0.02, bz - 0.02, bz + bh + 0.02)}.items():
        A.box(nm, x0, x1, -0.018, 0.018, z0, z1, alu)
    lx = w / 2 - (0.12 if mobile else 0.08)
    top = bz + bh + (0.05 if mobile else 0.0)
    for s in (-1, 1):
        A.box(f"leg_{s}", s * lx - 0.02, s * lx + 0.02, 0.015, 0.055, 0.06, top, alu)
        A.box(f"foot_{s}", s * lx - 0.02, s * lx + 0.02, -0.25, 0.3, 0.04, 0.07, alu)
        for yy in (-0.22, 0.27):
            A.cyl(f"caster_{s}_{yy}", s * lx, yy, 0.0, 0.04, 0.025, A.mat("rubber", color=(0.08, 0.08, 0.08), rough=0.8), n=10)
    return {"size_m": [round(w + 0.04, 2), 0.55, round(top, 2)], "dims_from": "width/height: lidar extent of the ids; board proportions: frames"}


def extinguisher(A, p):
    red = A.mat("extinguisher_red", color=(0.62, 0.05, 0.05), rough=0.3)
    black = A.mat("black_plastic", color=(0.06, 0.06, 0.06), rough=0.5)
    A.box("stand", -0.15, 0.15, -0.12, 0.12, 0.0, 0.05, red)
    A.cyl("body", 0.0, 0.0, 0.05, 0.48, 0.08, red, n=20)
    A.cyl("head", 0.0, 0.0, 0.48, 0.56, 0.03, black, n=12)
    return {"size_m": [0.3, 0.24, 0.56], "dims_from": "estimate from the frames (3.3 kg class); lidar box height 0.31-0.41 m"}


def round_table(A, p):
    d, h = p["diameter"], p["height"]
    top = A.mat("table_top", tex="wood_veneer", rough=0.4)
    metal = A.mat("table_legs", color=(0.55, 0.55, 0.57), rough=0.35, metal=1.0)
    A.cyl("top", 0.0, 0.0, h - 0.03, h, d / 2, top, n=40)
    for ang in (0.0, 90.0):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        for sgn in (-1, 1):
            x, y = sgn * 0.35 * c, sgn * 0.35 * s
            A.box(f"leg_{ang:.0f}_{sgn}", x - 0.015, x + 0.015, y - 0.015, y + 0.015, 0.0, h - 0.03, metal)
    return {"size_m": [d, d, h], "dims_from": "position: lidar cluster (operator desk); diameter/height estimates from frames 21-66"}


def ring(A, p):
    alu = A.mat("ring_alu", color=(0.75, 0.76, 0.78), rough=0.35, metal=1.0)
    A.torus("ring", p["diameter"] / 2, 0.06, alu)
    for k in range(3):
        t = 2 * math.pi * k / 3
        x, y = p["diameter"] / 2 * math.cos(t), p["diameter"] / 2 * math.sin(t)
        A.cyl(f"wire_{k}", x, y, 0.06, 0.4, 0.004, alu, n=6, part="fixture")
    return {"size_m": [p["diameter"]] * 2 + [0.46], "dims_from": "centre: lidar arcs; diameter/height: estimate from frames 928-972"}


def batten(A, p):
    ln, ns = p["length"], p["spots"]
    blk = A.mat("fixture_black", color=(0.05, 0.05, 0.05), rough=0.45)
    A.box("bar", -ln / 2, ln / 2, -0.04, 0.04, -0.04, 0.04, blk, part="fixture")
    for k in range(ns):
        x = -ln / 2 + (k + 0.5) * ln / ns
        A.box(f"yoke_{k}", x - 0.12, x + 0.12, -0.02, 0.02, -0.30, -0.04, blk, part="fixture")
        A.cyl(f"spot_{k}", x, -0.05, -0.40, -0.12, 0.09, blk, n=14, part="fixture")
    return {"size_m": [ln, 0.18, 0.44], "dims_from": "length: lidar; spots per bar: frames"}


def screen_case(A, p):
    wh = A.mat("case_white", color=(0.9, 0.9, 0.89), rough=0.5)
    ln = p["length"]
    A.box("case", -ln / 2, ln / 2, -0.12, 0.13, 0.0, 0.25, wh, part="fixture")
    return {"size_m": [ln, 0.25, 0.25], "dims_from": "length: lidar panel; section 0.25 m estimate"}


BUILD = {"stage_steps": stage_steps, "door_double": lambda A, p: door(A, p, True), "door_single": lambda A, p: door(A, p, False),
         "whiteboard_mobile": lambda A, p: whiteboard(A, p, True), "whiteboard_stand": lambda A, p: whiteboard(A, p, False),
         "fire_extinguisher": extinguisher, "round_table": round_table, "ring_fixture": ring, "light_batten": batten,
         "screen_case": screen_case}

done = {}
for pl in V2["placements"]:
    key = pl["asset"] + ("" if not pl.get("params") or pl["asset"] in ("stage_steps",) else
                         "_" + "_".join(f"{v}" for k, v in sorted(pl["params"].items()) if not isinstance(v, (list, dict))).replace(".", "p"))
    pl["asset_key"] = key
    if key in done:
        continue
    A = Asset(key)
    info = BUILD[pl["asset"]](A, pl.get("params", {}))
    done[key] = A.export(info)
    print("ASSET", key, done[key]["bbox_local_m"], flush=True)
json.dump({"assets": done, "placements": V2["placements"]}, open(os.path.join(out_dir, "assets", "assets.json"), "w"), indent=1)
print("ASSETS_DONE", len(done))
