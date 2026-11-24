"""B2 hall v1: the kd_1111_v1 hall from hall_v1_layout.json (bpy only), exported to USD (UsdPreviewSurface, Z-up, m).

    ~/opt/blender-5.2.4/blender -b --factory-startup -P blender/b2_hall_v1.py -- \
        <hall_v1_layout.json> <out_dir> --variant flat|mapped [--light-intensity 25000]

Two variants of one hall (layout from ``scripts/scene/hall_v1_layout.py``, all in the floor frame F of scene_spec):

``flat`` (default)
    Floor z = 0 (rectangles of the rectilinear outline), vertical walls on the measured wall lines (the
    line where each wall meets the floor band, not its mid-height), curtains as vertical sheets with the
    measured 1.0-2.5 m profile (folds, bulges round the pilasters) and the measured gap under them,
    ceiling at two levels (lower grid and coffers), objects standing on z = 0 with their measured heights
    above the local floor.
``mapped`` ("as-mapped")
    The same parts following the map's warp: floor = smoothed height field of the floor-band points,
    walls leaning by the fitted angle (top away from the room), curtains leaning by their own fitted
    angle with their bottom at the measured absolute height, ceiling = per-cell measured heights,
    objects at their measured absolute heights.

Both: everything above 1 m that does not stand on the floor (lamps, ceiling boxes, wall-mounted items) is
dropped except the large panel on the north wall; tables whose legs the lidar did not resolve get four
4 cm legs (assumption). Doors are closed. Walls, pilasters and the panel meet at the corners (one closed
outline); curtains are their own sheets in front of the walls with their ends inside the end walls.

Output (``out_dir``): ``hall_v1_<variant>.usda`` (+ ``.blend``), ``textures/*.png`` (shared by the variants),
``hall_v1_<variant>_raycast.npz`` (world triangles of every visible part, with a part label per triangle,
for CPU ray casting). USD layout: ``/root/visual/*`` (rendered), ``/root/collision/*`` (purpose guide,
UsdPhysics collision: floor slab or floor height field, 0.2 m wall boxes up to 2 m, pilasters, objects on the
floor), ``/root/lights/*`` (placeholder sphere lights under the ceiling; B7 replaces them).
Materials: placeholder PBR (albedo, roughness, normal) as periodic 1 m tiles generated with numpy (not photo
based, not Cycles bakes); UVs are metres along each surface, so one tile = 1 m. Image materials go out as
UsdPreviewSurface (no MaterialX), textures relative (``./textures``), wrap = repeat.
"""

import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
layout_path, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
VARIANT = argv[argv.index("--variant") + 1] if "--variant" in argv else "flat"
LIGHT_I = float(argv[argv.index("--light-intensity") + 1]) if "--light-intensity" in argv else 25000.0
assert VARIANT in ("flat", "mapped"), VARIANT
MAPPED = VARIANT == "mapped"
os.makedirs(out_dir, exist_ok=True)
tex_dir = os.path.join(out_dir, "textures")
os.makedirs(tex_dir, exist_ok=True)
L = json.load(open(layout_path))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0

e1 = np.array(L["room_frame"]["e1"])
e2 = np.array(L["room_frame"]["e2"])


def F(a, b, z):
    p = a * e1 + b * e2
    return (float(p[0]), float(p[1]), float(z))


# ------------------------------------------------------------------ height fields
fh = L["floor_heightfield"]
FA0, FB0, FC = fh["a0"], fh["b0"], fh["cell"]
FZ = np.array(fh["z"])
CZ = np.array(L["ceiling_heightfield"]["z"])
CL = L["ceiling_heightfield"]["levels_flat"]


def floor_z(a, b):
    """Floor height at room-frame (a, b): bilinear in the smoothed height field (mapped), 0 (flat)."""
    if not MAPPED:
        return 0.0
    fi = (a - FA0) / FC - 0.5
    fj = (b - FB0) / FC - 0.5
    i0 = int(np.clip(math.floor(fi), 0, FZ.shape[0] - 2))
    j0 = int(np.clip(math.floor(fj), 0, FZ.shape[1] - 2))
    ti, tj = float(np.clip(fi - i0, 0, 1)), float(np.clip(fj - j0, 0, 1))
    return float((1 - ti) * (1 - tj) * FZ[i0, j0] + ti * (1 - tj) * FZ[i0 + 1, j0]
                 + (1 - ti) * tj * FZ[i0, j0 + 1] + ti * tj * FZ[i0 + 1, j0 + 1])


def floor_z_raw(a, b):
    """Measured floor height (used to turn absolute heights into heights above the local floor)."""
    fi = int(np.clip((a - FA0) / FC, 0, FZ.shape[0] - 1))
    fj = int(np.clip((b - FB0) / FC, 0, FZ.shape[1] - 1))
    return float(FZ[fi, fj])


# ------------------------------------------------------------------ textures (periodic numpy noise, 1 m tile)
RES = 512


def pnoise(scale_m, seed, aniso=(1.0, 1.0)):
    """Periodic smooth noise on the RES x RES tile, unit std; scale_m = feature size in metres."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((RES, RES))
    fx = np.fft.fftfreq(RES)[:, None] * RES / aniso[0]
    fy = np.fft.fftfreq(RES)[None, :] * RES / aniso[1]
    filt = np.exp(-0.5 * (fx ** 2 + fy ** 2) * scale_m ** 2 * 4.0)
    n = np.real(np.fft.ifft2(np.fft.fft2(w) * filt))
    return (n - n.mean()) / (n.std() + 1e-12)


MATS = {  # name: (linear albedo, roughness, albedo variation (low, fine), roughness variation, normal strength, kind)
    "floor_glossy": ((0.30, 0.29, 0.27), 0.22, (0.06, 0.03), 0.05, 0.12, "mottled"),
    "wall_painted": ((0.68, 0.68, 0.65), 0.85, (0.03, 0.02), 0.04, 0.8, "mottled"),
    "curtain": ((0.28, 0.24, 0.22), 0.92, (0.05, 0.05), 0.03, 2.5, "fabric"),
    "ceiling_panel": ((0.74, 0.74, 0.72), 0.90, (0.03, 0.02), 0.03, 0.6, "mottled"),
    "furniture_generic": ((0.40, 0.31, 0.22), 0.60, (0.08, 0.04), 0.08, 0.8, "grain"),
    "panel_dark": ((0.05, 0.05, 0.06), 0.30, (0.02, 0.01), 0.03, 0.3, "mottled"),
    "metal_legs": ((0.45, 0.45, 0.47), 0.45, (0.02, 0.02), 0.05, 0.3, "mottled"),
}
_mats = {}


def save_png(name, arr):
    """arr (RES, RES, 3) in [0, 1], row 0 = v 0."""
    img = bpy.data.images.new(name, RES, RES, alpha=False, float_buffer=False)
    rgba = np.ones((RES, RES, 4), np.float32)
    rgba[..., :3] = np.clip(arr, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    path = os.path.join(tex_dir, name + ".png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return path


def make_textures(name, spec, seed):
    alb, rough, (va_lo, va_hi), vr, nstr, kind = spec
    lo = pnoise(0.35, seed)
    hi = pnoise(0.015, seed + 1)
    if kind == "fabric":           # vertical threads and a faint weave: height varies across u (rows = v)
        u = np.arange(RES) / RES
        h = 0.6 * np.sin(2 * np.pi * 64 * u)[None, :] + 0.4 * pnoise(0.01, seed + 2, aniso=(0.25, 1.0))
    elif kind == "grain":
        h = pnoise(0.01, seed + 2, aniso=(0.15, 1.0))
    else:
        h = pnoise(0.006, seed + 2)
    srgb_lin = np.array(alb)[None, None, :] * (1 + va_lo * lo + va_hi * hi)[..., None]
    # Blender stores sRGB images: encode linear -> sRGB
    srgb = np.where(srgb_lin <= 0.0031308, 12.92 * srgb_lin, 1.055 * np.power(np.clip(srgb_lin, 0, None), 1 / 2.4) - 0.055)
    r = np.clip(rough + vr * lo + 0.5 * vr * hi, 0.02, 1.0)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    nrm = np.stack([-nstr * 0.05 * gx, -nstr * 0.05 * gy, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    return {"albedo": save_png(f"{name}_albedo", srgb), "roughness": save_png(f"{name}_roughness", np.repeat(r[..., None], 3, -1)),
            "normal": save_png(f"{name}_normal", 0.5 + 0.5 * nrm)}


def material(name):
    if name in _mats:
        return _mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if name == "collision":
        bsdf.inputs["Base Color"].default_value = (1.0, 0.0, 1.0, 1.0)
    else:
        paths = make_textures(name, MATS[name], seed=sorted(MATS).index(name) * 10)

        def img_node(key, non_color):
            n = nt.nodes.new("ShaderNodeTexImage")
            n.image = bpy.data.images.load(paths[key])
            n.image.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
            n.extension = "REPEAT"
            return n

        ta, tr, tn = img_node("albedo", False), img_node("roughness", True), img_node("normal", True)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    _mats[name] = m
    return m


# ------------------------------------------------------------------ mesh helpers
def empty(name, parent=None):
    o = bpy.data.objects.new(name, None)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


ROOT_VIS = empty("visual")
ROOT_COL = empty("collision")
RAYCAST = []          # (name, part, world verts (n, 3), faces list) of visible parts
stats = {"visual_objects": 0, "collision_objects": 0, "visual_faces": 0}


def mesh_obj(name, verts, faces, uvs, mat, parent, part=None):
    """verts: 3-tuples; faces: index lists (quads); uvs: per face, per corner (u, v) in metres."""
    me = bpy.data.meshes.new(name + "_mesh")
    me.from_pydata([tuple(v) for v in verts], [], [list(f) for f in faces])
    me.update()
    uvl = me.uv_layers.new(name="st")
    for poly, fuv in zip(me.polygons, uvs):
        for li, uv in zip(poly.loop_indices, fuv):
            uvl.data[li].uv = uv
    me.materials.append(material(mat))
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    o.parent = parent
    if parent is ROOT_VIS:
        stats["visual_objects"] += 1
        stats["visual_faces"] += len(faces)
        RAYCAST.append((name, part or name, np.array(verts, float), [list(f) for f in faces]))
    else:
        stats["collision_objects"] += 1
    return o


def quad_uv(p0, p1, p2, p3):
    """UV in metres for a planar quad p0 p1 p2 p3 (p0->p1 = u, p0->p3 = v)."""
    p0, p1, p2, p3 = (np.array(p) for p in (p0, p1, p2, p3))
    u = p1 - p0
    lu = np.linalg.norm(u)
    u = u / max(lu, 1e-9)
    vv = p3 - p0
    vv = vv - u * (vv @ u)
    v = vv / max(np.linalg.norm(vv), 1e-9)
    return [((p - p0) @ u, (p - p0) @ v) for p in (p0, p1, p2, p3)]


def box_mesh(corners_xy, z0, z1):
    """corners_xy: 4 (x, y) counter-clockwise -> 8 verts, 6 quads, real-scale UVs."""
    V = [(x, y, z0) for x, y in corners_xy] + [(x, y, z1) for x, y in corners_xy]
    Fq = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    UV = [quad_uv(*(V[i] for i in f)) for f in Fq]
    return V, Fq, UV


def ab_box(a0, a1, b0, b1):
    return [F(a0, b0, 0)[:2], F(a1, b0, 0)[:2], F(a1, b1, 0)[:2], F(a0, b1, 0)[:2]]


# ------------------------------------------------------------------ outline, wall lines
C = np.array(L["outline"]["corners_ab"])
E = L["outline"]["edges"]
N = len(C)
LEAN = L["lean_deg"]
Z_REF = 0.15                                        # height of the measured wall lines (low band)
z_ceil_top = (CL["high"] if not MAPPED else float(np.max(CZ))) + 0.05
z_wall_bot = 0.0 if not MAPPED else float(np.min(FZ)) - 0.05

outward = []                                        # per edge: +1 if the outside is towards larger a (or b)
for i in range(N):
    d = C[(i + 1) % N] - C[i]
    left = np.array([-d[1], d[0]])                  # into the room (CCW)
    outward.append(-np.sign(left[0] if E[i]["axis"] == "a" else left[1]))


def edge_value(i, z):
    v = E[i]["fitted"]
    if MAPPED:
        v += outward[i] * math.tan(math.radians(LEAN[E[i]["side"]])) * (z - Z_REF)
    return v


def corner(i, z):
    """Corner i (between edge i-1 and edge i) at height z, room frame."""
    p, q = E[i - 1], E[i]
    av = edge_value((i - 1) % N, z) if p["axis"] == "a" else edge_value(i, z)
    bv = edge_value((i - 1) % N, z) if p["axis"] == "b" else edge_value(i, z)
    return av, bv


# ------------------------------------------------------------------ floor
class _Path:
    """Point in polygon (even-odd ray casting); Blender's Python has no matplotlib."""

    def __init__(self, poly):
        self.p = np.asarray(poly, float)

    def contains_point(self, pt):
        x, y = pt
        px, py = self.p[:, 0], self.p[:, 1]
        qx, qy = np.roll(px, -1), np.roll(py, -1)
        cross = (py > y) != (qy > y)
        xi = px + (y - py) * (qx - px) / np.where(qy != py, qy - py, 1.0)
        return bool(np.sum(cross & (x < xi)) % 2)


if not MAPPED:
    # rectilinear decomposition of the outline into rectangles (horizontal strips)
    bs = sorted(set(np.round(C[:, 1], 6)))
    rects = []
    poly = _Path(C)
    for b0, b1 in zip(bs[:-1], bs[1:]):
        bm = 0.5 * (b0 + b1)
        xs = sorted(set(np.round(C[:, 0], 6)))
        inside = [poly.contains_point((0.5 * (x0 + x1), bm)) for x0, x1 in zip(xs[:-1], xs[1:])]
        k = 0
        while k < len(inside):
            if inside[k]:
                j = k
                while j + 1 < len(inside) and inside[j + 1]:
                    j += 1
                rects.append((xs[k], xs[j + 1], b0, b1))
                k = j + 1
            else:
                k += 1
    V, Fq, UV = [], [], []
    for a0, a1, b0, b1 in rects:
        base = len(V)
        q = [F(a0, b0, 0), F(a1, b0, 0), F(a1, b1, 0), F(a0, b1, 0)]
        V += q
        Fq.append((base, base + 1, base + 2, base + 3))
        UV.append([(p[0], p[1]) for p in q])
    mesh_obj("floor", V, Fq, UV, "floor_glossy", ROOT_VIS, part="floor")
    stats["floor_rects"] = len(rects)
    # collision: slab under the outline's bounding box, top at z = 0
    a0, a1, b0, b1 = C[:, 0].min() - 0.5, C[:, 0].max() + 0.5, C[:, 1].min() - 0.5, C[:, 1].max() + 0.5
    V, Fq, UV = box_mesh(ab_box(a0, a1, b0, b1), -0.2, 0.0)
    mesh_obj("floor_col", V, Fq, UV, "collision", ROOT_COL)
else:
    step = 0.25
    a0, a1 = C[:, 0].min() - 0.3, C[:, 0].max() + 0.3
    b0, b1 = C[:, 1].min() - 0.3, C[:, 1].max() + 0.3
    na, nb = int(math.ceil((a1 - a0) / step)), int(math.ceil((b1 - b0) / step))
    poly = _Path(C)
    keep = np.zeros((na, nb), bool)
    for i in range(na):
        for j in range(nb):
            ca, cb = a0 + (i + 0.5) * step, b0 + (j + 0.5) * step
            # keep cells touching the room (any corner inside a 0.3 m dilation of the outline)
            keep[i, j] = any(poly.contains_point((ca + da, cb + db)) for da in (-0.3, 0, 0.3) for db in (-0.3, 0, 0.3))
    vid = {}
    V, Fq, UV = [], [], []

    def vi(i, j):
        if (i, j) not in vid:
            a, b = a0 + i * step, b0 + j * step
            vid[(i, j)] = len(V)
            V.append(F(a, b, floor_z(a, b)))
        return vid[(i, j)]

    for i in range(na):
        for j in range(nb):
            if keep[i, j]:
                f = (vi(i, j), vi(i + 1, j), vi(i + 1, j + 1), vi(i, j + 1))
                Fq.append(f)
                UV.append([(V[k][0], V[k][1]) for k in f])
    mesh_obj("floor", V, Fq, UV, "floor_glossy", ROOT_VIS, part="floor")
    mesh_obj("floor_col", V, Fq, UV, "collision", ROOT_COL)     # triangle-mesh collider (static)
    stats["floor_cells"] = len(Fq)

# ------------------------------------------------------------------ walls (closed outline, corners joined)
for i in range(N):
    j = (i + 1) % N
    zb, zt = z_wall_bot, z_ceil_top
    p0, p1 = F(*corner(i, zb), zb), F(*corner(j, zb), zb)
    p2, p3 = F(*corner(j, zt), zt), F(*corner(i, zt), zt)
    mesh_obj(f"wall_{i:02d}_{E[i]['side']}", [p0, p1, p2, p3], [(0, 1, 2, 3)], [quad_uv(p0, p1, p2, p3)],
             "wall_painted", ROOT_VIS, part="wall")
    # collision: 0.2 m box behind the wall line (at the floor-band position), -0.3..2.0 m
    ci, cj = np.array(corner(i, Z_REF)), np.array(corner(j, Z_REF))
    d = cj - ci
    nrm_out = -np.array([-d[1], d[0]]) / np.linalg.norm(d)
    ext = d / np.linalg.norm(d) * 0.2
    q = [ci - ext, cj + ext, cj + ext + 0.2 * nrm_out, ci - ext + 0.2 * nrm_out]
    qa = [F(x, y, 0)[:2] for x, y in q]
    if np.cross(np.array(qa[1]) - qa[0], np.array(qa[2]) - qa[0]) < 0:
        qa = qa[::-1]
    V, Fq, UV = box_mesh(qa, -0.3, 2.0)
    mesh_obj(f"wall_{i:02d}_col", V, Fq, UV, "collision", ROOT_COL)

# ------------------------------------------------------------------ curtains
for c in L["curtains"]:
    bsm = np.array(c["b_samples"])
    off = np.array(c["offset_from_wall"])
    # extend 0.15 m past both ends into the end walls
    bsx = np.r_[bsm[0] - 0.15, bsm, bsm[-1] + 0.15]
    offx = np.r_[off[0], off, off[-1]]
    zb = c["bottom_z_abs"] if MAPPED else c["bottom_above_local_floor"]
    zt = CL["low"] if not MAPPED else float(np.percentile(CZ, 20))
    k = math.tan(math.radians(c["lean_deg"])) if MAPPED else 0.0
    wall_a, s = c["wall_axis_value"], c["into_room_sign_a"]     # offsets are from the vertical wall line
    V, Fq, UV = [], [], []
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(bsx), np.diff(offx)))]
    for j, (bb, oo) in enumerate(zip(bsx, offx)):
        for zz in (zb, zt):
            o_z = oo - k * (zz - c["lean_ref_height"])
            V.append(F(wall_a + s * o_z, bb, zz))
    for j in range(len(bsx) - 1):
        f = (2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1)
        Fq.append(f if s > 0 else f[::-1])
        uvq = [(arc[j], zb), (arc[j + 1], zb), (arc[j + 1], zt), (arc[j], zt)]
        UV.append(uvq if s > 0 else uvq[::-1])
    mesh_obj(f"curtain_{c['side']}", V, Fq, UV, "curtain", ROOT_VIS, part="curtain")

# ------------------------------------------------------------------ pilasters (behind the curtains)
for k_, p in enumerate(L["pilasters"]):
    s = 1.0 if p["side"] == "west" else -1.0
    aw = p["a_wall"] - s * 0.05                    # a little into the wall
    af = p["a_face"]
    a0, a1 = sorted((aw, af))
    b0, b1 = p["b_range"]
    zb = z_wall_bot
    zt = CL["low"] if not MAPPED else float(np.percentile(CZ, 20))
    cu = next((c for c in L["curtains"] if c["side"] == p["side"]), None)
    if cu is not None:
        # The pilasters stand behind the curtains (the curtain hangs over them; only the strip under the curtain
        # shows in the pcd). Where the curtain surface (1.0-2.5 m profile, leaning in "mapped") passes behind the
        # pilaster face, end the pilaster there, at least 0.3 m above the curtain's bottom edge, so it does not
        # stick out through the curtain. What the pilaster looks like above that is not known.
        bsm = np.array(cu["b_samples"])
        sel = (bsm >= b0) & (bsm <= b1)
        pmin = float(np.min(np.array(cu["offset_from_wall"])[sel])) if sel.any() else p["face_offset"]
        kk = math.tan(math.radians(cu["lean_deg"])) if MAPPED else 0.0
        c_bot = cu["bottom_z_abs"] if MAPPED else cu["bottom_above_local_floor"]
        if kk > 1e-6:
            z_cross = cu["lean_ref_height"] + (pmin - p["face_offset"]) / kk
        else:
            z_cross = math.inf if pmin >= p["face_offset"] else -math.inf
        zt = float(np.clip(z_cross, c_bot + 0.3, zt))
        stats.setdefault("pilaster_top", []).append(round(zt, 3))
    V, Fq, UV = box_mesh(ab_box(a0, a1, b0, b1), zb, zt)
    mesh_obj(f"pilaster_{k_:02d}_{p['side']}", V, Fq, UV, "wall_painted", ROOT_VIS, part="pilaster")
    V, Fq, UV = box_mesh(ab_box(a0, a1, b0, b1), -0.3, 2.0)
    mesh_obj(f"pilaster_{k_:02d}_col", V, Fq, UV, "collision", ROOT_COL)

# ------------------------------------------------------------------ panel on the north wall
pn = L.get("panel")
if pn:
    a0, a1 = pn["a_range"]
    b0, b1 = pn["b_face"], pn["b_wall"] + 0.05
    z0, z1 = pn["z_range"]
    if not MAPPED:
        fl = floor_z_raw(0.5 * (a0 + a1), b0 - 0.5)
        z0, z1 = z0 - fl, z1 - fl
    V, Fq, UV = box_mesh(ab_box(a0, a1, b0, b1), z0, z1)
    mesh_obj("panel_north", V, Fq, UV, "panel_dark", ROOT_VIS, part="panel")

# ------------------------------------------------------------------ ceiling (cells, skirts between levels)
step = L["ceiling_heightfield"]["cell"]
CA0, CB0 = L["ceiling_heightfield"]["a0"], L["ceiling_heightfield"]["b0"]
nx, ny = CZ.shape
poly = _Path(C)
H = np.full((nx, ny), np.nan)
for i in range(nx):
    for j in range(ny):
        ca, cb = CA0 + (i + 0.5) * step, CB0 + (j + 0.5) * step
        if any(poly.contains_point((ca + da, cb + db)) for da in (-0.3, 0, 0.3) for db in (-0.3, 0, 0.3)):
            h = CZ[i, j]
            H[i, j] = (CL["high"] if h >= CL["split"] else CL["low"]) if not MAPPED else h
V, Fq, UV = [], [], []
for i in range(nx):
    for j in range(ny):
        if not np.isfinite(H[i, j]):
            continue
        a0, b0 = CA0 + i * step, CB0 + j * step
        h = H[i, j]
        base = len(V)
        q = [F(a0, b0, h), F(a0, b0 + step, h), F(a0 + step, b0 + step, h), F(a0 + step, b0, h)]   # facing down
        V += q
        Fq.append((base, base + 1, base + 2, base + 3))
        UV.append([(p[0], p[1]) for p in q])
        for di, dj in ((1, 0), (0, 1)):
            ii, jj = i + di, j + dj
            if ii < nx and jj < ny and np.isfinite(H[ii, jj]) and abs(H[ii, jj] - h) > 1e-4:
                h2 = H[ii, jj]
                if di:
                    pa = [F(a0 + step, b0, h), F(a0 + step, b0 + step, h), F(a0 + step, b0 + step, h2), F(a0 + step, b0, h2)]
                else:
                    pa = [F(a0, b0 + step, h), F(a0 + step, b0 + step, h), F(a0 + step, b0 + step, h2), F(a0, b0 + step, h2)]
                base = len(V)
                V += pa
                Fq.append((base, base + 1, base + 2, base + 3))
                UV.append(quad_uv(*pa))
mesh_obj("ceiling", V, Fq, UV, "ceiling_panel", ROOT_VIS, part="ceiling")
stats["ceiling_faces"] = len(Fq)

# ------------------------------------------------------------------ objects
LEG = 0.04
for o in L["objects"]:
    z0a, z1a = o["z_range_abs"]
    fl = o["floor_z_at_centre"]
    if MAPPED:
        zb = (fl - 0.03) if o["on_floor"] else z0a
        zt = z1a
        zfloor = fl - 0.03
    else:
        zb = 0.0 if o["on_floor"] else z0a - fl
        zt = z1a - fl
        zfloor = 0.0
    mat = "furniture_generic"
    if "box" in o:
        bx = o.get("box_refit", o["box"])
        cx, cy = bx["center_xy"]
        sx, sy = bx["size_xy"]
        yaw = math.radians(bx["yaw_deg"])
        cs, sn = math.cos(yaw), math.sin(yaw)
        loc = [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]
        cxy = [(cx + cs * x - sn * y, cy + sn * x + cs * y) for x, y in loc]
        V, Fq, UV = box_mesh(cxy, zb, zt)
        mesh_obj(f"{o['id']}_{o['class']}", V, Fq, UV, mat, ROOT_VIS, part="object")
        if o["legs"]:
            for x, y in loc:
                lx = x - math.copysign(LEG / 2 + 0.03, x)
                ly = y - math.copysign(LEG / 2 + 0.03, y)
                lc = [(lx - LEG / 2, ly - LEG / 2), (lx + LEG / 2, ly - LEG / 2), (lx + LEG / 2, ly + LEG / 2), (lx - LEG / 2, ly + LEG / 2)]
                lw = [(cx + cs * x_ - sn * y_, cy + sn * x_ + cs * y_) for x_, y_ in lc]
                V, Fq, UV = box_mesh(lw, zfloor, zb)
                mesh_obj(f"{o['id']}_leg", V, Fq, UV, "metal_legs", ROOT_VIS, part="object_leg")
        V, Fq, UV = box_mesh(cxy, min(zb, zfloor), zt)
        mesh_obj(f"{o['id']}_col", V, Fq, UV, "collision", ROOT_COL)
    else:
        cy_ = o["cylinder"]
        cx, cy = cy_["center_xy"]
        r = cy_["radius"]
        nseg = 24
        V, Fq, UV = [], [], []
        for k in range(nseg + 1):
            t = 2 * math.pi * k / nseg
            V += [(cx + r * math.cos(t), cy + r * math.sin(t), zb), (cx + r * math.cos(t), cy + r * math.sin(t), zt)]
        for k in range(nseg):
            Fq.append((2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1))
            UV.append([(r * 2 * math.pi * k / nseg, zb), (r * 2 * math.pi * (k + 1) / nseg, zb),
                       (r * 2 * math.pi * (k + 1) / nseg, zt), (r * 2 * math.pi * k / nseg, zt)])
        top = len(V)
        V += [(cx + r * math.cos(2 * math.pi * k / nseg), cy + r * math.sin(2 * math.pi * k / nseg), zt) for k in range(nseg)]
        Fq.append(tuple(range(top, top + nseg)))
        UV.append([(V[k][0], V[k][1]) for k in range(top, top + nseg)])
        mesh_obj(f"{o['id']}_{o['class']}", V, Fq, UV, mat, ROOT_VIS, part="object")
        V, Fq, UV = box_mesh([(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)], min(zb, zfloor), zt)
        mesh_obj(f"{o['id']}_col", V, Fq, UV, "collision", ROOT_COL)

# ------------------------------------------------------------------ export
name = f"hall_v1_{VARIANT}"
usd_path = os.path.join(out_dir, name + ".usda")
bpy.ops.wm.usd_export(filepath=usd_path, export_materials=True, generate_preview_surface=True,
                      generate_materialx_network=False, convert_orientation=False, export_textures_mode="KEEP",
                      relative_paths=True, convert_scene_units="METERS", export_lights=False, export_cameras=False,
                      root_prim_path="/root")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, name + ".blend"))

# raycast triangles (fan-triangulated quads / n-gons, world = F)
parts = sorted(set(p for _, p, _, _ in RAYCAST))
tv, tf, tp = [], [], []
nv = 0
for nm_, part, Vv, Ff in RAYCAST:
    tv.append(Vv)
    for f in Ff:
        for k in range(1, len(f) - 1):
            tf.append((nv + f[0], nv + f[k], nv + f[k + 1]))
            tp.append(parts.index(part))
    nv += len(Vv)
np.savez_compressed(os.path.join(out_dir, name + "_raycast.npz"), vertices=np.concatenate(tv).astype(np.float64),
                    triangles=np.array(tf, np.int32), part=np.array(tp, np.int16), part_names=np.array(parts),
                    variant=VARIANT)

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

st = Usd.Stage.Open(usd_path)
n_guide = n_coll = n_tex = 0
for p in Usd.PrimRange(st.GetPrimAtPath("/root/collision")):
    if p.IsA(UsdGeom.Imageable):
        UsdGeom.Imageable(p).CreatePurposeAttr(UsdGeom.Tokens.guide)
        n_guide += 1
    if p.IsA(UsdGeom.Mesh):
        UsdPhysics.CollisionAPI.Apply(p)
        mc = UsdPhysics.MeshCollisionAPI.Apply(p)
        is_tri = True       # static triangle meshes; a convex-hull floor slab let the car fall through (2026-11-23)
        mc.CreateApproximationAttr(UsdPhysics.Tokens.none if is_tri else UsdPhysics.Tokens.convexHull)
        n_coll += 1
for p in st.Traverse():
    if p.IsA(UsdGeom.Mesh):
        UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
    sh = UsdShade.Shader(p)
    if sh and sh.GetIdAttr().Get() == "UsdUVTexture":
        sh.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        sh.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        n_tex += 1
# placeholder lights: a grid of sphere lights 0.6 m under the lower ceiling grid
UsdGeom.Xform.Define(st, "/root/lights")
la = np.linspace(C[:, 0].min() + 2.5, C[:, 0].max() - 2.5, 4)
lb = np.linspace(C[:, 1].min() + 3.0, C[:, 1].max() - 2.5, 5)
zl = CL["low"] - 0.6
k = 0
for aa in la:
    for bb in lb:
        sl = UsdLux.SphereLight.Define(st, f"/root/lights/lamp_{k:02d}")
        sl.CreateIntensityAttr(LIGHT_I)
        sl.CreateRadiusAttr(0.25)
        sl.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
        UsdGeom.Xformable(sl).AddTranslateOp().Set(Gf.Vec3d(*F(aa, bb, zl)))
        k += 1
root = st.GetPrimAtPath("/root")
root.SetCustomDataByKey("racing_isaac_sim", {
    "status": f"B2 hall v1 ({VARIANT}): geometry from hall_v1_layout.json; placeholder textures (numpy periodic noise, "
              "no photos); placeholder lights; legs on tables assumed; doors closed",
    "variant": VARIANT, "layout": layout_path, "layout_git_commit": str(L["source"].get("git_commit")),
    "frame": "floor frame F of scene_spec (z = 0 floor plane, GLIM yaw); T_map_from_floor in scene_spec",
})
st.SetDefaultPrim(root)
st.GetRootLayer().Save()
stats.update({"guide_prims": n_guide, "collision_meshes": n_coll, "uv_textures": n_tex, "lights": k,
              "raycast_triangles": len(tf), "variant": VARIANT})
print("B2V1_STATS", json.dumps(stats))
print("EXPORTED", usd_path)
