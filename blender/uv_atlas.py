"""Unique-UV texture atlases for the hall meshes and texel -> 3D position rasterisation (bpy + numpy).

Shared by ``render_synthetic_video.py`` (paints the synthetic truth) and ``bake_from_photos.py`` (bakes photos).
The hall v1 UVs (``st``) are metres along each surface and tile a 1 m texture, so they cannot hold a unique
baked texture. Here every material group (all visual meshes with the same material) gets one more UV layer
(Smart UV Project over all meshes of the group, packed into one square atlas) and one image.

Pixel convention (Blender's): pixel (ix, iy) covers u in [ix, ix+1)/res, v in [iy, iy+1)/res; flat index
``iy * res + ix``; iy = 0 is v = 0 (the bottom row of the PNG on disk).
"""

import math

import bpy
import numpy as np

# texel size (m) per material group; ceiling is seen from far away only
DEFAULT_TEXEL = {"ceiling_panel": 0.05}


def visual_meshes(root_name="visual"):
    root = bpy.data.objects.get(root_name)
    out = []

    def walk(o):
        for c in o.children:
            if c.type == "MESH":
                out.append(c)
            walk(c)
    if root is not None:
        walk(root)
    return out


def group_of(obj):
    m = obj.data.materials[0].name if obj.data.materials else "none"
    return m.split(".")[0]


def groups(objs):
    g = {}
    for o in objs:
        g.setdefault(group_of(o), []).append(o)
    return dict(sorted(g.items()))


def mesh_area(obj):
    """Surface area in m^2 (hall objects have unit-scale world matrices)."""
    return sum(p.area for p in obj.data.polygons)


def make_atlas(objs, uv_name, texel_m, max_res=8192, pack_eff=0.62, angle_deg=66.0):
    """Add UV layer ``uv_name`` to every object (active for render) and Smart-UV-project them into one atlas.

    Returns (res, info) with the achieved texel size."""
    area3d = sum(mesh_area(o) for o in objs)
    res = int(math.ceil(math.sqrt(area3d / pack_eff) / texel_m / 16.0) * 16)
    res = max(64, min(res, max_res))
    for o in objs:
        me = o.data
        uv = me.uv_layers.get(uv_name) or me.uv_layers.new(name=uv_name)
        me.uv_layers.active = uv
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle_deg), island_margin=4.0 / res, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv_area = 0.0
    for o in objs:
        uvl = o.data.uv_layers[uv_name].data
        for p in o.data.polygons:
            pts = [uvl[i].uv for i in p.loop_indices]
            a = 0.0
            for k in range(len(pts)):
                x0, y0 = pts[k]
                x1, y1 = pts[(k + 1) % len(pts)]
                a += x0 * y1 - x1 * y0
            uv_area += abs(a) / 2
    texel = math.sqrt(area3d / max(uv_area, 1e-12)) / res
    # the packing fill differs a lot between groups (many small islands pack badly): rescale the image so the
    # achieved texel size is the target (the UVs stay; margins in pixels grow or shrink with it)
    res2 = int(math.ceil(res * texel / texel_m / 16.0) * 16)
    res2 = max(64, min(res2, max_res))
    texel = texel * res / res2
    res = res2
    return res, {"res": res, "area_m2": area3d, "uv_fill": uv_area, "texel_m": texel, "n_objects": len(objs)}


def rasterize(objs, uv_name, res):
    """Texel centres of the atlas -> world position and face normal.

    Returns pix (int64 flat index), pos (float64 (n, 3)), nrm (float32 (n, 3)), obj index per texel."""
    P, X, N, O = [], [], [], []
    for oi, o in enumerate(objs):
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            continue
        loops = np.empty(nt * 3, np.int64)
        me.loop_triangles.foreach_get("loops", loops)
        verts = np.empty(nt * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", verts)
        uv = np.empty(len(me.loops) * 2, np.float64)
        me.uv_layers[uv_name].data.foreach_get("uv", uv)
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        uv = uv.reshape(-1, 2)[loops].reshape(nt, 3, 2) * res - 0.5     # pixel-centre coordinates
        tri = co[verts].reshape(nt, 3, 3)
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        for t in range(nt):
            a, b, c = uv[t]
            x0, x1 = int(math.floor(min(a[0], b[0], c[0]))), int(math.ceil(max(a[0], b[0], c[0])))
            y0, y1 = int(math.floor(min(a[1], b[1], c[1]))), int(math.ceil(max(a[1], b[1], c[1])))
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, res - 1), min(y1, res - 1)
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            gx, gy = gx.ravel(), gy.ravel()
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-12:
                continue
            l0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
            l1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
            l2 = 1 - l0 - l1
            ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not ins.any():
                continue
            w = np.stack([l0[ins], l1[ins], l2[ins]], 1)
            P.append(gy[ins] * res + gx[ins])
            X.append(w @ tri[t])
            N.append(np.repeat(nrm[t][None], ins.sum(), 0))
            O.append(np.full(ins.sum(), oi, np.int32))
    pix = np.concatenate(P)
    pos, nrm, obj = np.concatenate(X), np.concatenate(N).astype(np.float32), np.concatenate(O)
    pix, first = np.unique(pix, return_index=True)       # a texel on a shared edge: keep one
    return pix, pos[first], nrm[first], obj[first]


def dilate_fill(img, mask, iters=8):
    """Grow valid pixels (mask) into empty neighbours by averaging (numpy). img (H, W, C) float, mask (H, W) bool."""
    img = img.copy()
    m = mask.copy()
    for _ in range(iters):
        acc = np.zeros_like(img)
        cnt = np.zeros(m.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sm = np.roll(np.roll(m, dy, 0), dx, 1)
            si = np.roll(np.roll(img, dy, 0), dx, 1)
            acc += si * sm[..., None]
            cnt += sm
        new = (~m) & (cnt > 0)
        if not new.any():
            break
        img[new] = acc[new] / cnt[new][:, None]
        m = m | new
    return img, m


def save_rgb_png(path, rgb_bottom_up, srgb=True):
    """rgb (res, res, 3) in [0, 1] in Blender row order -> 8-bit PNG via bpy (sRGB-encoded values expected)."""
    h, w = rgb_bottom_up.shape[:2]
    img = bpy.data.images.new("tmp_save", w, h, alpha=False, float_buffer=False)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(rgb_bottom_up, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
