"""Markdown tables from scene_spec.json (overall cloud->primitive distances, per-class and per-primitive residuals).

    ~/miniforge3/envs/rsim/bin/python scripts/scene/report_scene_spec.py --spec <results>/scene_spec.json > tables.md
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--top", type=int, default=20)
a = ap.parse_args()
s = json.load(open(a.spec))
f = s["focus_height_m"]


def cm(x):
    return "-" if x is None else f"{100 * x:.1f}"


print("## Frame\n")
fr, ff = s["frames"], s["floor_fit"]
print(f"- floor tilt {fr['floor_tilt_deg']:.3f} deg (dz/dx {ff['slope_dz_dx_mm_per_m']:.1f} mm/m, dz/dy {ff['slope_dz_dy_mm_per_m']:.1f} mm/m in the map frame)")
print(f"- floor normal in map frame {np.round(ff['plane_in_map'][:3], 5).tolist()}, offset {ff['plane_in_map'][3]:.4f} m")
print(f"- floor cell medians (0.5 m) about the plane: p5 {cm(ff['cell_median_residual_m']['p5'])} cm, p95 {cm(ff['cell_median_residual_m']['p95'])} cm; quadratic warp range {cm(ff['quadratic_warp_on_cells_m']['min'])} to {cm(ff['quadratic_warp_on_cells_m']['max'])} cm")
print(f"- dominant wall normal direction (mod 90) {fr['dominant_wall_normal_deg_mod90']:.2f} deg")
w = s.get("wall_vertical_check")
if w:
    print(f"- wall lean (top away from room), large fine walls: median {w['lean_deg_median']:.2f} deg, range {w['lean_deg_range'][0]:.2f} to {w['lean_deg_range'][1]:.2f}, share leaning outward {w['share_leaning_outward']:.2f}")
    for k, v in w["per_side_pairs"].items():
        print(f"  - {k} (into-room azimuths {v['into_room_azimuth_deg'][0]:.0f}/{v['into_room_azimuth_deg'][1]:.0f} deg): leans {v['lean_deg'][0]:.2f} / {v['lean_deg'][1]:.2f} deg -> symmetric outward {v['symmetric_outward_part_deg']:.2f} deg, residual tilt {v['residual_tilt_part_deg']:.2f} deg")

print("\n## Cloud -> nearest primitive surface\n")
print("| points | n | median cm | p95 cm | RMS cm | within 2 cm | within 5 cm | within 10 cm |")
print("|---|---|---|---|---|---|---|---|")
for k, v in s["summary"]["cloud_to_primitives"].items():
    print(f"| {k} | {v['n']} | {cm(v['median_m'])} | {cm(v['p95_m'])} | {cm(v['rms_m'])} | {v['frac_within_2cm']:.3f} | {v['frac_within_5cm']:.3f} | {v['frac_within_10cm']:.3f} |")
pa = s["summary"]["point_assignment"]
print("\nPoint assignment: " + ", ".join(f"{k} {v}" for k, v in pa.items()))

print("\n## Per class (own-point residuals, point-weighted)\n")
rows = {}
for x in s["surfaces"]:
    rows.setdefault(x["class"], []).append(x)
for x in s["objects"]:
    rows.setdefault(x["class"], []).append(x)
print("| class | count | points | area m2 (planes) | median of medians cm | worst p95 cm | point-weighted p95 cm |")
print("|---|---|---|---|---|---|---|")
for c, xs in sorted(rows.items(), key=lambda kv: -sum(x["n_points"] for x in kv[1])):
    n = np.array([x["n_points"] for x in xs])
    med = np.array([x["residual"]["all"]["median_m"] for x in xs])
    p95 = np.array([x["residual"]["all"]["p95_m"] for x in xs])
    area = sum(x.get("area_m2", 0) for x in xs)
    print(f"| {c} | {len(xs)} | {n.sum()} | {area:.0f} | {cm(float(np.median(med)))} | {cm(float(p95.max()))} | {cm(float(np.sum(n * p95) / n.sum()))} |")

print(f"\n## Largest {a.top} planes\n")
print(f"| id | class | pass | area m2 | length x height m | z range m | tilt/lean deg | n | median cm | p95 cm | below {f} m: median / p95 cm | material (suggested) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for x in sorted(s["surfaces"], key=lambda x: -x["area_m2"])[:a.top]:
    r = x["residual"]
    b = r.get("below_focus", {})
    tl = x.get("lean_top_away_from_room_deg", x.get("normal_tilt_from_up_deg") or x.get("normal_tilt_from_vertical_deg"))
    print(f"| {x['id']} | {x['class']} | {x['fit_pass']} | {x['area_m2']:.1f} | {x['length_u_m']:.1f} x {x['length_v_m']:.1f} | {x['z_range_m'][0]:.2f}-{x['z_range_m'][1]:.2f} | "
          f"{tl:.2f} | {x['n_points']} | {cm(r['all']['median_m'])} | {cm(r['all']['p95_m'])} | "
          f"{cm(b.get('median_m')) if b.get('n') else '-'} / {cm(b.get('p95_m')) if b.get('n') else '-'} | {x['material']['suggested']} |")

print("\n## Door candidates\n")
print("| id | wall | width m | confidence | kind | wall cells 0.4-1.9 m | lintel cells | behind | front |")
print("|---|---|---|---|---|---|---|---|---|")
for d in s["door_candidates"]:
    e = d["evidence"]
    print(f"| {d['id']} | {d['wall']} | {d['width_m']:.2f} | {d['confidence']} | {e['kind']} | {e['wall_cells_0.4-1.9m']:.2f} | {e['lintel_wall_cells_2.3-2.8m']:.2f} | {e['behind_cells_0.4-1.9m']:.2f} | {e['front_cells_0.4-1.9m']:.2f} |")

print(f"\n## Objects seen below {f} m (largest 15 by points)\n")
print("| id | class | primitive | size or radius m | z range m | n | median cm | p95 cm |")
print("|---|---|---|---|---|---|---|---|")
vis = [o for o in s["objects"] if o["visible_below_focus"]]
for o in sorted(vis, key=lambda o: -o["n_points"])[:15]:
    if o["primitive"] == "cylinder":
        sz = f"r {o['cylinder']['radius']:.2f}"
        zr = o["cylinder"]["z_range"]
    else:
        sz = " x ".join(f"{v:.2f}" for v in o["box"]["size"])
        zr = [o["box"]["center"][2] - o["box"]["size"][2] / 2, o["box"]["center"][2] + o["box"]["size"][2] / 2]
    r = o["residual"]["all"]
    print(f"| {o['id']} | {o['class']} | {o['primitive']} | {sz} | {zr[0]:.2f}-{zr[1]:.2f} | {o['n_points']} | {cm(r['median_m'])} | {cm(r['p95_m'])} |")
print(f"\nObjects: {len(s['objects'])} total, {len(vis)} reaching below {f} m.")
