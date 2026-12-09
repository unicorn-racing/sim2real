"""Figures of the carbon-plate car report (2026-11-25): how the model was made from the photos.

    python scripts/car/fig_carbon_report.py <results dir 2026-11-25-carbon-car> <sim-assets checkout> <out dir>

fig1_measure.png: photo -> numbers (ruler scale, plate outline, axle positions, A-arm). fig2_model.png: the Blender renders of
the assembled USD with wheelbase / track / plate size. fig3_artic.png: the articulation tree and where the mass comes from
(photo / derived / assumed). fig4_isaac.png: Isaac RTX frames in the hall and the driving check. Numbers are read from the
results folder (plate_outline.json, build_report.json, check_v3/check.json, hall_demo/summary.json) and the sim-assets spec.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

R, ASSETS, OUT = (os.path.abspath(a) for a in sys.argv[1:4])
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ASSETS, "tools", "carbon"))
import carbon_spec as cs  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})


def img(name):
    return np.asarray(Image.open(os.path.join(R, "photos", name)).convert("RGB"))


# ── fig 1: photo -> numbers ─────────────────────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1.0, 1.15])
ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[0, 2])]
tab_ax = fig.add_subplot(gs[1, 2]); tab_ax.axis("off")
po = json.load(open(os.path.join(R, "plate", "plate_outline.json")))
s01, rear_y, cx = 4.186, 422, 613.4
a = ax[0]; a.imshow(img("img01.jpg")); a.set_xlim(150, 1000); a.set_ylim(1900, 300)
outer = np.array(po["outer_mm"])
a.plot(cx + outer[:, 1] * s01, rear_y + (outer[:, 0] - po["x_range_mm"][0]) * s01, "r-", lw=1.2)
for h in po["holes_mm"]:
    h = np.array(h); a.plot(cx + h[:, 1] * s01, rear_y + (h[:, 0] - po["x_range_mm"][0]) * s01, "lime", lw=1.2)
a.annotate("", (930, rear_y), (930, 1782), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(940, 1100, f"{po['length_mm']:.1f} mm", color="yellow", rotation=90, va="center", fontsize=10, weight="bold")
a.annotate("", (320, 1830), (320 + po["width_mm"] * s01, 1830), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(450, 1870, f"{po['width_mm']:.1f} mm", color="yellow", fontsize=10, weight="bold")
a.text(160, 330, "img01 (175 g)\nscale 4.186 px/mm\n(FFT of the 1 mm ticks)\nred: outline, green: holes", color="w",
       fontsize=8, va="top", bbox=dict(fc="k", alpha=0.6))
a.set_title("1) plate: outline + texture from the photo"); a.axis("off")

a = ax[1]; a.imshow(img("img14.jpg")); a.set_xlim(250, 1000); a.set_ylim(1300, 600)
a.plot(675, 825, "o", mfc="none", mec="lime", ms=14, mew=2)
a.axhline(1125, color="r", lw=1.2); a.axhline(1782 - 1628 + 825 - 0, color="none")
a.annotate("", (930, 825), (930, 1125), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(940, 975, "70.7 mm", color="yellow", rotation=90, va="center", weight="bold")
a.text(260, 1115, "front axle = bulkhead centre line", color="r", va="bottom", fontsize=8, bbox=dict(fc="w", alpha=0.7))
a.text(260, 620, "img14 (680 g assembly), 4.243 px/mm\nround hole -> axle 70.7 mm\nhole -> plate end 36.3 mm (img01)\n"
       "=> axle 34.4 mm ahead of the plate", fontsize=8, va="top", color="w", bbox=dict(fc="k", alpha=0.6))
a.set_title("2) front axle position"); a.axis("off")

a = ax[2]; a.imshow(img("img15.jpg")); a.set_xlim(230, 980); a.set_ylim(1600, 700)
a.axhline(900, color="r", lw=1.2); a.axhline(1492, color="lime", lw=1.2)
a.annotate("", (950, 900), (950, 1492), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(958, 1200, "125.0 mm", color="yellow", rotation=90, va="center", weight="bold")
a.text(600, 1480, "big pocket edge (also in img01)", color="g", va="bottom", fontsize=8, bbox=dict(fc="w", alpha=0.8))
a.text(240, 880, "rear axle = bulkhead centre line", color="r", va="bottom", fontsize=8, bbox=dict(fc="w", alpha=0.7))
a.text(240, 710, "img15, 4.739 px/mm; pocket edge -> rear end 159.4 mm (img01)\n=> rear axle 34.4 mm inside the plate\n"
       "wheelbase = 325.6 + 34.4 - 34.4 = 325 mm (+-10)", fontsize=8, va="top", color="w", bbox=dict(fc="k", alpha=0.6))
a.set_title("3) rear axle position"); a.axis("off")

a = ax[3]; a.imshow(img("img19.jpg")); a.set_xlim(120, 1080); a.set_ylim(1250, 700)
a.annotate("", (160, 1180), (1020, 1180), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(520, 1172, "100 mm", color="yellow", weight="bold", va="bottom")
a.annotate("", (140, 790), (140, 1145), arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5))
a.text(128, 970, "41 mm", color="yellow", rotation=90, va="center", ha="right", weight="bold")
a.text(560, 720, "img19 A-arm 25 g, 8.57 px/mm\ntrack = 2 x (40 + 92 + 13) = 290 mm (+-20)\n(inner pivot from the 92 mm bulkhead, img14)",
       fontsize=8, va="top", color="w", bbox=dict(fc="k", alpha=0.6))
a.set_title("4) suspension arm -> track"); a.axis("off")
rows = [("img01", "chassis plate", "175", "325.6 x 140.2 mm, 3.2 mm (from mass)"), ("img03", "centre shaft", "26", "229 mm"),
        ("img04", "motor EZRUN 3665", "303", "36 x 65 mm"), ("img06", "motor mount", "36", "66 x 36 mm"),
        ("img07", "diff mount plate", "45", "74 x 42 mm"), ("img08", "H brackets", "6 x 2", "25 x 40 mm"),
        ("img10", "small block", "1", ""), ("img11", "battery rails", "8 x 2", "90 mm"),
        ("img12/13", "posts, L brackets", "-", "no mass written (3 g assumed)"),
        ("img14", "assembly", "680", "-> gearbox+bulkhead 406 g (derived)"), ("img16/17", "bellcranks", "8, 12", "34 mm arm"),
        ("img19", "lower A-arm", "25", "100 x 41 mm (x4 assumed)")]
t = tab_ax.table(cellText=rows, colLabels=["photo", "part", "g", "measured"], loc="center", cellLoc="left",
                 colWidths=[0.13, 0.27, 0.1, 0.5])
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.45)
tab_ax.set_title("5) the weighed parts (mass written on each photo; sizes from its ruler)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_measure.png"), dpi=110); plt.close(fig)

# ── fig 2: model renders with dimensions ────────────────────────────────────────────────────────────────────────────
br = os.path.join(R, "blender_render_final")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].imshow(Image.open(os.path.join(br, "view_34_chassis.png"))); ax[0].set_title("Blender render of carbon.usda (sensor/compute placeholders hidden)")
v = json.load(open(os.path.join(br, "views_chassis.json")))["top"]
im = Image.open(os.path.join(br, "view_top_chassis.png")); W, H = im.size
ax[1].imshow(im)
to_px = lambda x, y: (W / 2 + x / v["m_per_px"], H / 2 - y / v["m_per_px"])   # noqa: E731
fx, rx, ty = cs.FRONT_X * 1e-3, cs.REAR_X * 1e-3, 0.5 * cs.TRACK * 1e-3
p0, p1 = to_px(rx, -ty - 0.06), to_px(fx, -ty - 0.06)
ax[1].annotate("", p0, p1, arrowprops=dict(arrowstyle="<->", lw=1.4)); ax[1].text(W / 2, p0[1] + 25, f"wheelbase {cs.WHEELBASE:.0f} mm", ha="center")
q0, q1 = to_px(fx + 0.07, -ty), to_px(fx + 0.07, ty)
ax[1].annotate("", q0, q1, arrowprops=dict(arrowstyle="<->", lw=1.4)); ax[1].text(q0[0] + 10, H / 2, f"track\n{cs.TRACK:.0f} mm", va="center")
for name, (x, y), (lx, ly) in [("motor 303 g", (-0.0785, -0.0283), (-0.07, -0.115)), ("battery (assumed)", (-0.017, 0.0355), (-0.02, 0.115)),
                               ("front gearbox", (0.1715, 0), (0.12, 0.06)), ("rear gearbox + spur", (-0.1747, 0), (-0.12, 0.06)),
                               ("servo (assumed)", (0.065, -0.041), (0.06, -0.115)), ("plate: twill + milled pockets", (0.02, -0.05), (0.0, -0.14)),
                               ("motor mount", (-0.116, -0.02), (-0.15, -0.09))]:
    px, py = to_px(x, y); tx, ty_ = to_px(lx, ly)
    ax[1].annotate(name, (px, py), (tx, ty_), color="r", fontsize=8, ha="center", arrowprops=dict(arrowstyle="-", color="r", lw=0.7),
                   bbox=dict(fc="w", alpha=0.8, lw=0))
ax[1].text(20, H - 20, "front ->", fontsize=9, va="bottom"); ax[1].text(W - 20, H - 20, "top view, payload hidden; plate: procedural carbon twill, milled pockets",
                                                                     fontsize=8, ha="right", va="bottom")
ax[1].set_title("top (orthographic)")
ax[2].imshow(Image.open(os.path.join(br, "view_side.png"))); ax[2].set_title("side (orthographic, front to the right)")
for a in ax: a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_model.png"), dpi=110); plt.close(fig)

# ── fig 3: articulation + mass sources ──────────────────────────────────────────────────────────────────────────────
rep = json.load(open(os.path.join(R, "build_report.json")))
fig = plt.figure(figsize=(15, 5.2))
a = fig.add_axes([0.0, 0.0, 0.55, 1.0]); a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 6.2)


def node(x, y, t, c="#dfe8f5", w=1.7):
    a.add_patch(mpatches.FancyBboxPatch((x - w / 2, y - 0.28), w, 0.56, boxstyle="round,pad=0.04", fc=c, ec="k", lw=0.8))
    a.text(x, y, t, ha="center", va="center", fontsize=8)


def edge(x0, y0, x1, y1, t):
    a.annotate("", (x1, y1 + 0.28), (x0, y0 - 0.28), arrowprops=dict(arrowstyle="->", lw=0.9))
    a.text(x1 + 0.05, y1 + 0.62, t, fontsize=7, color="#a03", ha="left", va="center")


bm = rep["bodies"]
node(5, 5.7, f"base_link  {bm['base_link']['mass_kg']:.2f} kg\n(chassis + every sprung part)", "#f7e3c8", w=3.2)
for i, c in enumerate(("fl", "fr", "rl", "rr")):
    x = 1.3 + 2.45 * i
    edge(5, 5.7, x, 4.3, "prismatic z\n+-25 mm, spring")
    node(x, 4.3, f"{c}_hub {bm[c + '_hub']['mass_kg'] * 1000:.0f} g")
    if c[0] == "f":
        edge(x, 4.3, x, 2.9, "revolute z\n+-30 deg (steer)")
        node(x, 2.9, f"{c}_steering {bm[c + '_steering']['mass_kg'] * 1000:.0f} g")
        edge(x, 2.9, x, 1.5, "revolute y (drive)")
    else:
        edge(x, 4.3, x, 1.5, "revolute y (drive)")
    node(x, 1.5, f"{c}_wheel {bm[c + '_wheel']['mass_kg'] * 1000:.0f} g", "#ddd")
a.text(5, 0.5, f"11 bodies, 10 joints, a tree (no loop closures). Total {rep['total_mass_kg']:.3f} kg, "
       f"CoM x {rep['com_car_frame_m'][0] * 1000:+.1f} mm, z {rep['com_car_frame_m'][2] * 1000:+.1f} mm (wheel centre), "
       f"front axle {100 * rep['front_axle_share']:.0f} %", ha="center", fontsize=8)
b = fig.add_axes([0.62, 0.12, 0.36, 0.78])
groups = {"plate + drivetrain\n(photos)": [], "drivetrain\n(derived/assumed)": [], "battery, VESC,\nservo (assumed)": [],
          "sensors + compute\n(assumed)": [], "wheels + corners\n(assumed/photo)": []}
payload = {"upper_deck", "nuc", "mid360", "hokuyo", "camera", "wiring", "sensor_tower"}
for p in cs.PARTS:
    if p["mass"] <= 0:
        continue
    kind = p["src"].split(":")[0]
    if p["body"] != "base_link" or "_arm_inner" in p["name"] or "_shock_top" in p["name"]:
        g = "wheels + corners\n(assumed/photo)"
    elif p["name"] in payload:
        g = "sensors + compute\n(assumed)"
    elif p["name"] in ("battery", "vesc", "servo"):
        g = "battery, VESC,\nservo (assumed)"
    elif kind == "photo":
        g = "plate + drivetrain\n(photos)"
    else:
        g = "drivetrain\n(derived/assumed)"
    groups[g].append((kind, p["mass"]))
col = {"photo": "#2a7", "derived": "#e9a23b", "assumed": "#bbb"}
y = np.arange(len(groups))
for i, (g, items) in enumerate(groups.items()):
    left = 0
    for kind in ("photo", "derived", "assumed"):
        m = sum(v for k, v in items if k == kind)
        if m:
            b.barh(i, m, left=left, color=col[kind]); left += m
    b.text(left + 15, i, f"{left:.0f} g", va="center", fontsize=8)
b.set_yticks(y, list(groups)); b.invert_yaxis(); b.set_xlabel("mass [g]"); b.set_xlim(0, 1700)
b.legend([mpatches.Patch(color=col[k]) for k in col], ["photo (weighed)", "derived", "assumed"], loc="lower right", fontsize=8)
b.set_title("where the 4.34 kg comes from")
fig.savefig(os.path.join(OUT, "fig3_artic.png"), dpi=110); plt.close(fig)

# ── fig 4: Isaac ───────────────────────────────────────────────────────────────────────────────────────────────────
ck = json.load(open(os.path.join(R, "check_v4", "check.json")))
sm = json.load(open(os.path.join(R, "hall_demo_final", "summary.json")))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1, 1, 0.8]})
ax[0].imshow(Image.open(os.path.join(R, "replay_final", "frames", "chase_0020.png"))); ax[0].set_title("Isaac Sim 6.2 RTX, hall v2, chase camera")
ax[1].imshow(Image.open(os.path.join(R, "replay_final", "side.png"))); ax[1].set_title("same lap, side view")
for a_ in ax[:2]: a_.axis("off")
ax[2].axis("off")
t = ck["turns"]
rows = [("mass (PhysX)", f"{ck['total_mass_kg']:.3f} kg"),
        ("rest: base height / sliders", f"{ck['settle']['base_z_m'] * 1000:.1f} mm / {min(ck['settle']['sliders_mm']):+.1f}..{max(ck['settle']['sliders_mm']):+.1f} mm"),
        ("straight 2 m/s: speed, drift", f"{ck['straight']['vx_end']:.3f} m/s, {ck['straight']['heading_drift_deg']:+.2f} deg"),
        ("yaw rate / kinematic, 1-3 m/s", ", ".join(f"{x['yaw_rate'] / x['kinematic_yaw_rate']:.3f}" for x in t)),
        ("roll per m/s^2 at 4 m/s^2", f"{t[-1]['roll_per_ms2_deg']:.3f} deg (SRX car 0.14-0.20)"),
        ("pitch per m/s^2 (brake / accel)", f"{ck['brake']['pitch_per_ms2_deg']:.2f} deg (SRX car 0.16-0.19)"),
        ("hall oval, follower 2 m/s", f"laps {', '.join(str(v) for v in sm['autodrive']['lap_times_s'])} s, contacts {sm['wall_contacts']}")]
tb = ax[2].table(cellText=rows, colLabels=["check (check_car.py, ros2_sim)", "result"], loc="center", cellLoc="left", colWidths=[0.55, 0.6])
tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_isaac.png"), dpi=110); plt.close(fig)
# ── fig 5: the parts cut out of their photos, and the size check on the assembly photos ─────────────────────────────
fig, ax = plt.subplots(1, 2, figsize=(16, 7.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
ax[0].imshow(Image.open(os.path.join(R, "figs", "parts_contact.png"))); ax[0].axis("off")
ax[0].set_title("each part cut out of its photo (OpenCV GrabCut / colour), outline red, holes green")
ov = Image.open(os.path.join(R, "figs", "overlay_final_outlines.png"))
ax[1].imshow(ov.crop((0, 120, ov.width, ov.height - 140))); ax[1].axis("off")
ax[1].set_title("size check: model outlines (red: from photos, magenta: assumed) on the assembly photos, car frame, 10 mm grid")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_parts_overlay.png"), dpi=110); plt.close(fig)
print("figures in", OUT)
