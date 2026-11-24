"""Explanatory figure (3 panels): the mass of the 1/10 car from motor current and battery power.

    cd sysid && ~/miniforge3/envs/imuchal/bin/python fig_mass_from_current.py [--out DIR]

Same runs, masks, filters and fits as actuators.py (`electrical`, `current_vs_accel`, the run list of `main`); the method
is not changed. Before drawing, every recomputed coefficient is printed next to out/actuators.json and must agree to
3 significant digits; otherwise the script stops without drawing (exit 1).
  (a) power balance  v_in*i_in = a*ERPM*i + b*i^2 + c  on the fit samples (ERPM > 3000, motor current > 5 A)
  (b) normal tires: current spent on acceleration, i - (c0 + c1 v + c2 v^2) of the drive / brake fit, against a
  (c) vehicle mass m = m_eff / (1 + k) per tire set, k = rotating inertia / vehicle mass
Writes <out>/mass_from_current.png and <out>/numbers.json. Only reads the repo and the prepared runs.
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True          # importing common / actuators must not leave __pycache__ files in the repo

import numpy as np
from scipy.signal import butter, filtfilt

import actuators as act
import common as C
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo root: s2r_paths
import s2r_paths  # noqa: E402

OUT_DEFAULT = s2r_paths.results("2026-11-12-mass-from-current")   # $SIM2REAL_RESULTS/...
K_RANGE = (0.10, 0.16)       # rotating inertia / mass, range used in the text (README section 4: "inertia 10-16 %")
SCALE_KG = 4.8               # the car on a scale, confirmed by the user on 2026-11-12
STACK_KG = 3.47              # unicorn-racing-stack/stack_master/config/SIM/dynamics.yaml, m
COND_LABEL = {"unsuffixed": "종이테이프", "normal": "normal", "slick": "slick"}   # unsuffixed runs: tires covered with paper tape

# dataviz reference palette (light): series, text ink, chrome, sequential blue ramp (steps 100 ... 700)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#184f95", "#104281", "#0d366b"]


# ----------------------------------------------------------------------------------------------------------------------
# Verbatim copies of actuators.electrical() and actuators.current_vs_accel(). Those functions return only coefficients;
# the copies are line-for-line the same and additionally return the samples the fits were made on (marked "added").
# main() checks that the copies give the same coefficients as the imported originals.
# ----------------------------------------------------------------------------------------------------------------------
def electrical_samples(runs):
    rows = []
    for run in runs:
        d = C.load(run); core = d["core"]
        rows.append(np.c_[-core[:, 0], core[:, 2], core[:, 3], core[:, 4], core[:, 1]])
    erpm, im, iin, vin, duty = np.concatenate(rows).T
    m = (erpm > 3000) & (im > 5)
    A = np.c_[erpm * im, im ** 2, np.ones(len(im))]; co = np.linalg.lstsq(A[m], (vin * iin)[m], rcond=None)[0]; res = (vin * iin)[m] - A[m] @ co
    m2 = erpm > 2000
    A2 = np.c_[erpm, im, np.ones(len(im))]; co2 = np.linalg.lstsq(A2[m2], (duty * vin)[m2], rcond=None)[0]
    out = dict(power_W_per_erpm_A=float(co[0]), i2r_ohm=float(co[1]), p0_W=float(co[2]), power_fit_rms_W=float(res.std()), power_fit_R2=float(1 - res.var() / (vin * iin)[m].var()),
               duty_V_per_erpm=float(co2[0]), duty_V_per_A=float(co2[1]), duty_V0=float(co2[2]), v_in_median=float(np.median(vin)))
    return out, dict(model=A[m] @ co, measured=(vin * iin)[m])                                   # added: fit samples


def current_vs_accel_samples(runs, kc, a_em):
    b, a = butter(2, 5.0 / 100.0)
    S = {c: [] for c in C.CONDS}; per_run = {}
    for run in runs:
        d = C.load(run); t = d["t"]; vx = d["vx_i"]; vy = d["vy_i"]; r = d["r_lp"]; c = C.cond_of(run); vw = d["erpm"] / kc[c]
        ax = np.gradient(filtfilt(b, a, vx), t) - r * vy; cur = filtfilt(b, a, d["cur"])
        m = (vx > 0.8) & (np.abs(r) < 0.4) & (np.abs(vw - vx) < 0.25) & (np.abs(vy) < 0.15)
        X = np.c_[ax, cur, vx][m]; S[c].append(X); per_run[run] = X
    out = {}; samples = {}
    for c in C.CONDS:
        X = np.concatenate(S[c]); ax, cur, vx = X.T
        A = np.c_[ax, np.ones(len(ax)), vx, vx ** 2]
        res = {}
        for nm, mm in (("all", np.ones(len(ax), bool)), ("drive", ax > 0.5), ("brake", ax < -0.5)):
            co = np.linalg.lstsq(A[mm], cur[mm], rcond=None)[0]; e = cur[mm] - A[mm] @ co
            res[nm] = dict(A_per_mps2=float(co[0]), c0=float(co[1]), c1=float(co[2]), c2=float(co[3]), rms_A=float(e.std()), n=int(mm.sum()))
        F_em = a_em * kc[c]                                     # N per A (electromagnetic, before driveline losses)
        md, mb = F_em * res["drive"]["A_per_mps2"], F_em * res["brake"]["A_per_mps2"]     # (m+mw)/eta and (m+mw)*eta
        res.update(F_em_N_per_A=float(F_em), m_eff_over_eta=float(md), m_eff_times_eta=float(mb), m_eff=float(np.sqrt(md * mb)), eta=float(np.sqrt(mb / md)))
        out[c] = res
        samples[c] = dict(ax=ax, cur=cur, vx=vx)                                                   # added: fit samples
    return out, samples


# ----------------------------------------------------------------------------------------------------------------------
def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, prefix + k + ".")
        else:
            yield prefix + k, v


def agree3(x, ref):
    """Agreement to 3 significant digits: same value printed with 3 significant digits, or within half a unit of the
    third digit. Sample and run counts must be identical."""
    if isinstance(ref, int):
        return int(x) == ref
    return f"{x:.3g}" == f"{ref:.3g}" or abs(x - ref) <= 5e-4 * abs(ref)


def compare(rows):
    print(f"\n{'quantity':52s} {'recomputed':>17s} {'actuators.json':>17s} {'rel. diff':>10s}  3 sig.")
    bad = []
    for key, x, ref in rows:
        rel = abs(x - ref) / abs(ref) if ref else abs(x - ref)
        ok = agree3(x, ref)
        print(f"{key:52s} {x:17.10g} {ref:17.10g} {rel:10.1e}  {'ok' if ok else 'DIFFERENT'}")
        if not ok:
            bad.append(key)
    return bad


def pairs(section, new, ref):
    """(name, recomputed, reference) for every leaf of `new`, looked up by key in `ref` (a missing key raises)."""
    R = dict(flat(ref))
    return [(f"{section}.{k}", v, R[k]) for k, v in flat(new)]


def max_rel(a, b):
    return max(abs(x - y) / max(abs(y), 1e-300) for _, x, y in pairs("", a, b))


# ----------------------------------------------------------------------------------------------------------------------
def draw(path, P, el, cva, S, M, K):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        # NanumGothic has no U+2212 (minus) and no subscript zero, and its superscript two and < > read badly:
        # DejaVu Sans supplies missing glyphs, superscripts, subscripts and comparisons go through mathtext (DejaVu Sans)
        "font.family": ["NanumGothic", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "font.size": 13, "text.color": INK,
        "axes.titlesize": 15, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 12,
        "axes.labelsize": 13, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.frameon": False, "legend.fontsize": 12, "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), dpi=200, layout="constrained", gridspec_kw=dict(width_ratios=[1.05, 1.45, 1.0]))
    fig.get_layout_engine().set(w_pad=0.10, wspace=0.05)
    ring = [pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()]          # surface ring around lines on scatter
    lab = dict(fontsize=12.5, color=INK, zorder=6)
    per_mps2 = r"A/(m/s$^2$)"

    # (a) power balance ------------------------------------------------------------------------------------------------
    ax = axs[0]
    x, y = P["model"], P["measured"]
    lo, hi = 0.0, 50 * np.ceil(max(x.max(), y.max()) / 50)
    hb = ax.hexbin(x, y, gridsize=55, extent=(lo, hi, lo, hi), mincnt=1, norm=LogNorm(vmin=1),
                   cmap=LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE), linewidths=0.2, edgecolors="face", rasterized=True)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.2, zorder=3)
    ax.annotate("y = x", (0.6 * hi, 0.6 * hi), xytext=(-12, 12), textcoords="offset points", rotation=45,
                rotation_mode="anchor", ha="center", va="bottom", fontsize=12, color=INK2)   # parallel to the line, clear of the cloud
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="모델 전력 [W]", ylabel="측정한 배터리 전력 [W]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("① 전력 수지")
    ax.text(0.03, 0.97, r"모델: $a \cdot \mathrm{ERPM} \cdot i + b \cdot i^2 + c$" "\n"
                        f"$a$ = {el['power_W_per_erpm_A']:.6f} W/(ERPM·A)\n"
                        f"$R^2$ = {el['power_fit_R2']:.3f},  rms = {el['power_fit_rms_W']:.1f} W",
            transform=ax.transAxes, ha="left", va="top", fontsize=12.5, linespacing=1.6, color=INK)
    cax = ax.inset_axes([0.52, 0.11, 0.43, 0.035])
    cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
    ticks = [t for t in (1, 10, 100, 1000, 10000) if t <= hb.get_array().max()]
    cb.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    cb.minorticks_off(); cb.outline.set_visible(False)
    cax.tick_params(labelsize=10.5, length=2, color=AXIS, labelcolor=INK2)
    cax.xaxis.set_label_position("top")
    cb.set_label(f"칸당 샘플 수 (전체 {len(x):,}개)", fontsize=11, color=INK2, labelpad=4)

    # (b) current for acceleration, normal tires -----------------------------------------------------------------------
    ax = axs[1]
    s, f = S["normal"], cva["normal"]
    kd, kb = f["drive"]["A_per_mps2"], f["brake"]["A_per_mps2"]; k0 = np.sqrt(kd * kb)
    pts = {}
    for nm, col, mm in (("drive", ORANGE, s["ax"] > 0.5), ("brake", BLUE, s["ax"] < -0.5)):
        c = f[nm]; a_, v_ = s["ax"][mm], s["vx"][mm]
        pts[nm] = np.c_[a_, s["cur"][mm] - (c["c0"] + c["c1"] * v_ + c["c2"] * v_ ** 2)]
        ax.scatter(*pts[nm].T, s=3, color=col, alpha=0.2, linewidths=0, rasterized=True, zorder=2)
    a_lo, a_hi = pts["brake"][:, 0].min(), pts["drive"][:, 0].max()
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1); ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.plot([a_lo, a_hi], [k0 * a_lo, k0 * a_hi], color=INK2, lw=1.5, ls=(0, (5, 3)), zorder=4)
    ax.plot([0, a_hi], [0, kd * a_hi], color=ORANGE, lw=2.2, solid_capstyle="round", path_effects=ring, zorder=5)
    ax.plot([a_lo, 0], [kb * a_lo, 0], color=BLUE, lw=2.2, solid_capstyle="round", path_effects=ring, zorder=5)
    ax.set_xlim(a_lo - 0.6, a_hi + 0.6); ax.set_ylim(k0 * a_lo - 10, kd * a_hi + 12)
    hd = [Line2D([], [], ls="", marker="o", ms=7, color=ORANGE, mec="white", mew=1.0, label=f"가속 샘플 ($a > 0.5$, {f['drive']['n']:,}개)"),
          Line2D([], [], ls="", marker="o", ms=7, color=BLUE, mec="white", mew=1.0, label=f"감속 샘플 ($a < -0.5$, {f['brake']['n']:,}개)")]
    ax.legend(handles=hd, loc="upper left", handletextpad=0.3, borderaxespad=0.3, labelcolor=INK2)
    ax.set_xlabel(r"종방향 가속도 $a$ [m/s$^2$]")
    ax.set_ylabel(r"가속에 든 전류  $i - (c_0 + c_1 v + c_2 v^2)$ [A]")
    ax.set_title("② 가속과 감속에 든 전류 (normal 타이어)")

    # (c) mass per tire set ---------------------------------------------------------------------------------------------
    ax = axs[2]
    xs = np.arange(len(C.CONDS))
    mid = np.array([M[c]["0.103"] for c in C.CONDS])
    m_lo = np.array([M[c]["0.16"] for c in C.CONDS]); m_hi = np.array([M[c]["0.10"] for c in C.CONDS])
    halo = [pe.Stroke(linewidth=7, foreground="white"), pe.Normal()]          # hides the 3.5 kg gridline next to 3.47 kg
    ax.axhline(SCALE_KG, color=INK2, lw=1.3, zorder=2, path_effects=halo)
    ax.axhline(STACK_KG, color=MUTED, lw=1.3, zorder=2, path_effects=halo)
    # range for k = 0.10 ... 0.16; only the k = 0.16 end gets a cap, the k = 0.10 end lies under the point
    ax.vlines(xs, m_lo, m_hi, color=BLUE, lw=2.0, zorder=3)
    ax.hlines(m_lo, xs - 0.07, xs + 0.07, color=BLUE, lw=2.0, zorder=3)
    ax.plot(xs, mid, ls="", marker="o", ms=9, color=BLUE, mec="white", mew=1.6, zorder=4)
    ax.set_xlim(-0.75, 2.6); ax.set_ylim(3.0, 6.0)
    ax.set_xticks(xs, [COND_LABEL[c] for c in C.CONDS]); ax.tick_params(axis="x", length=0, labelsize=13, labelcolor=INK)
    ax.grid(axis="x", visible=False)
    ax.set_yticks(np.arange(3.0, 6.01, 0.5))
    ax.text(-0.7, SCALE_KG + 0.03, f"저울 (사용자 확인)\n{SCALE_KG:.1f} kg", ha="left", va="bottom", linespacing=1.3, **lab)
    ax.text(-0.7, STACK_KG + 0.03, f"스택 설정 (dynamics.yaml)\n{STACK_KG:.2f} kg", ha="left", va="bottom", linespacing=1.3, **lab)
    ax.text(-0.7, 5.96, r"점: $m = m_\mathrm{eff}\,/\,(1 + k)$,  " f"$k$ = {K['0.103']['k']:.3f}\n"
                        f"막대: $k$ = {K_RANGE[0]:.2f} – {K_RANGE[1]:.2f}\n"
                        r"$k$ = 회전부 등가 질량 / 차량 질량",
            ha="left", va="top", fontsize=11.5, color=INK2, linespacing=1.6)
    ax.set_xlabel("타이어")
    ax.set_ylabel("무게 [kg]")
    ax.set_title("③ 추정한 무게")

    # labels of (b) are placed in measured empty regions: settle the layout first, then freeze it
    fig.canvas.draw()
    fig.set_layout_engine("none")
    R = fig.canvas.get_renderer()
    ax = axs[1]
    ax.annotate(f"가속: {kd:.1f} {per_mps2}", (a_hi, kd * a_hi), xytext=(0, 7), textcoords="offset points",
                ha="right", va="bottom", **lab)                                     # above the top end of the drive line
    a1 = a_lo + 0.6
    ax.annotate(f"손실이 없을 때: {k0:.1f} {per_mps2}", (a1, k0 * a1), xytext=(4, -9), textcoords="offset points",
                ha="left", va="top", **lab)                                         # under the lower end of the dashed line
    # brake: in the empty wedge between the brake band and the a axis, as far left as the axes allow
    t = ax.text(0, 0, f"감속: {kb:.1f} {per_mps2}", ha="left", va="bottom", **lab)
    bb = t.get_window_extent(R); inv = ax.transData.inverted()
    left = inv.transform((ax.bbox.x0 + 12, 0))[0]
    w, h = inv.transform((bb.x1, bb.y1)) - inv.transform((bb.x0, bb.y0))
    pb = pts["brake"]; near = (pb[:, 0] >= left) & (pb[:, 0] <= left + w + 0.3)
    t.set_position((left, pb[near, 1].max() + 3.0))

    fig.savefig(path, dpi=200)
    return layout_problems(fig, R, axs, hb, pts)


def layout_problems(fig, R, axs, hb, pts):
    """Text boxes that overlap each other, and labels that lie on data, markers or drawn lines (display space).
    A rotated label is tested with its rotated outline, all other texts with their boxes."""
    from matplotlib.path import Path

    def outline(t):
        b = t.get_window_extent(R)
        rot = t.get_rotation() % 360
        if not rot:
            return Path([(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1), (b.x0, b.y0)], closed=True)
        t.set_rotation(0); b = t.get_window_extent(R); t.set_rotation(rot)          # unrotated box, same anchor
        ox = {"left": b.x0, "center": (b.x0 + b.x1) / 2, "right": b.x1}[t.get_ha()]
        oy = {"bottom": b.y0, "center": (b.y0 + b.y1) / 2, "top": b.y1}.get(t.get_va(), b.y0)
        c, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        Q = np.array([(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1), (b.x0, b.y0)]) - (ox, oy)
        return Path(Q @ np.array([[c, s_], [-s_, c]]) + (ox, oy), closed=True)

    def drawn(t, ax, axis):                     # tick labels of ticks outside the view limits are not drawn
        b = t.get_window_extent(R)
        return ax.bbox.x0 - 2 <= (b.x0 + b.x1) / 2 <= ax.bbox.x1 + 2 if axis == "x" else ax.bbox.y0 - 2 <= (b.y0 + b.y1) / 2 <= ax.bbox.y1 + 2

    every = [a for ax in fig.axes for a in [ax] + list(ax.child_axes)]
    texts = []
    for ax in every:
        texts += [ax._left_title, ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        texts += [t for t in ax.get_xticklabels() if drawn(t, ax, "x")] + [t for t in ax.get_yticklabels() if drawn(t, ax, "y")]
        if ax.get_legend():
            texts += list(ax.get_legend().get_texts())
    texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(R).padded(1) for t in texts]
    out = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]) and boxes[i].width and boxes[j].width:
                out.append(f"text overlap: {texts[i].get_text()!r} / {texts[j].get_text()!r}")

    def dense(xy, n=400):                                  # display points along a polyline
        xy = np.asarray(xy, float)
        return np.concatenate([np.linspace(xy[k], xy[k + 1], n) for k in range(len(xy) - 1)])

    for ax in axs:
        T = ax.transData
        geo = []
        if ax is axs[0]:
            geo.append(T.transform(hb.get_offsets()))      # centres of the drawn hexagons
        if ax is axs[1]:
            geo.append(T.transform(np.concatenate([pts["drive"], pts["brake"]])))
        for ln in ax.lines:
            if ln.get_transform() is not T:                # axhline / axvline (reference lines; labels sit beside them)
                continue
            xy = T.transform(ln.get_xydata())
            if ln.get_linestyle() in ("None", "", " "):    # markers only: a ring of points at the marker edge
                r = ln.get_markersize() / 2 * fig.dpi / 72; ang = np.linspace(0, 2 * np.pi, 24)
                geo += [p + r * np.c_[np.cos(ang), np.sin(ang)] for p in xy] + [xy]
            else:
                geo.append(dense(xy))
        for col in ax.collections:                         # vlines / hlines of panel (c)
            for seg in getattr(col, "get_segments", lambda: [])():
                if len(seg) > 1:
                    geo.append(dense(T.transform(seg)))
        G = np.concatenate(geo) if geo else np.zeros((0, 2))
        items = [(t.get_text(), outline(t)) for t in ax.texts]
        if ax.get_legend():
            b = ax.get_legend().get_window_extent(R)
            items.append(("legend", Path([(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1), (b.x0, b.y0)], closed=True)))
        for name, poly in items:
            inside = poly.contains_points(G)
            if inside.any():
                out.append(f"label on data/lines in {ax.get_title(loc='left')!r}: {name!r} ({inside.sum()} points)")
    return out


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    J = json.load(open(os.path.join(C.OUT, "actuators.json")))
    V = json.load(open(os.path.join(C.OUT, "vehicle_params.json")))
    U = json.load(open(os.path.join(C.OUT, "uncertainty.json")))
    runs = [r for r in C.all_runs() if C.kind_of(r) != "excluded"]                 # as in actuators.main()
    print(f"{len(runs)} runs:", " ".join(runs))
    kc = {c: J["erpm_per_mps"][c]["median"] for c in C.CONDS}                       # ERPM per m/s = the medians in actuators.json

    # recompute
    erpm_gain, _ = act.erpm_gain(runs)                                              # imported: only for the check
    el, P = electrical_samples(runs)
    cva, S = current_vs_accel_samples(runs, kc, el["power_W_per_erpm_A"])          # a_em from the fresh fit, as in main()

    # the verbatim copies must reproduce the imported originals
    d_el = max_rel(el, act.electrical(runs)); d_cva = max_rel(cva, act.current_vs_accel(runs, kc, el["power_W_per_erpm_A"]))
    print(f"copies vs. imported actuators.electrical / current_vs_accel: max rel. diff {d_el:.1e} / {d_cva:.1e}")
    if max(d_el, d_cva) > 1e-9:
        sys.exit("the copied functions do not reproduce actuators.py: not drawing")

    rows = pairs("erpm_per_mps", erpm_gain, J["erpm_per_mps"]) + pairs("electrical", el, J["electrical"]) \
        + pairs("current_vs_accel", cva, J["current_vs_accel"])
    bad = compare(rows)
    if bad:
        print(f"\n{len(bad)} values do not agree to 3 significant digits with out/actuators.json: {bad}")
        sys.exit("not drawing")
    print(f"\nall {len(rows)} values agree with out/actuators.json to 3 significant digits")

    # mass: m = m_eff / (1 + k)
    kb_ = U["drivetrain (command-mode fit)"]["dr_mw"]
    K = {"0.103": dict(k=V["model"]["drivetrain"]["wheel_inertia_over_m"], source="vehicle_params.json model.drivetrain.wheel_inertia_over_m (command-mode fit)"),
         "0.135": dict(k=kb_["boot_mean"], source=f"uncertainty.json drivetrain (command-mode fit) dr_mw boot_mean, std {kb_['boot_std']:.4f}, n_boot {kb_['n_boot']}"),
         "0.16": dict(k=K_RANGE[1], source="upper end of the range used in the text (0.10-0.16)"),
         "0.10": dict(k=K_RANGE[0], source="lower end of the range used in the text (0.10-0.16)")}
    M = {c: {key: cva[c]["m_eff"] / (1 + v["k"]) for key, v in K.items()} for c in C.CONDS}
    m_eff_mean = float(np.mean([cva[c]["m_eff"] for c in C.CONDS])); m_mean = m_eff_mean / (1 + K["0.103"]["k"])
    ref_mean = V["actuator_analysis"]["mass_estimate"]["mass_kg"]
    print(f"\n{'tire set':12s} {'F [N/A]':>8s} {'drive':>6s} {'brake':>6s} {'no loss':>7s} {'m_eff':>6s} {'eta':>6s}   m [kg] for k = "
          + " / ".join(f"{v['k']:.4f}" for v in K.values()))
    for c in C.CONDS:
        x = cva[c]
        print(f"{c:12s} {x['F_em_N_per_A']:8.4f} {x['drive']['A_per_mps2']:6.3f} {x['brake']['A_per_mps2']:6.3f} "
              f"{np.sqrt(x['drive']['A_per_mps2'] * x['brake']['A_per_mps2']):7.3f} {x['m_eff']:6.3f} {x['eta']:6.3f}   "
              + " / ".join(f"{M[c][key]:.3f}" for key in K))
    print(f"mean of the three m_eff {m_eff_mean:.4f} kg -> m = {m_mean:.4f} kg (vehicle_params.json mass_estimate.mass_kg {ref_mean:.4f})")

    os.makedirs(args.out, exist_ok=True)
    tire = {}
    for c in C.CONDS:
        x = cva[c]
        tire[c] = dict(
            label=COND_LABEL[c], erpm_per_mps=kc[c], F_N_per_A=x["F_em_N_per_A"],
            drive={k: x["drive"][k] for k in ("A_per_mps2", "c0", "c1", "c2", "n", "rms_A")},
            brake={k: x["brake"][k] for k in ("A_per_mps2", "c0", "c1", "c2", "n", "rms_A")},
            no_loss_A_per_mps2=float(np.sqrt(x["drive"]["A_per_mps2"] * x["brake"]["A_per_mps2"])),
            m_eff_over_eta_kg=x["m_eff_over_eta"], m_eff_times_eta_kg=x["m_eff_times_eta"],
            m_eff_kg=x["m_eff"], eta=x["eta"], m_kg=M[c])
    numbers = dict(
        about="Mass of the 1/10 car from motor current and battery power; recomputed with the masks/filters/fits of "
              "sysid/actuators.py by sysid/fig_mass_from_current.py. Current regression i = c_a*a + c0 + c1*v + c2*v^2, "
              "drive a > 0.5, brake a < -0.5 m/s^2; m_eff = F*sqrt(drive*brake), eta = sqrt(brake/drive), m = m_eff/(1+k).",
        inputs=[os.path.join(C.PREP, "<run>.npz"), os.path.join(C.OUT, "actuators.json"), os.path.join(C.OUT, "vehicle_params.json"),
                os.path.join(C.OUT, "uncertainty.json")],
        runs=runs,
        power_fit=dict(model="v_in*i_in = a*ERPM*i + b*i^2 + c", samples="VESC core rows, ERPM > 3000 and motor current > 5 A",
                       a_W_per_erpm_A=el["power_W_per_erpm_A"], b_ohm=el["i2r_ohm"], c_W=el["p0_W"],
                       R2=el["power_fit_R2"], rms_W=el["power_fit_rms_W"], n=int(len(P["model"]))),
        k_rotating_inertia_over_mass=K,
        tire_sets=tire,
        mean_over_tire_sets=dict(m_eff_kg=m_eff_mean, m_kg_k_0103=m_mean),
        references_kg=dict(scale_user_confirmed=SCALE_KG, stack_dynamics_yaml=STACK_KG),
        check=dict(n_values_compared=len(rows), all_agree_3_significant_digits=True,
                   max_rel_diff_vs_actuators_json=max(abs(x - r) / abs(r) for _, x, r in rows if r),
                   max_rel_diff_copies_vs_imported_functions=max(d_el, d_cva)))
    with open(os.path.join(args.out, "numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=1, ensure_ascii=False)

    # draw; a missing glyph (empty box) or a font fallback shows up as a matplotlib warning / log record
    import logging
    import warnings

    class Grab(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO); self.msgs = []

        def emit(self, rec):
            self.msgs.append(rec.getMessage())
    grab = Grab(); logging.getLogger("matplotlib").addHandler(grab)
    png = os.path.join(args.out, "mass_from_current.png")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problems = draw(png, P, el, cva, S, M, K)
    msgs = [str(w.message) for w in caught] + grab.msgs
    problems += [f"font: {m}" for m in msgs if any(s in m.lower() for s in ("glyph", "dummy", "not found"))]
    for m in msgs:
        if "font weight" in m:      # e.g. DejaVu Sans (fallback only) has no semibold: not a missing glyph
            print("note:", m)
    print("wrote", png, "and numbers.json")
    print("layout check:", "no overlapping text, no label on data" if not problems else "")
    for p_ in problems:
        print("   ", p_)


if __name__ == "__main__":
    main()
