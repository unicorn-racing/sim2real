#!/usr/bin/env python3
"""Summary tables and figure of the ``extract_bags.py`` output (Mid-360 and Hokuyo statistics, all runs).

Output in ``--out``: ``extract_summary.json``, ``extract_summary.png``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.extract, "runs", "*.npz")))
    acc = {k: [] for k in ("n", "n_zero", "n_line", "t_last", "backjump", "pkt_us", "pkt_rms", "pkt_overlap",
                           "dt_period")}
    H = {}
    sc_int_hist = np.zeros(4097, np.int64)
    sc_noret = []
    sc_period, sc_ninf = [], 0
    for f in files:
        D = np.load(f)
        n = D["mid_n"]; acc["n"].append(n); acc["n_zero"].append(D["mid_n_zero"])
        acc["n_line"].append(D["mid_n_line"]); acc["t_last"].append(D["mid_t_last_ms"])
        acc["backjump"].append(D["mid_n_backjump"]); acc["pkt_us"].append(D["mid_pkt_us"])
        acc["pkt_rms"].append(D["mid_pkt_resid_rms_us"]); acc["pkt_overlap"].append(D["mid_pkt_overlap"])
        acc["dt_period"].append(np.diff(D["mid_t_header"]))
        for k in ("mid_dt_hist", "mid_az_hist", "mid_el_hist", "mid_r_hist", "mid_refl_hist", "mid_tag_counts",
                  "mid_az_hist_zero", "mid_el_hist_zero", "mid_azel_hist"):
            H[k] = H.get(k, 0) + D[k].astype(np.int64).sum(0)
        for k in ("edges_az", "edges_el", "edges_r", "edges_dt_us"):
            H[k] = D[k]
        I = D["scan_intensities"]; Rr = D["scan_ranges"]
        sc_int_hist += np.bincount(np.minimum(I.ravel(), 4096), minlength=4097)
        noret = Rr > 60
        sc_noret.append(noret.mean(0))
        sc_period.append(np.diff(D["scan_t_header"]))
        sc_ninf += int((~np.isfinite(Rr)).sum())
        sc_meta = json.loads(str(D["scan_meta_json"]))
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    nz = cat["n_zero"] / cat["n"]
    tags = H["mid_tag_counts"]
    tag_tot = tags.sum()
    out = {
        "runs": len(files), "frames": int(len(cat["n"])),
        "mid360": {
            "points_per_frame_p1_p50_p99": np.percentile(cat["n"], [1, 50, 99]).tolist(),
            "points_per_frame_mean": float(cat["n"].mean()),
            "points_per_frame_values": {int(v): int(c) for v, c in zip(*np.unique(cat["n"], return_counts=True))
                                        if c > 0.001 * len(cat["n"])},
            "points_per_line_mean": cat["n_line"].mean(0).tolist(),
            "no_return_fraction_mean_p5_p95": [float(nz.mean())] + np.percentile(nz, [5, 95]).tolist(),
            "frame_period_ms_p1_p50_p99": (np.percentile(cat["dt_period"], [1, 50, 99]) * 1e3).tolist(),
            "frame_span_ms_p1_p50_p99": np.percentile(cat["t_last"], [1, 50, 99]).tolist(),
            "point_spacing_us_mode_values": [float(H["edges_dt_us"][i]) for i in np.argsort(-H["mid_dt_hist"])[:2]],
            "point_spacing_us_mean_in_packet": float(
                (H["mid_dt_hist"] * (H["edges_dt_us"][:-1] + 0.064)).sum() / H["mid_dt_hist"].sum()),
            "packet_points": 96, "packet_start_slope_us_p50": float(np.nanmedian(cat["pkt_us"])),
            "packet_start_resid_rms_us_p50_p95": np.nanpercentile(cat["pkt_rms"], [50, 95]).tolist(),
            "packets_overlapping_previous_per_frame_p50": float(np.median(cat["pkt_overlap"])),
            "backward_time_jumps_per_frame_p50": float(np.median(cat["backjump"])),
            "tag_share": {int(t): float(tags[t] / tag_tot) for t in np.flatnonzero(tags) if tags[t] / tag_tot > 1e-4},
            "elevation_valid_deg_p0.1_p1_p50_p99_p99.9": [float(np.interp(q, np.cumsum(H["mid_el_hist"]) /
                                                                         H["mid_el_hist"].sum(), H["edges_el"][1:]))
                                                         for q in (0.001, 0.01, 0.5, 0.99, 0.999)],
            "reflectivity_valid_p5_p50_p95": [int(np.searchsorted(np.cumsum(H["mid_refl_hist"]) /
                                                                 H["mid_refl_hist"].sum(), q)) for q in (0.05, 0.5, 0.95)],
            "reflectivity_share_ge_150": float(H["mid_refl_hist"][150:].sum() / H["mid_refl_hist"].sum()),
            "range_valid_m_p1_p50_p99": [float(np.interp(q, np.cumsum(H["mid_r_hist"]) / H["mid_r_hist"].sum(),
                                                         H["edges_r"][1:])) for q in (0.01, 0.5, 0.99)],
            "no_return_share_by_elevation_bin": {
                f"{H['edges_el'][i]:.0f}": float(H["mid_el_hist_zero"][i] / max(1, H["mid_el_hist_zero"][i] +
                                                                                 H["mid_el_hist"][i]))
                for i in range(len(H["mid_el_hist"]))},
        },
        "hokuyo": {
            "scan_meta": sc_meta, "has_intensities": True, "nonfinite_ranges": sc_ninf,
            "scan_period_ms_p1_p50_p99": (np.percentile(np.concatenate(sc_period), [1, 50, 99]) * 1e3).tolist(),
            "intensity_all_beams_p5_p50_p95_max": [int(np.searchsorted(np.cumsum(sc_int_hist) / sc_int_hist.sum(), q))
                                                    for q in (0.05, 0.5, 0.95)] + [int(np.flatnonzero(sc_int_hist).max())],
            "intensity_zero_share": float(sc_int_hist[0] / sc_int_hist.sum()),
            "no_return_share_mean": float(np.mean(np.concatenate(sc_noret))),
        },
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "extract_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "extract_hist_all_runs.npz"), **H,
                        hokuyo_intensity_hist=sc_int_hist, hokuyo_noreturn_by_beam=np.mean(sc_noret, axis=0))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    e = H["edges_el"]; c = 0.5 * (e[1:] + e[:-1])
    ax[0, 0].plot(c, H["mid_el_hist"] / H["mid_el_hist"].sum(), label="returns")
    ax[0, 0].plot(c, H["mid_el_hist_zero"] / H["mid_el_hist"].sum(), label="no return (interp. direction)")
    ax[0, 0].set_xlabel("elevation in livox_frame [deg]"); ax[0, 0].legend(); ax[0, 0].set_title("Mid-360 elevation, all frames")
    e = H["edges_az"]; c = 0.5 * (e[1:] + e[:-1])
    ax[0, 1].plot(c, H["mid_az_hist"] / H["mid_az_hist"].sum(), label="returns")
    ax[0, 1].plot(c, H["mid_az_hist_zero"] / H["mid_az_hist"].sum(), label="no return")
    ax[0, 1].set_xlabel("azimuth in livox_frame [deg]"); ax[0, 1].legend(); ax[0, 1].set_title("Mid-360 azimuth")
    ax[0, 2].hist(cat["n"], bins=60, color="0.3"); ax[0, 2].set_xlabel("points per frame (incl. no-return)")
    ax[0, 2].set_title(f"no-return share {nz.mean() * 100:.1f} %")
    ax[1, 0].semilogy(np.arange(256), H["mid_refl_hist"] / H["mid_refl_hist"].sum())
    ax[1, 0].set_xlabel("Mid-360 reflectivity (valid points)")
    ax[1, 1].semilogy(np.arange(4097), sc_int_hist / sc_int_hist.sum())
    ax[1, 1].set_xlabel("Hokuyo intensity (all beams)")
    ax[1, 2].imshow(H["mid_azel_hist"].T, origin="lower", aspect="auto",
                    extent=[-180, 180, -9, 53]); ax[1, 2].set_xlabel("azimuth [deg]"); ax[1, 2].set_ylabel("elevation [deg]")
    ax[1, 2].set_title("Mid-360 returns, azimuth x elevation")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "extract_summary.png"), dpi=100)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
