#!/usr/bin/env python3
"""Extract Mid-360 and Hokuyo data from the 2026-11-11 ROS1 bags (plan section 6, step C1).

Reads ``~/Dataset/Learning_based_io/<seq>/<run>.bag`` (read only) and writes one npz per run:

Mid-360 ``/livox/lidar`` (sensor_msgs/PointCloud2 from livox_ros_driver2, 26-byte points:
x, y, z, intensity float32; tag, line uint8; timestamp float64 absolute ns):

* per frame, all frames: header / bag time, point count, no-return count (x = y = z = 0), counts per
  line, tag value counts, first / last point time offset, number of backward time jumps (the driver
  emits 96-point packets out of time order), histograms of the intra-packet point spacing,
  azimuth, elevation, azimuth x elevation, range and reflectivity (valid points), and azimuth /
  elevation histograms of the no-return points (their direction interpolated in time along their
  laser line from the neighbouring valid points);
* packet timing: per frame a straight-line fit of the 96-point packet start stamps against the
  packet index (slope, rms / max residual) and the number of packets that start before the
  previous one ends;
* full points of every ``--every``-th frame (raw message order): xyz float32, reflectivity uint8,
  tag uint8, line uint8, time offset from the header stamp uint32 ns.

Hokuyo ``/scan`` (sensor_msgs/LaserScan): ranges float32 and intensities uint16 of every scan with
header and bag times.

``--pattern-run RUN --pattern-frames N`` also writes ``pattern_<run>.npz`` with the exact per-point
(azimuth, elevation, time offset, line, valid) sequence of N consecutive frames, in message order, for
the simulator to replay the real scan pattern (plan C2).

Run with the tools env (rosbags, numpy). CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

DATA = os.path.expanduser("~/Dataset/Learning_based_io")
PT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"),
                     ("tag", "u1"), ("line", "u1"), ("ts", "<f8")])
EXPECTED_FIELDS = [("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7),
                   ("tag", 16, 2), ("line", 17, 2), ("timestamp", 18, 8)]

AZ_EDGES = np.linspace(-180.0, 180.0, 73)        # 5 deg
EL_EDGES = np.arange(-9.0, 54.0, 1.0)            # 1 deg, -9 .. 53
AZ2_EDGES = np.linspace(-180.0, 180.0, 37)       # 10 deg
EL2_EDGES = np.arange(-9.0, 55.0, 2.0)           # 2 deg
R_EDGES = np.arange(0.0, 25.25, 0.25)            # 0.25 m, last bin open
DT_EDGES = np.arange(0.0, 12.8 + 0.128, 0.128)   # us, float64 timestamps are quantised to 0.256 us


def runs_list(include_damaged: bool = False) -> list[tuple[str, str]]:
    out = []
    for seq in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, seq)
        if not os.path.isdir(d) or seq in ("calibration", "config", "track"):
            continue
        if seq == "damaged" and not include_damaged:
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".bag"):
                out.append((seq, f[:-4]))
    return out


def _typestore():
    from rosbags.typesys import Stores, get_typestore
    return get_typestore(Stores.ROS1_NOETIC)


def fill_zero_directions(xyz: np.ndarray, line: np.ndarray, valid: np.ndarray):
    """Azimuth / elevation [deg] of every point; for no-return points interpolated along the same
    laser line from the valid neighbours, in message order (azimuth unwrapped).

    Message order is the emission order: consecutive points of a line are 1.2 deg apart across
    packet boundaries too, while sorting by the per-point timestamp scrambles them (the packet
    start stamps jitter and overlap)."""
    r = np.linalg.norm(xyz, axis=1)
    az = np.full(len(xyz), np.nan)
    el = np.full(len(xyz), np.nan)
    az[valid] = np.degrees(np.arctan2(xyz[valid, 1], xyz[valid, 0]))
    el[valid] = np.degrees(np.arcsin(np.clip(xyz[valid, 2] / r[valid], -1, 1)))
    for L in np.unique(line):
        idx = np.where(line == L)[0]
        v = valid[idx]
        if v.sum() < 2 or v.all():
            continue
        tv = idx[v].astype(np.float64)
        azu = np.degrees(np.unwrap(np.radians(az[idx][v])))
        tz = idx[~v].astype(np.float64)
        az_i = np.interp(tz, tv, azu)
        el_i = np.interp(tz, tv, el[idx][v])
        az[idx[~v]] = (az_i + 180.0) % 360.0 - 180.0
        el[idx[~v]] = el_i
    return az, el, r


def extract_run(seq: str, run: str, out_dir: str, every: int, pattern_frames: int) -> dict:
    from rosbags.rosbag1 import Reader
    ts = _typestore()
    path = os.path.join(DATA, seq, run + ".bag")
    t0 = time.time()
    fr = {k: [] for k in ("t_header", "t_bag", "n", "n_zero", "n_line", "tags", "t_first_ms", "t_last_ms",
                          "n_backjump", "dt_hist", "az_hist", "el_hist", "azel_hist", "r_hist", "refl_hist",
                          "az_hist_zero", "el_hist_zero", "max_gap_sorted_us",
                          "pkt_us", "pkt_resid_rms_us", "pkt_resid_max_us", "pkt_overlap")}
    sub = {k: [] for k in ("frame_idx", "n", "xyz", "refl", "tag", "line", "toff_ns")}
    pat = {k: [] for k in ("frame_idx", "n", "az", "el", "toff_ns", "line", "valid", "refl", "range")}
    sc_th, sc_tb, sc_r, sc_i = [], [], [], []
    scan_meta = None
    msgdefs = {}
    fields_ok = True
    with Reader(path) as r:
        conns_l = [c for c in r.connections if c.topic == "/livox/lidar"]
        conns_s = [c for c in r.connections if c.topic == "/scan"]
        for c in conns_l + conns_s:
            msgdefs[c.topic] = {"msgtype": c.msgtype, "md5sum": c.digest, "msgdef": c.msgdef.data}
        k = 0
        for c, tb, raw in r.messages(connections=conns_l + conns_s):
            m = ts.deserialize_ros1(raw, c.msgtype)
            th_ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
            if c.topic == "/scan":
                if scan_meta is None:
                    scan_meta = dict(frame_id=m.header.frame_id, angle_min=float(m.angle_min),
                                     angle_max=float(m.angle_max), angle_increment=float(m.angle_increment),
                                     time_increment=float(m.time_increment), scan_time=float(m.scan_time),
                                     range_min=float(m.range_min), range_max=float(m.range_max),
                                     n_ranges=len(m.ranges), n_intensities=len(m.intensities))
                sc_th.append(th_ns * 1e-9)
                sc_tb.append(tb * 1e-9)
                sc_r.append(np.asarray(m.ranges, dtype=np.float32))
                I = np.asarray(m.intensities, dtype=np.float32)
                sc_i.append(np.clip(np.round(I), 0, 65535).astype(np.uint16))
                continue
            # Mid-360 frame
            if k == 0:
                got = [(f.name, int(f.offset), int(f.datatype)) for f in m.fields]
                fields_ok = got == EXPECTED_FIELDS and m.point_step == 26
                if not fields_ok:
                    raise RuntimeError(f"{run}: unexpected PointCloud2 layout {got} step {m.point_step}")
            a = np.frombuffer(m.data, dtype=PT_DTYPE)
            xyz = np.stack([a["x"], a["y"], a["z"]], axis=1)
            valid = ~((a["x"] == 0) & (a["y"] == 0) & (a["z"] == 0))
            toff = np.round(a["ts"] - float(th_ns)).astype(np.int64)   # ns, quantised to 256 ns
            line = a["line"]
            az, el, rr = fill_zero_directions(xyz, line, valid)
            refl = np.clip(np.round(a["i"]), 0, 255).astype(np.uint8)
            d = np.diff(toff) * 1e-3
            ts_sorted = np.sort(toff)
            fr["t_header"].append(th_ns * 1e-9)
            fr["t_bag"].append(tb * 1e-9)
            fr["n"].append(len(a))
            fr["n_zero"].append(int((~valid).sum()))
            fr["n_line"].append(np.bincount(line, minlength=4)[:4])
            fr["tags"].append(np.bincount(a["tag"], minlength=256))
            fr["t_first_ms"].append(toff.min() * 1e-6)
            fr["t_last_ms"].append(toff.max() * 1e-6)
            fr["n_backjump"].append(int((d < 0).sum()))
            fr["dt_hist"].append(np.histogram(d[d >= 0], bins=DT_EDGES)[0])
            fr["max_gap_sorted_us"].append(float(np.diff(ts_sorted).max() * 1e-3) if len(a) > 1 else 0.0)
            # packets of 96 points: start stamps against a straight line in packet index
            P = len(a) // 96
            if P >= 3:
                tp = toff[:P * 96].reshape(P, 96)
                ps = tp[:, 0] * 1e-3
                A = np.vstack([np.arange(P), np.ones(P)]).T
                coef = np.linalg.lstsq(A, ps, rcond=None)[0]
                res = ps - A @ coef
                fr["pkt_us"].append(coef[0])
                fr["pkt_resid_rms_us"].append(float(np.sqrt(np.mean(res ** 2))))
                fr["pkt_resid_max_us"].append(float(np.abs(res).max()))
                fr["pkt_overlap"].append(int(np.sum(tp[1:, 0] < tp[:-1, -1])))
            else:
                fr["pkt_us"].append(np.nan); fr["pkt_resid_rms_us"].append(np.nan)
                fr["pkt_resid_max_us"].append(np.nan); fr["pkt_overlap"].append(0)
            fr["az_hist"].append(np.histogram(az[valid], bins=AZ_EDGES)[0])
            fr["el_hist"].append(np.histogram(el[valid], bins=EL_EDGES)[0])
            fr["azel_hist"].append(np.histogram2d(az[valid], el[valid], bins=(AZ2_EDGES, EL2_EDGES))[0])
            fr["r_hist"].append(np.histogram(np.minimum(rr[valid], R_EDGES[-1] - 1e-6), bins=R_EDGES)[0])
            fr["refl_hist"].append(np.bincount(refl[valid], minlength=256))
            zf = ~valid & np.isfinite(az)
            fr["az_hist_zero"].append(np.histogram(az[zf], bins=AZ_EDGES)[0])
            fr["el_hist_zero"].append(np.histogram(el[zf], bins=EL_EDGES)[0])
            if k % every == 0:
                sub["frame_idx"].append(k)
                sub["n"].append(len(a))
                sub["xyz"].append(xyz.astype(np.float32))
                sub["refl"].append(refl)
                sub["tag"].append(a["tag"].copy())
                sub["line"].append(line.copy())
                sub["toff_ns"].append(toff.astype(np.uint32))
            if k < pattern_frames:
                o = np.arange(len(a))   # message (= emission) order
                pat["frame_idx"].append(k)
                pat["n"].append(len(a))
                pat["az"].append(az[o].astype(np.float32))
                pat["el"].append(el[o].astype(np.float32))
                pat["toff_ns"].append(toff[o].astype(np.uint32))
                pat["line"].append(line[o].copy())
                pat["valid"].append(valid[o].copy())
                pat["refl"].append(refl[o])
                pat["range"].append(rr[o].astype(np.float32))
            k += 1

    def st(x, dt=None):
        x = np.asarray(x) if not isinstance(x, list) or not x or np.ndim(x[0]) == 0 else np.stack(x)
        return x.astype(dt) if dt is not None else x

    out = {
        "mid_t_header": st(fr["t_header"], np.float64), "mid_t_bag": st(fr["t_bag"], np.float64),
        "mid_n": st(fr["n"], np.int32), "mid_n_zero": st(fr["n_zero"], np.int32),
        "mid_n_line": st(fr["n_line"], np.int32), "mid_tag_counts": st(fr["tags"], np.uint16),
        "mid_t_first_ms": st(fr["t_first_ms"], np.float32), "mid_t_last_ms": st(fr["t_last_ms"], np.float32),
        "mid_n_backjump": st(fr["n_backjump"], np.int16), "mid_dt_hist": st(fr["dt_hist"], np.uint16),
        "mid_max_gap_sorted_us": st(fr["max_gap_sorted_us"], np.float32),
        "mid_pkt_us": st(fr["pkt_us"], np.float32), "mid_pkt_resid_rms_us": st(fr["pkt_resid_rms_us"], np.float32),
        "mid_pkt_resid_max_us": st(fr["pkt_resid_max_us"], np.float32),
        "mid_pkt_overlap": st(fr["pkt_overlap"], np.int16),
        "mid_az_hist": st(fr["az_hist"], np.uint16), "mid_el_hist": st(fr["el_hist"], np.uint16),
        "mid_azel_hist": st(fr["azel_hist"], np.uint16), "mid_r_hist": st(fr["r_hist"], np.uint16),
        "mid_refl_hist": st(fr["refl_hist"], np.uint16),
        "mid_az_hist_zero": st(fr["az_hist_zero"], np.uint16), "mid_el_hist_zero": st(fr["el_hist_zero"], np.uint16),
        "edges_az": AZ_EDGES, "edges_el": EL_EDGES, "edges_az2": AZ2_EDGES, "edges_el2": EL2_EDGES,
        "edges_r": R_EDGES, "edges_dt_us": DT_EDGES,
        "sub_every": np.int32(every), "sub_frame_idx": np.asarray(sub["frame_idx"], np.int32),
        "sub_n": np.asarray(sub["n"], np.int32),
        "sub_xyz": np.concatenate(sub["xyz"]) if sub["xyz"] else np.zeros((0, 3), np.float32),
        "sub_refl": np.concatenate(sub["refl"]) if sub["refl"] else np.zeros(0, np.uint8),
        "sub_tag": np.concatenate(sub["tag"]) if sub["tag"] else np.zeros(0, np.uint8),
        "sub_line": np.concatenate(sub["line"]) if sub["line"] else np.zeros(0, np.uint8),
        "sub_toff_ns": np.concatenate(sub["toff_ns"]) if sub["toff_ns"] else np.zeros(0, np.uint32),
        "scan_t_header": np.asarray(sc_th, np.float64), "scan_t_bag": np.asarray(sc_tb, np.float64),
        "scan_ranges": np.stack(sc_r) if sc_r else np.zeros((0, 1081), np.float32),
        "scan_intensities": np.stack(sc_i) if sc_i else np.zeros((0, 1081), np.uint16),
        "scan_meta_json": np.asarray(json.dumps(scan_meta)),
    }
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    fn = os.path.join(out_dir, "runs", f"{run}.npz")
    np.savez_compressed(fn, **out)
    if pattern_frames > 0 and pat["n"]:
        pfn = os.path.join(out_dir, f"pattern_{run}.npz")
        np.savez_compressed(
            pfn, frame_idx=np.asarray(pat["frame_idx"], np.int32), n=np.asarray(pat["n"], np.int32),
            t_header=out["mid_t_header"][:len(pat["n"])],
            az_deg=np.concatenate(pat["az"]), el_deg=np.concatenate(pat["el"]),
            toff_ns=np.concatenate(pat["toff_ns"]), line=np.concatenate(pat["line"]),
            valid=np.concatenate(pat["valid"]), refl=np.concatenate(pat["refl"]),
            range_m=np.concatenate(pat["range"]),
            note=np.asarray("per frame, points in message order (= emission order; 96-point packets, lines "
                            "0-3 interleaved); az/el in the livox_frame [deg]; for valid=False (no return, "
                            "xyz=0) az/el are interpolated along the same line in message order; toff_ns is "
                            "the recorded per-point stamp minus the header stamp (quantised to 256 ns by the "
                            "float64 ns field; packet starts jitter, so toff is not monotonic)"))
    info = {"run": run, "seq": seq, "frames": len(fr["n"]), "scans": len(sc_th),
            "npz_bytes": os.path.getsize(fn), "sec": time.time() - t0, "msgdefs": msgdefs,
            "scan_meta": scan_meta}
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: all but damaged)")
    ap.add_argument("--every", type=int, default=5, help="keep full points of every N-th frame")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--pattern-runs", nargs="*", default=["slow_1", "fast_normal_1"])
    ap.add_argument("--pattern-frames", type=int, default=100)
    args = ap.parse_args()
    allr = runs_list()
    if args.runs:
        allr = [x for x in runs_list(True) if x[1] in args.runs]
    os.makedirs(args.out, exist_ok=True)
    infos = []
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(extract_run, s, r, args.out, args.every,
                          args.pattern_frames if r in args.pattern_runs else 0): r for s, r in allr}
        for f in as_completed(futs):
            info = f.result()
            print(f"{info['run']}: {info['frames']} frames, {info['scans']} scans, "
                  f"{info['npz_bytes'] / 1e6:.1f} MB, {info['sec']:.0f} s", flush=True)
            infos.append(info)
    infos.sort(key=lambda x: x["run"])
    # message definitions and driver config, once
    meta = {"msgdefs": infos[0]["msgdefs"], "scan_meta": infos[0]["scan_meta"],
            "pointcloud2_fields": EXPECTED_FIELDS, "point_step": 26,
            "runs": [{k: v for k, v in i.items() if k not in ("msgdefs", "scan_meta")} for i in infos],
            "same_msgdef_all_runs": all(i["msgdefs"] == infos[0]["msgdefs"] for i in infos),
            "same_scan_meta_all_runs": all(i["scan_meta"] == infos[0]["scan_meta"] for i in infos)}
    for name in ("MID360_config.json", "static_transforms.launch.xml"):
        with open(os.path.join(DATA, "config", name)) as f:
            meta[name] = f.read()
    with open(os.path.join(args.out, "extract_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("total MB", sum(i["npz_bytes"] for i in infos) / 1e6)


if __name__ == "__main__":
    sys.exit(main())
