"""Real-car bags of 2026-08-07 (~/Dataset/roboracer_ifac_0807, read only) -> one raw npz per run.

Same layout as the 2026-11-11 raw npz of ~/imu_odometry/learn/real_convert.py (keys `ms`, `lvx`, `vimu`, `core`,
`vodom`, `carodom`, `gt`, `scan`, `servo`, `cmd_erpm`, each with `<k>_tb` = bag receive time and `<k>_th` = header stamp;
`scan_meta`, `cols`), so that sysid/prep.py can read it. Additions of this day (new keys, nothing else changes meaning):

  gtbase   /glim_ros/base_odom (85 Hz, GLIM pose of base_link, stack relay)  odom row layout
  gtimu    /glim_ros/imu_odom  (85 Hz, GLIM IMU-rate odometry)              odom row layout
  gtraw    /glim_ros/odom (10 Hz)
  gt       /glim_ros/odom_corrected (10 Hz)  <- the same topic 11-11 used as GT
  gttum    <run>_gt.tum next to the bag (10 Hz): t x y z qx qy qz qw (`gttum_th` = its time column)
  nav      /vesc/high_level/ackermann_cmd_mux/input/nav_1: speed, steering_angle (stack command, header stamp at publish)
  ackout   /vesc/low_level/ackermann_cmd_mux/output: speed, steering_angle
  servo2   /vesc/commands/servo/position
  lap      /lap_data: lap_count, lap_time
  frames   json: frame_id / child_frame_id of the first message of every odometry topic

    ~/miniforge3/envs/rsim/bin/python -I sysid/convert_ifac.py OUTDIR [run ...]

ROS1 bags are read with a sequential parser (one pass over the file, 8 MB buffered reads) and rosbags' deserializer:
rosbags' Reader seeks every chunk index, which takes minutes on the network mount. Never writes next to the bags.
"""
import bz2
import json
import os
import struct
import sys
import time

import numpy as np
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

DS = os.path.expanduser("~/Dataset/roboracer_ifac_0807")
RUNS = {"slow_1": "slow", "mid_1": "mid", "high_1": "high", "high_2": "high", "longterm_1": "longterm",
        "fastmotion_1_outmap": "fastmotion", "fastmotion_2_inmap": "fastmotion", "fastmotion_3_brokenmap": "fastmotion",
        "mapping_1": "mapping"}
G = 9.80665
TOPICS = {
    "/imu/data": "ms", "/livox/imu": "lvx", "/vesc/sensors/imu/raw": "vimu",
    "/vesc/sensors/core": "core", "/vesc/odom": "vodom", "/car_state/odom": "carodom",
    "/glim_ros/odom_corrected": "gt", "/glim_ros/odom": "gtraw", "/glim_ros/imu_odom": "gtimu", "/glim_ros/base_odom": "gtbase",
    "/scan": "scan", "/vesc/sensors/servo_position_command": "servo", "/vesc/commands/motor/speed": "cmd_erpm",
    "/vesc/commands/servo/position": "servo2",
    "/vesc/high_level/ackermann_cmd_mux/input/nav_1": "nav", "/vesc/low_level/ackermann_cmd_mux/output": "ackout",
    "/lap_data": "lap",
}
ODOM = ("vodom", "carodom", "gt", "gtraw", "gtimu", "gtbase")


def _hdr(buf):
    out, i, n = {}, 0, len(buf)
    while i < n:
        (fl,) = struct.unpack_from("<i", buf, i); i += 4
        k, _, v = bytes(buf[i:i + fl]).partition(b"="); i += fl
        out[k] = v
    return out


def read_ros1(path, want):
    """Yield (topic, msgtype, bag_time_s, raw) for the topics in `want`, in file order, and register their types."""
    ts = get_typestore(Stores.ROS1_NOETIC)
    conns = {}

    def conn(h, data):
        cid = struct.unpack("<I", h[b"conn"])[0]
        if cid in conns:
            return
        ch = _hdr(data); typ = ch[b"type"].decode()
        mt = typ.replace("/", "/msg/", 1) if "/msg/" not in typ else typ
        topic = h[b"topic"].decode()
        conns[cid] = (topic, mt)
        if topic in want and mt not in ts.types:
            ts.register(get_types_from_msg(ch[b"message_definition"].decode(), mt))

    def msgs(buf):
        i, n = 0, len(buf)
        while i + 4 <= n:
            (hl,) = struct.unpack_from("<i", buf, i); h = _hdr(buf[i + 4:i + 4 + hl]); i += 4 + hl
            (dl,) = struct.unpack_from("<i", buf, i); data = buf[i + 4:i + 4 + dl]; i += 4 + dl
            op = h[b"op"][0]
            if op == 0x07:
                conn(h, bytes(data))
            elif op == 0x02:
                cid = struct.unpack("<I", h[b"conn"])[0]
                topic, mt = conns[cid]
                if topic in want:
                    sec, nsec = struct.unpack("<II", h[b"time"])
                    yield topic, mt, sec + nsec * 1e-9, bytes(data)

    with open(path, "rb", buffering=8 << 20) as f:
        assert f.read(13).startswith(b"#ROSBAG V2.0")
        index_pos = None
        while True:
            pos = f.tell()
            if index_pos and pos >= index_pos:
                break
            b = f.read(4)
            if len(b) < 4:
                break
            (hl,) = struct.unpack("<i", b); h = _hdr(f.read(hl)); (dl,) = struct.unpack("<i", f.read(4))
            op = h[b"op"][0]
            if op == 0x03:
                index_pos = struct.unpack("<Q", h[b"index_pos"])[0] or None; f.seek(dl, 1)
            elif op == 0x05:
                comp = h[b"compression"].decode(); data = f.read(dl)
                if comp == "lz4":
                    import lz4.frame
                    data = lz4.frame.decompress(data)
                elif comp == "bz2":
                    data = bz2.decompress(data)
                yield from ((tp, mt, t, ts.deserialize_ros1(raw, mt)) for tp, mt, t, raw in msgs(memoryview(data)))
            elif op == 0x07:
                conn(h, f.read(dl))
            elif op == 0x02:                                               # message outside a chunk
                data = f.read(dl); cid = struct.unpack("<I", h[b"conn"])[0]
                topic, mt = conns[cid]
                if topic in want:
                    sec, nsec = struct.unpack("<II", h[b"time"])
                    yield topic, mt, sec + nsec * 1e-9, ts.deserialize_ros1(data, mt)
            else:
                f.seek(dl, 1)


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def convert(run, out):
    bag = os.path.join(DS, RUNS[run], run + ".bag")
    rows = {v: [] for v in TOPICS.values()}; tb = {v: [] for v in TOPICS.values()}; th = {v: [] for v in TOPICS.values()}
    scan_meta = None; frames = {}
    for topic, mt, t, m in read_ros1(bag, set(TOPICS)):
        k = TOPICS[topic]
        tb[k].append(t); th[k].append(stamp(m.header) if hasattr(m, "header") else np.nan)
        if k in ("ms", "lvx", "vimu"):
            a, w, q = m.linear_acceleration, m.angular_velocity, m.orientation
            s = G if k == "lvx" else 1.0                                     # Livox reports g
            rows[k].append((a.x * s, a.y * s, a.z * s, w.x, w.y, w.z, q.x, q.y, q.z, q.w))
        elif k == "core":
            st = m.state
            rows[k].append((st.speed, st.duty_cycle, st.current_motor, st.current_input, st.voltage_input, st.displacement))
        elif k in ODOM:
            if k not in frames:
                frames[k] = dict(topic=topic, frame_id=m.header.frame_id, child_frame_id=m.child_frame_id)
            p, o, v, w = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear, m.twist.twist.angular
            rows[k].append((p.x, p.y, p.z, o.x, o.y, o.z, o.w, v.x, v.y, v.z, w.x, w.y, w.z))
        elif k == "scan":
            if scan_meta is None:
                scan_meta = np.array([m.angle_min, m.angle_max, m.angle_increment, m.range_min, m.range_max, m.time_increment, m.scan_time])
                frames["scan"] = dict(topic=topic, frame_id=m.header.frame_id)
            rows[k].append(np.asarray(m.ranges, np.float16))
        elif k in ("nav", "ackout"):
            rows[k].append((m.drive.speed, m.drive.steering_angle))
        elif k == "lap":
            rows[k].append((float(getattr(m, "lap_count", np.nan)), float(getattr(m, "lap_time", np.nan))))
        else:
            rows[k].append((float(m.data),))
    D = {}
    for k in rows:
        if not rows[k]:
            continue
        D[k] = np.asarray(rows[k], np.float16 if k == "scan" else np.float64); D[k + "_tb"] = np.asarray(tb[k]); D[k + "_th"] = np.asarray(th[k])
    if scan_meta is not None:
        D["scan_meta"] = scan_meta
    tum = os.path.join(DS, RUNS[run], run + "_gt.tum")
    if os.path.exists(tum):
        g = np.loadtxt(tum)
        D["gttum"] = g[:, 1:8]; D["gttum_th"] = g[:, 0]
    D["frames"] = np.array(json.dumps(frames))
    D["cols"] = np.array(["imu: ax ay az gx gy gz qx qy qz qw (m/s2, rad/s)", "core: erpm duty i_motor i_in v_in displacement",
                          "odom: x y z qx qy qz qw vx vy vz wx wy wz", "scan: float16 ranges; scan_meta: amin amax ainc rmin rmax tinc tscan",
                          "gttum: x y z qx qy qz qw (tum file, time in gttum_th)", "nav/ackout: speed steering_angle", "lap: lap_count lap_time"])
    os.makedirs(os.path.dirname(out), exist_ok=True); np.savez_compressed(out, **D)
    return {k: len(v) for k, v in rows.items()}


def main():
    out = sys.argv[1]
    runs = sys.argv[2:] or list(RUNS)
    for run in runs:
        f = os.path.join(out, run + ".npz")
        if os.path.exists(f):
            print("skip", run, flush=True); continue
        t0 = time.time()
        n = convert(run, f)
        print(run, f"{time.time() - t0:.0f} s", n, flush=True)


if __name__ == "__main__":
    main()
