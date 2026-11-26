"""Pull camera frames out of a ROS1 bag (sensor_msgs/CompressedImage) without ROS, evenly in time or every N-th.

    python scripts/room/bag_frames.py <bag> --topic /camera/image_raw/compressed --out <dir> [--every-s 2.0] [--max 200] [--scale 0.5]

Writes <out>/f_<t_rel 6.2f>.jpg (re-encoded at --scale) and <out>/frames.json (bag stamp, relative time, file). Reads only.
"""
import argparse
import io
import json
import os

from PIL import Image
from rosbags.highlevel import AnyReader
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("bag"); ap.add_argument("--topic", default="/camera/image_raw/compressed"); ap.add_argument("--out", required=True)
ap.add_argument("--every-s", type=float, default=2.0); ap.add_argument("--max", type=int, default=200)
ap.add_argument("--scale", type=float, default=0.5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = []
with AnyReader([Path(a.bag)]) as r:
    cons = [c for c in r.connections if c.topic == a.topic]
    t0, nxt = None, 0.0
    for con, ts, raw in r.messages(connections=cons):
        msg = r.deserialize(raw, con.msgtype)
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t0 = st if t0 is None else t0
        if st - t0 < nxt:
            continue
        nxt = st - t0 + a.every_s
        im = Image.open(io.BytesIO(bytes(msg.data))).convert("RGB")
        if a.scale != 1.0:
            im = im.resize((int(im.width * a.scale), int(im.height * a.scale)), Image.LANCZOS)
        fn = f"f_{st - t0:06.2f}.jpg"
        im.save(os.path.join(a.out, fn), quality=90)
        rows.append({"stamp": st, "t": round(st - t0, 3), "file": fn})
        if len(rows) >= a.max:
            break
json.dump(rows, open(os.path.join(a.out, "frames.json"), "w"), indent=1)
print(len(rows), "frames")
