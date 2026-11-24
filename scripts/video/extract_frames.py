"""Video (or image folder) -> sharp, evenly spaced frames for COLMAP, with the metadata kept.

    rsim/bin/python scripts/video/extract_frames.py --input car.mp4 stand.mp4 --out <work>/frames \
        [--target 150 | --fps-out 2] [--mode time|motion] [--hdr auto|tonemap|linear|off] [--max-side 1920]
    rsim/bin/python scripts/video/extract_frames.py --input "/path/frames/*/rgb.jpg" --name iphone --out ...

One sub-folder per input (``<out>/<name>/<name>_<frame index>.jpg``); COLMAP then gives every sub-folder its own
intrinsics (``--ImageReader.single_camera_per_folder``), i.e. one camera per video.

Selection (pass 1 decodes everything at 640 px grey, no full-resolution decode):
- sharpness = variance of the Laplacian (grey, 640 px wide); motion = mean |frame - previous frame|.
- ``--mode time``: N equal time bins. ``--mode motion`` (default): N bins of equal cumulative image motion, so
  standing still gives few frames and fast pans more.
- in each bin the sharpest frame; it is rejected (the bin stays empty) if its sharpness is below
  ``--min-sharp-rel`` (0.5) x the median sharpness of the frames within +-``--sharp-window-s`` (0.2 s): a blurred
  frame among sharp neighbours. (Tuned on the synthetic clips: 0 blurred frames kept, 2 bins dropped.)
Pass 2 decodes only the selected frames at full resolution (ffmpeg ``select``) through the colour chain.

Colour (``--hdr``; iPhone "HDR video" is HEVC Main10, BT.2020, HLG, Dolby Vision 8.4 compatible):
- ``auto`` (default): SDR input as is; HDR input (transfer arib-std-b67 = HLG or smpte2084 = PQ) tone-mapped to
  SDR BT.709 (zscale -> linear, BT.2020 -> BT.709 primaries, hable, no desaturation), 8-bit JPEG.
- ``linear``: as ``auto`` and in addition 16-bit PNG in linear light, BT.709 primaries (``<name>_linear/``),
  for texture baking with a known photometric response; COLMAP still uses the tone-mapped JPEGs.
- ``off``: no conversion (HDR frames come out with the HLG curve, looking flat).
The display rotation (portrait iPhone video) is applied by ffmpeg's autorotate in both passes.

Metadata (``<out>/frames.json``): ffprobe format/stream tags (QuickTime make, model, software, creation time,
location, ``com.apple.quicktime.camera.focal_length.35mm_equivalent`` if present), rotation, colour tags, fps,
frame count; for images the EXIF FocalLength, FocalLengthIn35mmFilm, ExposureTime, ISO. A focal prior in
pixels is derived from the 35 mm-equivalent focal (diagonal rule f_px = f35 * diag_px / 43.27 mm) when known.
Per-frame exposure is not in a phone mp4 (only in the image EXIF); the bake normalises exposure per frame.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ExifTags
from scipy import ndimage

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
HDR_TRC = {"arib-std-b67", "smpte2084"}
ANALYSIS_W = 640


def probe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                       capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if "rotate" in v.get("tags", {}):
        rot = int(v["tags"]["rotate"])
    w, h = int(v["width"]), int(v["height"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (int(x) for x in v.get("avg_frame_rate", "0/1").split("/"))
    tags = dict(j["format"].get("tags", {}))
    tags.update({f"stream:{k}": val for k, val in v.get("tags", {}).items()})
    f35 = None
    for k, val in tags.items():
        if "35mm" in k.lower() and "focal" in k.lower():
            try:
                f35 = float(val)
            except ValueError:
                pass
    trc = v.get("color_transfer", "unknown")
    return {"codec": v.get("codec_name"), "profile": v.get("profile"), "pix_fmt": v.get("pix_fmt"),
            "width": w, "height": h, "rotation_deg": rot, "fps": num / den if den else None,
            "nb_frames": int(v["nb_frames"]) if "nb_frames" in v else None,
            "duration_s": float(j["format"].get("duration", "nan")), "color_transfer": trc,
            "color_primaries": v.get("color_primaries"), "color_space": v.get("color_space"),
            "color_range": v.get("color_range"), "hdr": trc in HDR_TRC,
            "bits": int(v.get("bits_per_raw_sample", 8) or 8), "tags": tags, "focal35": f35}


def colour_chain(info, mode):
    """ffmpeg filters that turn the decoded frames into SDR BT.709 (empty for SDR input or mode off)."""
    if mode == "off" or not info["hdr"]:
        return []
    tin = info["color_transfer"]
    pin = info.get("color_primaries") or "bt2020"
    mn = {"bt2020nc": "bt2020nc", "bt2020c": "bt2020c"}.get(info.get("color_space"), "bt2020nc")
    return [f"zscale=tin={tin}:pin={pin}:min={mn}:t=linear:npl=100", "format=gbrpf32le", "zscale=p=bt709",
            "tonemap=tonemap=hable:desat=0", "zscale=t=bt709:m=bt709:r=pc", "format=rgb24"]


def linear_chain(info):
    tin = info["color_transfer"] if info["hdr"] else "bt709"
    pin = (info.get("color_primaries") or "bt709") if info["hdr"] else "bt709"
    mn = (info.get("color_space") or "bt2020nc") if info["hdr"] else "bt709"
    return [f"zscale=tin={tin}:pin={pin}:min={mn}:t=linear:npl=100:p=bt709", "format=rgb48le"]


def analyse_video(path, info):
    """Pass 1: grey frames at ANALYSIS_W -> sharpness, motion, brightness per frame."""
    w = ANALYSIS_W
    h = int(round(info["height"] * w / info["width"] / 2)) * 2
    cmd = [FFMPEG, "-v", "error", "-i", path, "-fps_mode", "passthrough", "-vf", f"scale={w}:{h}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    sharp, motion, bright = [], [], []
    prev = None
    nbytes = w * h
    while True:
        buf = p.stdout.read(nbytes)
        if len(buf) < nbytes:
            break
        g = np.frombuffer(buf, np.uint8).reshape(h, w).astype(np.float32)
        sharp.append(float(ndimage.laplace(g).var()))
        motion.append(float(np.abs(g - prev).mean()) if prev is not None else 0.0)
        bright.append(float(g.mean()))
        prev = g
    p.wait()
    return np.array(sharp), np.array(motion), np.array(bright)


def analyse_images(files):
    sharp, motion, bright = [], [], []
    prev = None
    for f in files:
        im = Image.open(f).convert("L")
        h = int(round(im.height * ANALYSIS_W / im.width))
        g = np.asarray(im.resize((ANALYSIS_W, h), Image.BOX), np.float32)
        sharp.append(float(ndimage.laplace(g).var()))
        motion.append(float(np.abs(g - prev).mean()) if prev is not None and prev.shape == g.shape else 0.0)
        bright.append(float(g.mean()))
        prev = g
    return np.array(sharp), np.array(motion), np.array(bright)


def select(sharp, motion, fps, n_target, mode, min_rel, window_s=0.2):
    n = len(sharp)
    n_target = max(1, min(n_target, n))
    if mode == "motion":
        m = np.maximum(motion, 0.05 * (np.median(motion[1:]) if n > 1 else 1.0))   # floor: time still counts
        cum = np.r_[0, np.cumsum(m[1:])]
        edges = np.searchsorted(cum, np.linspace(0, cum[-1], n_target + 1)[1:-1])
    else:
        edges = np.linspace(0, n, n_target + 1)[1:-1].round().astype(int)
    bins = np.split(np.arange(n), edges)
    half = max(1, int(round(window_s * (fps or 30))))
    picked, rejected = [], []
    for b in bins:
        if len(b) == 0:
            continue
        k = int(b[np.argmax(sharp[b])])
        ref = np.median(sharp[max(0, k - half):k + half + 1])
        (picked if sharp[k] >= min_rel * ref else rejected).append(k)
    return picked, rejected


def exif_info(path):
    try:
        ex = Image.open(path).getexif()
        sub = ex.get_ifd(0x8769)
    except Exception:
        return {}
    names = {v: k for k, v in ExifTags.TAGS.items()}
    out = {}
    for key in ("Make", "Model"):
        if names[key] in ex:
            out[key] = str(ex[names[key]])
    for key in ("FocalLength", "FocalLengthIn35mmFilm", "ExposureTime", "ISOSpeedRatings", "FNumber"):
        if names[key] in sub:
            try:
                out[key] = float(sub[names[key]])
            except (TypeError, ValueError):
                out[key] = str(sub[names[key]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="video files, image folders or quoted globs")
    ap.add_argument("--name", nargs="*", default=None, help="sub-folder name per input (default: file stem)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=None, help="frames per input (default: from --fps-out)")
    ap.add_argument("--fps-out", type=float, default=2.0, help="frames per second of input if --target unset")
    ap.add_argument("--max-frames", type=int, default=300, help="cap per input")
    ap.add_argument("--mode", choices=["time", "motion"], default="motion")
    ap.add_argument("--min-sharp-rel", type=float, default=0.5)
    ap.add_argument("--strip-location", action="store_true",
                    help="drop every metadata tag that holds a place (location, ISO 6709, GPS) from frames.json")
    ap.add_argument("--sharp-window-s", type=float, default=0.2, help="half window of the local sharpness median")
    ap.add_argument("--hdr", choices=["auto", "tonemap", "linear", "off"], default="auto")
    ap.add_argument("--max-side", type=int, default=1920, help="downscale longer side to this (0 = keep)")
    ap.add_argument("--jpeg-q", type=int, default=2, help="ffmpeg mjpeg qscale (2 = high quality)")
    ap.add_argument("--image-fps", type=float, default=None, help="frame rate of an image sequence (for windows)")
    ap.add_argument("--range", type=int, nargs=2, default=None, metavar=("FIRST", "END"),
                    help="image sequences: only files [FIRST, END) of the sorted list (names keep the index)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {"args": vars(args), "inputs": []}
    for ii, inp in enumerate(args.input):
        t0 = time.time()
        name = args.name[ii] if args.name and ii < len(args.name) else \
            os.path.splitext(os.path.basename(inp.rstrip("/")))[0]
        odir = os.path.join(args.out, name)
        if os.path.isdir(odir):
            shutil.rmtree(odir)
        os.makedirs(odir)
        is_images = os.path.isdir(inp) or any(c in inp for c in "*?[")
        rec = {"input": inp, "name": name, "kind": "images" if is_images else "video"}
        if is_images:
            files = sorted(glob.glob(os.path.join(inp, "*")) if os.path.isdir(inp) else glob.glob(inp))
            files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff"))]
            first = 0
            if args.range:
                first = args.range[0]
                files = files[args.range[0]:args.range[1]]
            im0 = Image.open(files[0])
            ex = exif_info(files[0])
            fps = args.image_fps
            info = {"width": im0.width, "height": im0.height, "n_files": len(files), "exif_first": ex, "fps": fps,
                    "focal35": ex.get("FocalLengthIn35mmFilm"), "hdr": False}
            sharp, motion, bright = analyse_images(files)
            n_in = len(files)
            dur = n_in / fps if fps else None
        else:
            info = probe(inp)
            if args.strip_location:
                info["tags"] = {k: v for k, v in info["tags"].items()
                                if not any(w in k.lower() for w in ("location", "iso6709", "gps"))}
            sharp, motion, bright = analyse_video(inp, info)
            n_in = len(sharp)
            fps = info["fps"]
            dur = n_in / fps if fps else info["duration_s"]
        target = args.target or int(round((dur or n_in) * args.fps_out))
        target = min(target, args.max_frames)
        picked, rejected = select(sharp, motion, fps, target, args.mode, args.min_sharp_rel, args.sharp_window_s)
        W, H = info["width"], info["height"]
        scale = 1.0
        if args.max_side and max(W, H) > args.max_side:
            scale = args.max_side / max(W, H)
        ow, oh = int(round(W * scale / 2) * 2), int(round(H * scale / 2) * 2)
        if is_images:
            for k in picked:
                dst = os.path.join(odir, f"{name}_{first + k:06d}.jpg")
                if scale == 1.0 and files[k].lower().endswith((".jpg", ".jpeg")):
                    shutil.copyfile(files[k], dst)
                else:
                    im = Image.open(files[k]).convert("RGB")
                    if scale != 1.0:
                        im = im.resize((ow, oh), Image.LANCZOS)
                    im.save(dst, quality=95)
            rec["sources"] = {f"{name}_{first + k:06d}.jpg": files[k] for k in picked}
            rec["range_first"] = first
        else:
            chains = {"sdr": colour_chain(info, args.hdr)}
            if args.hdr == "linear":
                chains["linear"] = linear_chain(info)
            sel = "+".join(f"eq(n\\,{k})" for k in picked)
            for kind, chain in chains.items():
                filt = [f"select='{sel}'"] + chain + ([f"scale={ow}:{oh}:flags=lanczos"] if scale != 1.0 else [])
                kdir = odir if kind == "sdr" else odir + "_linear"
                os.makedirs(kdir, exist_ok=True)
                script = os.path.join(kdir, "_filter.txt")
                open(script, "w").write(",".join(filt))
                ext = "jpg" if kind == "sdr" else "png"
                cmd = [FFMPEG, "-v", "error", "-y", "-i", inp, "-filter_script:v", script, "-fps_mode", "passthrough"]
                cmd += (["-q:v", str(args.jpeg_q)] if ext == "jpg" else ["-pix_fmt", "rgb48be"])
                cmd += [os.path.join(kdir, f"_tmp_%06d.{ext}")]
                subprocess.run(cmd, check=True)
                tmp = sorted(glob.glob(os.path.join(kdir, f"_tmp_*.{ext}")))
                assert len(tmp) == len(picked), (len(tmp), len(picked))
                for f, k in zip(tmp, picked):
                    os.rename(f, os.path.join(kdir, f"{name}_{k:06d}.{ext}"))
                os.remove(script)
                rec[f"filters_{kind}"] = filt[1:]
        f35 = info.get("focal35")
        rec.update({
            "info": info, "n_in": n_in, "target": target, "n_selected": len(picked), "n_rejected_blur": len(rejected),
            "selected": picked, "rejected": rejected, "out_size": [ow, oh],
            "focal_px_prior": (f35 * float(np.hypot(ow, oh)) / 43.27) if f35 else None,
            "sharpness": {"selected_median": float(np.median(sharp[picked])) if picked else None,
                          "all_median": float(np.median(sharp)), "per_frame": [round(x, 2) for x in sharp]},
            "motion_per_frame": [round(x, 3) for x in motion], "brightness_per_frame": [round(x, 2) for x in bright],
            "seconds": time.time() - t0})
        report["inputs"].append(rec)
        print(f"{name}: {n_in} in, {len(picked)} out, {len(rejected)} blurred bins dropped, {ow}x{oh}, "
              f"hdr={info.get('hdr')}, focal prior {rec['focal_px_prior']}, {time.time() - t0:.1f} s", flush=True)
    json.dump(report, open(os.path.join(args.out, "frames.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
