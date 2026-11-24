"""COLMAP on extracted frames: features, sequential + loop-closure matching, mapper, undistortion, optional dense.

    rsim/bin/python scripts/video/run_colmap.py --frames <work>/frames --work <work>/colmap \
        [--camera-model OPENCV] [--matching pairs|sequential|exhaustive] [--dense] [--mapper incremental|global]

Uses the COLMAP 4.2.1 CUDA binary of the ``rsim-scene`` env (``--colmap``). One GPU process at a time: check
``nvidia-smi`` (>= 6 GB free) before running.

- Features: SIFT on the GPU, ``--max-image-size`` (1600), one camera per sub-folder of ``--frames`` (one per
  video: ``single_camera_per_folder``), model ``--camera-model`` (OPENCV: fx, fy, cx, cy, k1, k2, p1, p2;
  SIMPLE_RADIAL: f, cx, cy, k). Focal prior from ``frames.json`` (35 mm-equivalent tag) when present.
- Matching ``pairs`` (default): our own pair list = sequential (each frame with the next ``--overlap`` frames
  of the same video) + loop closure without a vocabulary tree (every ``--loop-every``-th frame of all videos
  against each other, so the two videos and the two ends of a loop meet), matched with ``matches_importer``.
  ``sequential``: COLMAP's sequential matcher (+ its loop detection if ``--vocab-tree`` is given).
  ``exhaustive``: all pairs (fine up to ~300 frames).
- Mapper: incremental (``mapper``) or ``global_mapper`` (GLOMAP in COLMAP 4); every model is kept.
- The largest model is undistorted (``image_undistorter``: PINHOLE images for baking and dense) and, with
  ``--dense``, densified (``patch_match_stereo`` at ``--dense-size`` px, geometric consistency, ``stereo_fusion``).
Report ``<work>/colmap_report.json``: registered / total per video, mean reprojection error (px), track length,
points, intrinsics, time per step. Text models in ``<work>/sparse_txt/<k>`` and ``<work>/undist/sparse_txt``.
"""

import argparse
import glob
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io  # noqa: E402

COLMAP = os.path.expanduser("~/miniforge3/envs/rsim-scene/bin/colmap")


def run(cmd, log, step, times):
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write(f"\n### {step}: {' '.join(cmd)}\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    times[step] = round(time.time() - t0, 1)
    if r.returncode != 0:
        raise SystemExit(f"{step} failed (exit {r.returncode}); see {log}")
    print(f"{step}: {times[step]} s", flush=True)


def image_table(db):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    con.close()
    return sorted(rows, key=lambda r: r[1])


def make_pairs(rows, overlap, loop_every):
    by_folder = {}
    for _, name, _ in rows:
        by_folder.setdefault(os.path.dirname(name), []).append(name)
    pairs = set()
    for names in by_folder.values():
        names.sort()
        for i in range(len(names)):
            for j in range(i + 1, min(i + 1 + overlap, len(names))):
                pairs.add((names[i], names[j]))
    keys = [n for names in by_folder.values() for n in names[::loop_every]]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = sorted((keys[i], keys[j]))
            pairs.add((a, b))
    return sorted(pairs)


def model_stats(txt_dir, rows):
    cams, ims, (xyz, rgb, err, tl, _) = colmap_io.read_model(txt_dir)
    folders = {}
    for _, name, _ in rows:
        f = os.path.dirname(name)
        folders.setdefault(f, [0, 0])
        folders[f][1] += 1
        if name in ims:
            folders[f][0] += 1
    return {"registered": len(ims), "total": len(rows), "ratio": len(ims) / max(1, len(rows)),
            "per_video": {f: {"registered": a, "total": b, "ratio": a / max(1, b)} for f, (a, b) in folders.items()},
            "points": int(len(xyz)), "mean_reproj_error_px": float(np.sum(err * tl) / max(1, tl.sum())),
            "median_point_error_px": float(np.median(err)) if len(err) else None,
            "mean_track_length": float(tl.mean()) if len(tl) else None,
            "cameras": {int(k): {"model": c["model"], "width": c["width"], "height": c["height"],
                                 "params": [round(float(x), 6) for x in c["params"]]} for k, c in cams.items()}}


def dense(args, ud, log, times):
    cfg = os.path.join(ud, "stereo", "patch-match.cfg")
    txt = open(cfg).read().replace("__auto__, 20", f"__auto__, {args.dense_sources}")
    open(cfg, "w").write(txt)
    run([args.colmap, "patch_match_stereo", "--workspace_path", ud, "--PatchMatchStereo.max_image_size",
         str(args.dense_size), "--PatchMatchStereo.geom_consistency", "1" if args.dense_geom else "0",
         "--PatchMatchStereo.num_iterations", str(args.dense_iters)], log, "patch_match_stereo", times)
    fused = os.path.join(ud, "fused.ply")
    run([args.colmap, "stereo_fusion", "--workspace_path", ud, "--output_path", fused, "--input_type",
         "geometric" if args.dense_geom else "photometric", "--StereoFusion.max_image_size", str(args.dense_size)],
        log, "stereo_fusion", times)
    return {"fused_ply": fused, "bytes": os.path.getsize(fused), "size": args.dense_size,
            "sources": args.dense_sources, "iterations": args.dense_iters, "geom_consistency": args.dense_geom}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="folder with one sub-folder of images per video")
    ap.add_argument("--work", required=True)
    ap.add_argument("--colmap", default=COLMAP)
    ap.add_argument("--camera-model", default="OPENCV")
    ap.add_argument("--max-image-size", type=int, default=1600)
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--matching", choices=["pairs", "sequential", "exhaustive"], default="pairs")
    ap.add_argument("--overlap", type=int, default=10)
    ap.add_argument("--loop-every", type=int, default=5)
    ap.add_argument("--vocab-tree", default=None)
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental")
    ap.add_argument("--no-focal-prior", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--dense-size", type=int, default=640)
    ap.add_argument("--dense-sources", type=int, default=8, help="source images per view (COLMAP default 20)")
    ap.add_argument("--dense-iters", type=int, default=3, help="patch-match iterations (COLMAP default 5)")
    ap.add_argument("--dense-only", action="store_true", help="only the dense step on an existing <work>/undist")
    ap.add_argument("--dense-geom", action="store_true",
                    help="geometric-consistency pass too (2 passes, about twice the time; default photometric only)")
    ap.add_argument("--undist-size", type=int, default=0, help="max side of the undistorted images (0 = keep)")
    ap.add_argument("--cpu", action="store_true", help="SIFT extraction and matching on the CPU (GPU busy)")
    ap.add_argument("--mask-path", default=None,
                    help="COLMAP masks (<mask-path>/<sub-folder>/<image>.png, 0 = ignore), e.g. people")
    ap.add_argument("--keep", action="store_true", help="reuse an existing database (skip features/matching)")
    args = ap.parse_args()

    W = os.path.abspath(args.work)
    frames = os.path.abspath(args.frames)
    os.makedirs(W, exist_ok=True)
    log = os.path.join(W, "colmap.log")
    db = os.path.join(W, "database.db")
    times = {}
    gpu = "0" if args.cpu else "1"
    rep = {"args": vars(args)}
    t_all = time.time()
    if args.dense_only:
        rep = json.load(open(os.path.join(W, "colmap_report.json")))
        rep["dense"] = dense(args, os.path.join(W, "undist"), log, times)
        rep.setdefault("times_s", {}).update(times)
        json.dump(rep, open(os.path.join(W, "colmap_report.json"), "w"), indent=1)
        return
    if not args.keep:
        for p in (db, os.path.join(W, "sparse"), os.path.join(W, "sparse_txt"), os.path.join(W, "undist")):
            if os.path.isdir(p):
                shutil.rmtree(p)
            elif os.path.exists(p):
                os.remove(p)
        open(log, "w").close()
        cmd = [args.colmap, "feature_extractor", "--database_path", db, "--image_path", frames,
               "--ImageReader.camera_model", args.camera_model, "--ImageReader.single_camera_per_folder", "1",
               "--FeatureExtraction.use_gpu", gpu, "--FeatureExtraction.max_image_size", str(args.max_image_size),
               "--SiftExtraction.max_num_features", str(args.max_features)]
        if args.mask_path:
            cmd += ["--ImageReader.mask_path", os.path.abspath(args.mask_path)]
        fj = os.path.join(frames, "frames.json")
        if not args.no_focal_prior and os.path.exists(fj):
            ins = json.load(open(fj))["inputs"]
            priors = {i["focal_px_prior"] for i in ins}
            sizes = {tuple(i["out_size"]) for i in ins}
            if len(priors) == 1 and None not in priors and len(sizes) == 1:
                f = priors.pop()
                w, h = sizes.pop()
                extra = {"OPENCV": [0, 0, 0, 0], "SIMPLE_RADIAL": [0], "RADIAL": [0, 0], "PINHOLE": []}
                par = ([f, f] if args.camera_model in ("OPENCV", "PINHOLE", "FULL_OPENCV") else [f]) + \
                    [w / 2, h / 2] + extra.get(args.camera_model, [])
                cmd += ["--ImageReader.camera_params", ",".join(f"{x:.3f}" for x in par)]
                rep["focal_prior_px"] = f
        run(cmd, log, "feature_extractor", times)
        rows = image_table(db)
        if args.matching == "pairs":
            pairs = make_pairs(rows, args.overlap, args.loop_every)
            pf = os.path.join(W, "pairs.txt")
            open(pf, "w").write("".join(f"{a} {b}\n" for a, b in pairs))
            rep["n_pairs"] = len(pairs)
            run([args.colmap, "matches_importer", "--database_path", db, "--match_list_path", pf,
                 "--match_type", "pairs", "--FeatureMatching.use_gpu", gpu], log, "matching", times)
        elif args.matching == "sequential":
            cmd = [args.colmap, "sequential_matcher", "--database_path", db, "--FeatureMatching.use_gpu", gpu,
                   "--SequentialMatching.overlap", str(args.overlap)]
            if args.vocab_tree:
                cmd += ["--SequentialMatching.loop_detection", "1", "--SequentialMatching.vocab_tree_path",
                        args.vocab_tree]
            run(cmd, log, "matching", times)
        else:
            run([args.colmap, "exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", gpu],
                log, "matching", times)
    rows = image_table(db)
    sp = os.path.join(W, "sparse")
    if os.path.isdir(sp):
        shutil.rmtree(sp)
    os.makedirs(sp)
    if args.mapper == "global":
        run([args.colmap, "global_mapper", "--database_path", db, "--image_path", frames, "--output_path", sp],
            log, "mapper", times)
    else:
        run([args.colmap, "mapper", "--database_path", db, "--image_path", frames, "--output_path", sp],
            log, "mapper", times)
    models = []
    for d in sorted(glob.glob(os.path.join(sp, "*"))):
        if not os.path.isdir(d):
            continue
        td = os.path.join(W, "sparse_txt", os.path.basename(d))
        os.makedirs(td, exist_ok=True)
        subprocess.run([args.colmap, "model_converter", "--input_path", d, "--output_path", td,
                        "--output_type", "TXT"], check=True, capture_output=True)
        st = model_stats(td, rows)
        st["dir"] = d
        st["txt"] = td
        models.append(st)
    models.sort(key=lambda m: -m["registered"])
    rep["models"] = models
    if not models:
        raise SystemExit("no model")
    best = models[0]
    rep["best"] = {k: best[k] for k in ("registered", "total", "ratio", "per_video", "points",
                                        "mean_reproj_error_px", "mean_track_length", "cameras", "dir")}
    ud = os.path.join(W, "undist")
    cmd = [args.colmap, "image_undistorter", "--image_path", frames, "--input_path", best["dir"],
           "--output_path", ud, "--output_type", "COLMAP"]
    if args.undist_size:
        cmd += ["--max_image_size", str(args.undist_size)]
    run(cmd, log, "image_undistorter", times)
    utd = os.path.join(ud, "sparse_txt")
    os.makedirs(utd, exist_ok=True)
    subprocess.run([args.colmap, "model_converter", "--input_path", os.path.join(ud, "sparse"), "--output_path",
                    utd, "--output_type", "TXT"], check=True, capture_output=True)
    rep["undistorted"] = {"images": os.path.join(ud, "images"), "sparse_txt": utd}
    if args.dense:
        rep["dense"] = dense(args, ud, log, times)
    rep["times_s"] = times
    rep["total_s"] = round(time.time() - t_all, 1)
    json.dump(rep, open(os.path.join(W, "colmap_report.json"), "w"), indent=1)
    b = rep["best"]
    print(f"models {len(models)}; best: {b['registered']}/{b['total']} registered ({b['ratio']:.1%}), "
          f"{b['points']} points, reprojection {b['mean_reproj_error_px']:.3f} px, track {b['mean_track_length']:.1f}; "
          f"{rep['total_s']} s")
    for f, v in b["per_video"].items():
        print(f"  {f}: {v['registered']}/{v['total']}")


if __name__ == "__main__":
    main()
