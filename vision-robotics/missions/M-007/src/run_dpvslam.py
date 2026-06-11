#!/usr/bin/env python3
"""
run_dpvslam.py — single-process DPV-SLAM++ inference wrapper for M-007 (Step 3).

Runs DPV-SLAM++ (DPVO patch front-end + neural proximity loop closure + classic
DBoW2 long-term loop closure = the "++" configuration) on KITTI Odometry
sequences and writes, per sequence:

    <outdir>/<seq>/trajectory.tum   TUM:  ts tx ty tz qx qy qz qw
    <outdir>/<seq>/tracking.log     per-frame FPS + a machine-parseable SUMMARY

with <outdir> defaulting to /workspace/runs/MEASURED-001.

Faithful to upstream princeton-vl/DPVO `evaluate_kitti.py` @ SHA
859bbbfdac6c6185f345003b3c473901fcd13ace:
  * the image reader streams `dataset/sequences/<seq>/image_2/*.png` — the left
    COLOR camera (Trap #1, NOT grayscale image_0); intrinsics come from calib
    `P0[[0,5,2,6]]` = (fx, fy, cx, cy).
  * `DPVO(cfg, network, ht, wd, viz=False)` is constructed on the first frame.
  * each frame is fed via `slam(t, image, intrinsics)`.
  * `slam.terminate()` returns `(poses, tstamps)` where `poses` is (N,7) with
    columns [tx ty tz qx qy qz qw]; the TUM file is written via evo's
    `file_interface` with timestamps scaled by `stride` (upstream convention).

DPV-SLAM++ config (paper Table 3 — avg ATE 25.76 m on KITTI 00-10):
  LOOP_CLOSURE=True            neural proximity loop closure
  CLASSIC_LOOP_CLOSURE=True    DBoW2 long-term loop closure (needs ORBvoc.txt)
  BACKEND_THRESH=32.0          evaluate_kitti.py's `--backend_thresh` default
  stride=2                     evaluate_kitti.py default

Single-process w.r.t. CUDA — the M-006 counter-design. The only child Process
is the image reader, which puts CPU numpy frames onto a bounded Queue; the main
process moves them to CUDA after `queue.get()`. No live CUDA tensor crosses a
process boundary (statically proven at build time by probe_no_cuda_ipc.py), so
this never touches the WSL2 CUDA-IPC wall that killed M-006.

Runtime cwd is set to /opt/DPVO so the two cwd-relative upstream defaults
resolve: `config/default.yaml` and `RetrievalDBOW(vocab_path="ORBvoc.txt")`
(Trap #1b — the classic backend opens the vocab relative to cwd). Every dataset
and output path is resolved to an ABSOLUTE path before the chdir, so the chdir
is safe and writes still land under /workspace.

NOTE: coding-only artifact (authored in an executing->executing transition). It
is first EXECUTED in the Step-3 RUN transition:
    docker compose run --rm vision-robotics python src/run_dpvslam.py
"""
import argparse
import json
import os
import sys
import time
from itertools import count
from multiprocessing import Process, Queue
from pathlib import Path

# Trap #11: the installed dpvo wheel OMITS the dpvo.loop_closure subpackage — its
# source dir ships no __init__.py, so setup.py's packages=find_packages() stops
# descending and drops both dpvo.loop_closure and dpvo.loop_closure.retrieval.
# Upstream never hits this because it runs `python evaluate_kitti.py` FROM the
# repo root (sys.path[0]=/opt/DPVO), so `import dpvo` resolves the SOURCE tree
# (which HAS loop_closure/). Our wrapper runs from /workspace/src, so without this
# it imports the loop_closure-less wheel and dies at patchgraph.py's
# `from .loop_closure.optim_utils import reduce_edges`. Putting the source tree
# first on sys.path reproduces upstream's run-from-repo-root model; the top-level
# compiled CUDA exts (cuda_ba, cuda_corr, lietorch_backends) still resolve from
# site-packages regardless of which dpvo source wins.
sys.path.insert(0, "/opt/DPVO")

import cv2
import numpy as np
import torch

# --- Defaults (absolute, container-side) --------------------------------------
DPVO_DIR = Path("/opt/DPVO")
DEFAULT_NETWORK = DPVO_DIR / "dpvo.pth"
DEFAULT_CONFIG = DPVO_DIR / "config" / "default.yaml"
DEFAULT_KITTIDIR = Path("/workspace/runs/data/kitti")
DEFAULT_OUTDIR = Path("/workspace/runs/MEASURED-001")
# DPV-SLAM++ loop-closure stack + the evaluate_kitti.py backend threshold.
DPVPP_OPTS = ["LOOP_CLOSURE", "True", "CLASSIC_LOOP_CLOSURE", "True"]
DEFAULT_BACKEND_THRESH = 32.0


def read_calib_file(path):
    """Parse a KITTI Odometry calib.txt into {key: np.array}. Mirrors upstream:
    each line is `KEY: v0 v1 ... v11`; P0 is the left-cam 3x4 projection."""
    data = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, _, vals = line.partition(":")
            try:
                data[key] = np.array([float(x) for x in vals.split()])
            except ValueError:
                pass
    return data


def kitti_image_stream(queue, kittidir, sequence, stride, skip=0):
    """Image reader — runs in a CHILD process. Puts (t, CPU-numpy-image,
    intrinsics) tuples; ends with a (-1, ...) sentinel. No CUDA here (the
    single-process CUDA invariant — frames cross the Queue as host arrays)."""
    images_dir = Path(kittidir) / "dataset" / "sequences" / sequence
    image_list = sorted((images_dir / "image_2").glob("*.png"))[skip::stride]

    calib = read_calib_file(images_dir / "calib.txt")
    intrinsics = calib["P0"][[0, 5, 2, 6]]  # fx, fy, cx, cy

    image_left = None
    for t, imfile in enumerate(image_list):
        image_left = cv2.imread(str(imfile))
        H, W, _ = image_left.shape
        H, W = (H - H % 4, W - W % 4)
        image_left = image_left[:H, :W, :]
        queue.put((t, image_left, intrinsics))

    queue.put((-1, image_left, intrinsics))


@torch.no_grad()
def run_sequence(cfg, network, kittidir, sequence, stride, log_fp):
    """Stream one sequence through DPVO and return (poses Nx7, tstamps).

    Faithful copy of upstream `run()` with per-frame FPS instrumentation teed to
    `log_fp`. Lazily imports dpvo so `--help` works without the CUDA stack."""
    from dpvo.dpvo import DPVO  # noqa: WPS433 (lazy: needs the compiled CUDA exts)

    slam = None
    queue = Queue(maxsize=8)
    reader = Process(target=kitti_image_stream, args=(queue, kittidir, sequence, stride, 0))
    reader.start()

    frame_count = 0
    fps_samples = []
    t_seq0 = time.perf_counter()
    try:
        for _step in count(start=1):
            (t, image, intrinsics) = queue.get()
            if t < 0:
                break

            image = torch.as_tensor(image, device="cuda").permute(2, 0, 1)
            intrinsics = torch.as_tensor(intrinsics, dtype=torch.float, device="cuda")

            if slam is None:
                slam = DPVO(cfg, network, ht=image.shape[-2], wd=image.shape[-1], viz=False)

            t_f0 = time.perf_counter()
            slam(t, image, intrinsics)
            dt = time.perf_counter() - t_f0
            fps = (1.0 / dt) if dt > 0 else float("inf")
            fps_samples.append(fps)
            frame_count += 1
            if frame_count % 50 == 0:
                log_fp.write(f"frame={frame_count} t={t} fps={fps:.2f}\n")
                log_fp.flush()
    finally:
        reader.join()

    if slam is None:
        raise RuntimeError(f"seq {sequence}: no frames streamed (empty image_2?)")

    # terminate() runs the final global BA / loop-closure optimisation and
    # returns CPU numpy arrays.
    poses, tstamps = slam.terminate()
    seq_runtime = time.perf_counter() - t_seq0

    fps_arr = np.asarray(fps_samples, dtype=np.float64)
    log_fp.write(
        f"# tracking done: frames={frame_count} runtime_s={seq_runtime:.1f} "
        f"fps_avg={fps_arr.mean():.2f} fps_min={fps_arr.min():.2f}\n"
    )
    log_fp.flush()
    return poses, tstamps, frame_count, seq_runtime, fps_arr


def write_trajectory_tum(out_tum, poses, tstamps, stride):
    """Write a TUM trajectory via evo's file_interface — same path upstream uses,
    so the file evo_ape reads in Step 4 is byte-identical in format."""
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface

    traj = PoseTrajectory3D(
        positions_xyz=poses[:, :3],
        orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],  # evo wants wxyz; poses are xyzw
        timestamps=tstamps * stride,
    )
    out_tum.parent.mkdir(parents=True, exist_ok=True)
    file_interface.write_tum_trajectory_file(str(out_tum), traj)
    return traj


def main(argv=None):
    ap = argparse.ArgumentParser(description="DPV-SLAM++ single-process run for M-007")
    ap.add_argument("--seqs", default="00,09", help="comma-separated KITTI seqs")
    ap.add_argument("--kittidir", type=Path, default=DEFAULT_KITTIDIR,
                    help="root containing dataset/sequences/<seq>/image_2")
    ap.add_argument("--network", type=Path, default=DEFAULT_NETWORK)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--backend_thresh", type=float, default=DEFAULT_BACKEND_THRESH)
    ap.add_argument("--opts", nargs="+", default=list(DPVPP_OPTS),
                    help="cfg overrides; defaults enable the DPV-SLAM++ loop stack")
    args = ap.parse_args(argv)

    # Resolve everything to absolute BEFORE chdir so writes still land in /workspace.
    kittidir = args.kittidir.resolve()
    network = str(args.network.resolve())
    config_path = str(args.config.resolve())
    outdir = args.outdir.resolve()
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]

    # cwd -> /opt/DPVO so config/default.yaml and the DBoW vocab (ORBvoc.txt,
    # opened cwd-relative by the classic backend — Trap #1b) both resolve.
    os.chdir(DPVO_DIR)

    from dpvo.config import cfg
    cfg.merge_from_file(config_path)
    cfg.BACKEND_THRESH = args.backend_thresh
    cfg.merge_from_list(args.opts)

    torch.manual_seed(1234)  # upstream seed (determinism — v3-C)

    print(f"[run_dpvslam] seqs={seqs} stride={args.stride} "
          f"LOOP_CLOSURE={cfg.LOOP_CLOSURE} CLASSIC_LOOP_CLOSURE={cfg.CLASSIC_LOOP_CLOSURE} "
          f"BACKEND_THRESH={cfg.BACKEND_THRESH}", flush=True)

    overall_ok = True
    for seq in seqs:
        seq_out = outdir / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        out_tum = seq_out / "trajectory.tum"
        out_log = seq_out / "tracking.log"

        with open(out_log, "w") as log_fp:
            log_fp.write(f"# seq={seq} stride={args.stride} "
                         f"LOOP_CLOSURE={cfg.LOOP_CLOSURE} "
                         f"CLASSIC_LOOP_CLOSURE={cfg.CLASSIC_LOOP_CLOSURE}\n")
            poses, tstamps, n_frames, seq_runtime, fps_arr = run_sequence(
                cfg, network, kittidir, seq, args.stride, log_fp)

            # --- hard-constraint checks (No NaN poses, no tracking-lost) -------
            has_nan = bool(np.isnan(poses).any())
            n_poses = int(poses.shape[0])
            # tracking-lost proxy: terminate() must yield one pose per streamed
            # frame; a short trajectory means the tracker dropped frames.
            tracking_lost = has_nan or (n_poses < n_frames)

            start_xyz = poses[0, :3].tolist()
            end_xyz = poses[-1, :3].tolist()
            start_end_dist_m = float(np.linalg.norm(poses[-1, :3] - poses[0, :3]))

            summary = {
                "sequence": seq,
                "num_frames": n_frames,
                "num_poses": n_poses,
                "runtime_s": round(seq_runtime, 2),
                "fps_avg": round(float(fps_arr.mean()), 2),
                "fps_min": round(float(fps_arr.min()), 2),
                "has_nan": has_nan,
                "tracking_lost": tracking_lost,
                "loop_closure_enabled": bool(cfg.LOOP_CLOSURE or cfg.CLASSIC_LOOP_CLOSURE),
                "start_xyz": [round(v, 3) for v in start_xyz],
                "end_xyz": [round(v, 3) for v in end_xyz],
                "start_end_dist_m": round(start_end_dist_m, 3),
                "trajectory_tum": str(out_tum),
            }
            # Machine-parseable line the Step-4 eval reads (loop_closed heuristic:
            # start_end_dist_m <= threshold for the loop sequences).
            log_fp.write("SUMMARY " + json.dumps(summary) + "\n")
            log_fp.flush()

        write_trajectory_tum(out_tum, poses, tstamps, args.stride)

        print(f"[run_dpvslam] seq {seq}: {n_frames} frames, {seq_runtime:.1f}s, "
              f"fps_avg={fps_arr.mean():.2f}, nan={has_nan}, lost={tracking_lost}, "
              f"start_end_dist={start_end_dist_m:.2f}m -> {out_tum}", flush=True)

        if has_nan or tracking_lost:
            overall_ok = False
            print(f"[run_dpvslam] ERROR seq {seq}: "
                  f"{'NaN poses' if has_nan else 'tracking-lost'} (hard-constraint fail)",
                  file=sys.stderr, flush=True)

    if not overall_ok:
        print("[run_dpvslam] FAIL — at least one sequence violated a hard constraint",
              file=sys.stderr, flush=True)
        return 1
    print("[run_dpvslam] DONE — all sequences produced trajectory.tum + tracking.log",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
