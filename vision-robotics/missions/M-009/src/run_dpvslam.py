#!/usr/bin/env python3
"""
run_dpvslam.py — single-process DPV-SLAM++ inference wrapper for M-009 (Step 1).

Forked from M-007's identical wrapper (reuse, do NOT re-author the SLAM loop —
env is solved baseline) with ONE substantive change: it INSTRUMENTS and LOGS
the number of loop closures *actually fired* per sequence, not just the
`loop_closure_enabled` flag. M-007 proved (Finding #12) that seq 09 ran with
`LOOP_CLOSURE=True CLASSIC_LOOP_CLOSURE=True` yet fired ZERO closures while
seq 00 fired 11 — so the *enabled flag is not the science*; the *fired count*
is. M-009's hard constraint requires that count be machine-readable in the
per-sequence tracking.log SUMMARY so the eval (Step 5) can extract it.

Per sequence it writes (unchanged from M-007):
    <outdir>/<seq>/trajectory.tum   TUM:  ts tx ty tz qx qy qz qw
    <outdir>/<seq>/tracking.log     per-frame FPS + a machine-parseable SUMMARY
with <outdir> defaulting to /workspace/runs/MEASURED-001.

==================  Loop-closure instrumentation (the M-009 delta)  ============
The M-007 image bakes DPVO @ 859bbbf and its source is NOT on the host, so we
must not hard-code internal attribute names we cannot verify. The instrument is
therefore SOURCE-INDEPENDENT and DIAGNOSTIC-FIRST — it captures every signal a
loop closure could leave and records WHICH one produced the count:

  1. **stdout/stderr tee** — DPVO's classic DBoW backend prints loop-closure
     events (this is where M-007 read "LC COUNT" from). The whole run's stdout
     is teed into the tracking.log so those prints are preserved + grep-able.
  2. **live introspection** — after `DPVO(...)` is constructed we dump the
     loop-closure object's attribute/method names and any int / *count* /
     *loop* valued attributes BEFORE and AFTER the run, so Step 2's seq-09
     smoke test reveals the real API (e.g. `lc_count`, `detected_loops`) with
     zero guessing.
  3. **counter snapshot/delta (COUNTER-ONLY)** — we snapshot the loop-closure
     object's numeric/sized counter attributes (e.g. `lc_count`, `len(loop_ii)`,
     `len(loop_jj)`) at attach time and read their post-run delta. We wrap NO
     methods: the iter-4 deadlock proved that monkey-patching the classic DBoW
     backend's methods (`lc_process`/`lc_callback`/`attempt_loop_closure`/…)
     breaks the `torch.multiprocessing` SPAWN pickle handshake and hangs the
     whole run (the [[host_wsl2_no_cuda_ipc]] spawn wall). The iter-3
     LC-INTROSPECT dump already proved `long_term_lc.lc_count` is the real
     internal tally, so the fired count survives this fix unchanged — and the
     deadlock cause is removed. The introspection dump (method + counter names)
     is still emitted for diagnosis; we just observe, never replace.

`loop_closures_fired` in the SUMMARY is taken from the best available signal,
and `lc_signal_source` records which mechanism produced it, so the number is
never silently fabricated. If Step 2 shows the chosen signal is wrong, a single
targeted edit (informed by the introspection dump) corrects it.
================================================================================

Faithful to upstream princeton-vl/DPVO `evaluate_kitti.py` @ SHA
859bbbfdac6c6185f345003b3c473901fcd13ace (image_2 left COLOR camera, intrinsics
from calib `P0[[0,5,2,6]]`, `DPVO(cfg, network, ht, wd, viz=False)` per first
frame, `slam(t, image, intrinsics)` per frame, `slam.terminate()` -> (poses,
tstamps), TUM via evo file_interface with timestamps scaled by stride).

Single-process w.r.t. CUDA — the only child Process is the CPU image reader
putting host numpy frames on a bounded Queue; no live CUDA tensor crosses a
process boundary (the WSL2 CUDA-IPC wall that killed M-006). Runtime cwd is
/opt/DPVO so config/default.yaml and the DBoW vocab (ORBvoc.txt, opened
cwd-relative by the classic backend — M-007 Trap #1b) both resolve; every
dataset/output path is resolved ABSOLUTE before the chdir.

NOTE: coding-only artifact (authored in an executing->executing transition). It
is first EXECUTED in the Step-2 seq-09 smoke test:
    docker compose run --rm vision-robotics python src/run_dpvslam.py --seqs 09
"""
import argparse
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from itertools import count
from multiprocessing import Process, Queue
from pathlib import Path

# Trap #11 (M-007, RETIRED there): the installed dpvo wheel OMITS the
# dpvo.loop_closure subpackage (its dir ships no __init__.py, so
# find_packages() drops it). Upstream is immune because it runs from the repo
# root; our wrapper runs from /workspace/src, so we put the SOURCE tree first
# on sys.path to reproduce the run-from-repo-root model. The top-level compiled
# CUDA exts (cuda_ba, cuda_corr, lietorch_backends) still resolve from
# site-packages regardless of which dpvo source wins.
sys.path.insert(0, "/opt/DPVO")

import cv2
import numpy as np
import torch

# --- Defaults (absolute, container-side) --------------------------------------
DPVO_DIR = Path("/opt/DPVO")
DEFAULT_NETWORK = DPVO_DIR / "dpvo.pth"
DEFAULT_CONFIG = DPVO_DIR / "config" / "default.yaml"
# Bind-mounted read-only from ../M-007/runs/data (M-007's on-disk KITTI tree).
DEFAULT_KITTIDIR = Path("/workspace/runs/data/kitti")
DEFAULT_OUTDIR = Path("/workspace/runs/MEASURED-001")
# DPV-SLAM++ loop-closure stack + the evaluate_kitti.py backend threshold.
DPVPP_OPTS = ["LOOP_CLOSURE", "True", "CLASSIC_LOOP_CLOSURE", "True"]
DEFAULT_BACKEND_THRESH = 32.0

# Substrings that mark a member as loop-closure-related for the
# attribute-introspection dump + counter snapshot (all lower-cased before match).
_LC_NAME_HINTS = ("loop", "closure", "detect", "callback", "lc_", "_lc")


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


# ---------------------------------------------------------------------------
#  Loop-closure instrumentation (the M-009 delta — see module docstring)
# ---------------------------------------------------------------------------
class LoopClosureProbe:
    """Source-independent, COUNTER-ONLY loop-closure observer attached to a live
    DPVO slam instance. It snapshots numeric counter attributes and reads their
    post-run delta; it WRAPS NO METHODS (iter-4: wrapping the classic DBoW
    backend's spawn-worker methods deadlocks the run — see module docstring).
    Never raises into the SLAM loop — every hook is guarded; on any failure it
    degrades to "no signal" rather than crashing the run."""

    def __init__(self, log_fp):
        self.log_fp = log_fp
        self._counter_attrs = {}    # attr name -> value snapshot at attach time
        self._lc_objs = []          # the loop-closure-bearing objects we found

    def _log(self, msg):
        try:
            self.log_fp.write(msg + "\n")
            self.log_fp.flush()
        except Exception:
            pass

    @staticmethod
    def _looks_lc(name):
        low = name.lower()
        return any(h in low for h in _LC_NAME_HINTS)

    def attach(self, slam):
        """Locate loop-closure objects on `slam`, dump their API for diagnosis,
        and snapshot counter-like attributes for a post-run delta.

        COUNTER-ONLY: this method WRAPS NOTHING. The classic DBoW backend
        (`long_term_lc`) runs its loop closures in `torch.multiprocessing`
        SPAWN workers; replacing any of its methods breaks the pickle handshake
        and deadlocks the run (iter-4 evidence, [[host_wsl2_no_cuda_ipc]]). We
        only read `lc_count` / `len(loop_ii)` / `len(loop_jj)` deltas."""
        candidates = []
        # The classic DBoW backend lives on a well-known attr name in the
        # DPV-SLAM release; the proximity backend state lives on `slam` itself.
        for attr in ("long_term_lc", "lc", "loop_closure", "retrieval"):
            obj = getattr(slam, attr, None)
            if obj is not None:
                candidates.append((attr, obj))
        candidates.append(("slam", slam))

        for label, obj in candidates:
            members = [m for m in dir(obj) if not m.startswith("__")]
            lc_members = [m for m in members if self._looks_lc(m)]
            if not lc_members:
                continue
            self._lc_objs.append((label, obj))
            self._log(f"# LC-INTROSPECT {label}: lc_members={lc_members}")
            for m in lc_members:
                try:
                    val = getattr(obj, m)
                except Exception:
                    continue
                if callable(val):
                    # OBSERVE ONLY — never wrap (spawn-worker pickle wall).
                    continue
                # numeric / sized counters worth snapshotting for a delta.
                snap = self._numeric(val)
                if snap is not None:
                    self._counter_attrs[f"{label}.{m}"] = snap
                    self._log(f"# LC-COUNTER-INIT {label}.{m}={snap}")

        # --- Retrieval-gate diagnostic (distinguish branch (a) from (b)) ----
        # The classic backend's DBoW retrieval object holds two MAIN-PROCESS
        # lists: `found` (frame pairs that scored >= LOOP_RETR_THRESH and are
        # awaiting the repetition/geometric decision) and `prev_loop_closes`
        # (confirmed closures). Reading their lengths is a pure read of plain
        # lists in THIS process — NOT the spawn-worker machinery — so it is
        # safe under the no-wrap trap (the DBoW worker only ever receives the
        # in/out queues, never these lists). Their post-run deltas tell us
        # whether retrieval ever scored a candidate at all: empty `found` +
        # zero `prev_loop_closes` with lc_count=0 points at branch (a)
        # (retrieval found nothing above threshold / the repetition gate
        # suppressed it); a growing `found` with lc_count=0 points at (b)
        # (candidates scored but geometric verification rejected them).
        ltl = getattr(slam, "long_term_lc", None)
        retr = getattr(ltl, "retrieval", None) if ltl is not None else None
        if retr is not None:
            self._lc_objs.append(("retrieval", retr))
            for m in ("found", "prev_loop_closes"):
                snap = self._numeric(getattr(retr, m, None))
                if snap is not None:
                    self._counter_attrs[f"retrieval.{m}"] = snap
                    self._log(f"# LC-COUNTER-INIT retrieval.{m}={snap}")

    @staticmethod
    def _numeric(val):
        if isinstance(val, bool):
            return None
        if isinstance(val, int):
            return val
        try:
            return len(val)
        except TypeError:
            return None

    def detach(self):
        """No-op: COUNTER-ONLY probe never mutated `slam`, so nothing to undo.
        Kept so the run loop's detach() call sites stay valid."""
        return

    def counter_deltas(self):
        """Post-run change in each snapshotted counter attribute."""
        deltas = {}
        for (label, obj) in self._lc_objs:
            for key, before in list(self._counter_attrs.items()):
                if not key.startswith(label + "."):
                    continue
                attr = key.split(".", 1)[1]
                try:
                    now = self._numeric(getattr(obj, attr))
                except Exception:
                    now = None
                if now is not None:
                    deltas[key] = now - before
        return deltas

    def resolve_fired(self, stdout_text):
        """Return (loop_closures_fired:int, source:str, evidence:dict).

        COUNTER-ONLY priority, most-trustworthy first:
          1. an LC counter that was READABLE at attach (e.g. lc_count,
             len(loop_ii)) — its post-run delta is the real internal tally and
             is AUTHORITATIVE EVEN AT ZERO. A clean 0 means zero closures fired;
             it must NOT fall through to the stdout heuristic (iter-6 trap: a
             true 0 delta did, and the heuristic then matched the substring
             "lc count" inside DPVO's literal label line "LC COUNT: 0" and
             reported a bogus 1).
          2. ONLY when NO LC counter was readable at all do we fall back to
             PARSING DPVO's own "LC COUNT: <n>" line to an int (never counting
             the label substring).
        (The old wrapped-method-positive signal was removed — wrapping the
        spawn-worker LC methods deadlocks the run; see attach().)
        Records ALL evidence so the number is auditable, never fabricated."""
        deltas = self.counter_deltas()
        stdout_count = self._parse_stdout_lc_count(stdout_text)
        evidence = {
            "counter_deltas": deltas,
            "stdout_lc_count": stdout_count,
        }
        if deltas:
            # A readable counter is authoritative even at zero — prefer the
            # canonical lc_count tally, else the largest delta (loop_ii/loop_jj
            # sizes track it when a loop pair is accepted). Clamp to >= 0.
            key = self._preferred_counter(deltas)
            return max(deltas[key], 0), f"counter:{key}", evidence
        if stdout_count is not None:
            return stdout_count, "stdout:LC COUNT", evidence
        return 0, "none", evidence

    @staticmethod
    def _preferred_counter(deltas):
        """Pick the authoritative counter among the readable deltas: DPVO's
        canonical `lc_count` tally first, then any other *count* attr, then the
        largest delta (loop_ii/loop_jj sizes agree with lc_count when a loop
        pair is accepted)."""
        for key in deltas:
            if key.lower().endswith("lc_count"):
                return key
        for key in deltas:
            if "count" in key.lower():
                return key
        return max(deltas, key=lambda k: deltas[k])

    @staticmethod
    def _parse_stdout_lc_count(text):
        """Parse DPVO's own `LC COUNT: <n>` line(s) to the max integer reported
        (the cumulative fired tally). Returns None when the line never appears,
        so resolve_fired() can distinguish "counter read a clean 0" from "no
        signal at all". Does NOT count the label substring (iter-6
        false-positive: counting `lc count` matched the literal label line
        `LC COUNT: 0` and reported 1 — the label is not an event)."""
        if not text:
            return None
        vals = [int(m) for m in re.findall(r"LC\s*COUNT:\s*(\d+)", text, re.IGNORECASE)]
        return max(vals) if vals else None


@torch.no_grad()
def run_sequence(cfg, network, kittidir, sequence, stride, log_fp):
    """Stream one sequence through DPVO and return
    (poses Nx7, tstamps, n_frames, runtime_s, fps_arr, loop_closures_fired,
     lc_signal_source, lc_evidence).

    Faithful copy of upstream `run()` with per-frame FPS instrumentation AND
    the M-009 loop-closure probe. DPVO's stdout/stderr are teed into the log so
    its own loop-closure prints are preserved (then mirrored back to the real
    streams so the console still shows progress)."""
    from dpvo.dpvo import DPVO  # noqa: WPS433 (lazy: needs the compiled CUDA exts)

    slam = None
    probe = LoopClosureProbe(log_fp)
    queue = Queue(maxsize=8)
    reader = Process(target=kitti_image_stream, args=(queue, kittidir, sequence, stride, 0))
    reader.start()

    frame_count = 0
    fps_samples = []
    cap = io.StringIO()  # captures DPVO's own loop-closure prints
    t_seq0 = time.perf_counter()
    try:
        # Tee: capture stdout+stderr so loop-closure prints land in the log,
        # while still echoing per-frame progress lines we write to log_fp.
        with redirect_stdout(cap), redirect_stderr(cap):
            for _step in count(start=1):
                (t, image, intrinsics) = queue.get()
                if t < 0:
                    break

                image = torch.as_tensor(image, device="cuda").permute(2, 0, 1)
                intrinsics = torch.as_tensor(intrinsics, dtype=torch.float, device="cuda")

                if slam is None:
                    slam = DPVO(cfg, network, ht=image.shape[-2], wd=image.shape[-1], viz=False)
                    probe.attach(slam)  # introspect + wrap once the LC objects exist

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
        probe.detach()
        raise RuntimeError(f"seq {sequence}: no frames streamed (empty image_2?)")

    # terminate() runs the final global BA / loop-closure optimisation and
    # returns CPU numpy arrays. Keep it inside the stdout capture too.
    with redirect_stdout(cap), redirect_stderr(cap):
        poses, tstamps = slam.terminate()
    seq_runtime = time.perf_counter() - t_seq0

    stdout_text = cap.getvalue()
    fired, source, evidence = probe.resolve_fired(stdout_text)
    probe.detach()

    # Persist DPVO's own captured output + the LC evidence into the log, then
    # echo a trimmed tail to the real console for the operator.
    log_fp.write("# ---- captured DPVO stdout/stderr (begin) ----\n")
    log_fp.write(stdout_text if stdout_text else "(empty)\n")
    if stdout_text and not stdout_text.endswith("\n"):
        log_fp.write("\n")
    log_fp.write("# ---- captured DPVO stdout/stderr (end) ----\n")
    log_fp.write("LC_EVIDENCE " + json.dumps(evidence) + "\n")
    log_fp.flush()
    # mirror DPVO output to the real console so the operator/stream still sees it
    sys.stdout.write(stdout_text)
    sys.stdout.flush()

    fps_arr = np.asarray(fps_samples, dtype=np.float64)
    log_fp.write(
        f"# tracking done: frames={frame_count} runtime_s={seq_runtime:.1f} "
        f"fps_avg={fps_arr.mean():.2f} fps_min={fps_arr.min():.2f} "
        f"loop_closures_fired={fired} ({source})\n"
    )
    log_fp.flush()
    return poses, tstamps, frame_count, seq_runtime, fps_arr, fired, source, evidence


def write_trajectory_tum(out_tum, poses, tstamps, stride):
    """Write a TUM trajectory via evo's file_interface — same path upstream uses,
    so the file evo_ape reads in Step 5 is byte-identical in format."""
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
    ap = argparse.ArgumentParser(description="DPV-SLAM++ single-process run for M-009 (LC-instrumented)")
    ap.add_argument("--seqs", default="00,05,07,09", help="comma-separated KITTI seqs")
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
          f"BACKEND_THRESH={cfg.BACKEND_THRESH} "
          f"LOOP_RETR_THRESH={cfg.LOOP_RETR_THRESH} "
          f"LOOP_CLOSE_WINDOW_SIZE={cfg.LOOP_CLOSE_WINDOW_SIZE}", flush=True)

    overall_ok = True
    for seq in seqs:
        seq_out = outdir / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        out_tum = seq_out / "trajectory.tum"
        out_log = seq_out / "tracking.log"

        with open(out_log, "w") as log_fp:
            log_fp.write(f"# seq={seq} stride={args.stride} "
                         f"LOOP_CLOSURE={cfg.LOOP_CLOSURE} "
                         f"CLASSIC_LOOP_CLOSURE={cfg.CLASSIC_LOOP_CLOSURE} "
                         f"BACKEND_THRESH={cfg.BACKEND_THRESH} "
                         f"LOOP_RETR_THRESH={cfg.LOOP_RETR_THRESH} "
                         f"LOOP_CLOSE_WINDOW_SIZE={cfg.LOOP_CLOSE_WINDOW_SIZE}\n")
            (poses, tstamps, n_frames, seq_runtime, fps_arr,
             fired, lc_source, lc_evidence) = run_sequence(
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
                # --- M-009 delta: the actual fired count + how we know it ------
                "loop_closures_fired": int(fired),
                "lc_signal_source": lc_source,
                "lc_evidence": lc_evidence,
                "backend_thresh": float(cfg.BACKEND_THRESH),
                "loop_retr_thresh": float(cfg.LOOP_RETR_THRESH),
                "loop_close_window_size": int(cfg.LOOP_CLOSE_WINDOW_SIZE),
                "start_xyz": [round(v, 3) for v in start_xyz],
                "end_xyz": [round(v, 3) for v in end_xyz],
                "start_end_dist_m": round(start_end_dist_m, 3),
                "trajectory_tum": str(out_tum),
            }
            # Machine-parseable line the Step-5 eval reads (loop_closures_fired
            # is now a first-class field — the M-009 diagnostic target).
            log_fp.write("SUMMARY " + json.dumps(summary) + "\n")
            log_fp.flush()

        write_trajectory_tum(out_tum, poses, tstamps, args.stride)

        print(f"[run_dpvslam] seq {seq}: {n_frames} frames, {seq_runtime:.1f}s, "
              f"fps_avg={fps_arr.mean():.2f}, nan={has_nan}, lost={tracking_lost}, "
              f"loop_closures_fired={fired} ({lc_source}), "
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
