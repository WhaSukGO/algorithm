#!/usr/bin/env python3
"""M-009 oracle — Sim3-aligned ATE-RMSE on this mission's DPV-SLAM++ KITTI runs.

Reused verbatim from M-008's evo harness (do NOT re-author the evo ATE logic);
the only deltas are (1) it reads THIS mission's own runs/MEASURED-001/<seq>/ pair
rather than M-007's sandbox, and (2) the loop-closure count is taken from the
AUTHORITATIVE `loop_closures_fired` that M-009's run wrapper writes into each
SUMMARY (M-007/M-008 had only a geometric proxy; M-009 instruments the real
`long_term_lc.lc_count` delta — see Finding #12).

Determinism contract (v3-C oracle obsession):
  - Same inputs -> same JSON, byte-for-byte.  No timestamps, runtimes, or
    randomness enter the emitted oracle JSON.  Floats are rounded to a fixed
    number of decimals so platform ULP noise cannot perturb the bytes.

Strided-trajectory note (inherited M-007 Trap #1 + M-008 finding):
  Runs use stride=2, so trajectory.tum timestamps are FRAME INDICES
  (0, 2, 4, ...), not seconds.  The KITTI GT pose file has one 3x4 transform
  per frame (0, 1, 2, ...).  We give the GT synthetic integer-frame timestamps
  and let evo associate by timestamp, matching estimate frame 2k <-> GT frame 2k.
  Monocular SLAM is scale-ambiguous, so alignment MUST use --correct_scale
  (Sim3); the recovered scale is surfaced as scale_factor.

Usage (the spec's verification_command):
  python src/eval_kitti.py --runs runs/MEASURED-001 --seqs 00,09 --json \
      --save-overlay runs/MEASURED-001
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np

# --- evo imports (the oracle engine) -----------------------------------------
try:
    from evo.core import metrics, sync
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
except ImportError as exc:  # pragma: no cover - environment guard
    sys.stderr.write(
        "FATAL: evo is not importable (%s).  Install evo where this oracle runs "
        "(host venv or the container) before invoking.\n" % exc
    )
    sys.exit(2)

# Average ATE-RMSE target across the evaluated sequences (spec goal.target_value).
TARGET_ATE_AVG_M = 27.0
# M-007's seq-09 ATE baseline (postmortem) — for seq09_ate_improvement_vs_m007.
M007_SEQ09_ATE_M = 72.52
# Default on-disk KITTI GT pose root.  M-009 reuses M-007's data tree (the
# container bind-mounts it :ro at /workspace/runs/data); on the host it lives
# under the sibling M-007 sandbox.  Override with --gt-root if relocated.
DEFAULT_GT_ROOT = "../M-007/runs/data/kitti/dataset/poses"
# Timestamp-association tolerance.  Estimate/GT frame indices are integers, so
# a tiny tolerance is exact-match without floating fragility.
ASSOC_MAX_DIFF = 0.01
# Rounding for the deterministic oracle JSON.
ROUND = 4


def _kitti_poses_to_se3(path: str) -> list:
    """Read a KITTI odometry pose file (12 floats/line = row-major 3x4) into 4x4."""
    mats = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            vals = np.fromstring(line, sep=" ")
            if vals.size != 12:
                raise ValueError(
                    "%s: expected 12 values per pose line, got %d" % (path, vals.size)
                )
            T = np.eye(4)
            T[:3, :4] = vals.reshape(3, 4)
            mats.append(T)
    if not mats:
        raise ValueError("%s: no poses parsed" % path)
    return mats


def _load_summary(tracking_log: str) -> dict:
    """Pull the SUMMARY {...} JSON line that the run wrapper wrote into tracking.log."""
    if not os.path.exists(tracking_log):
        return {}
    with open(tracking_log, "r") as fh:
        for line in fh:
            if line.startswith("SUMMARY "):
                try:
                    return json.loads(line[len("SUMMARY "):].strip())
                except json.JSONDecodeError:
                    return {}
    return {}


def _path_length(xyz: np.ndarray) -> float:
    if len(xyz) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def eval_sequence(runs_dir: str, gt_root: str, seq: str) -> dict:
    est_path = os.path.join(runs_dir, seq, "trajectory.tum")
    gt_path = os.path.join(gt_root, "%s.txt" % seq)
    log_path = os.path.join(runs_dir, seq, "tracking.log")

    for p in (est_path, gt_path):
        if not os.path.exists(p):
            raise FileNotFoundError("required input missing: %s" % p)

    # Estimate: TUM (timestamps are frame indices 0,2,4,... due to stride=2).
    traj_est = file_interface.read_tum_trajectory_file(est_path)

    # GT: KITTI 3x4 poses -> give synthetic integer-frame timestamps so evo can
    # associate the strided estimate against the full-rate GT.
    gt_se3 = _kitti_poses_to_se3(gt_path)
    gt_ts = np.arange(len(gt_se3), dtype=float)
    traj_gt = PoseTrajectory3D(poses_se3=gt_se3, timestamps=gt_ts)

    traj_ref, traj_est_sync = sync.associate_trajectories(
        traj_gt, traj_est, max_diff=ASSOC_MAX_DIFF
    )

    # Sim3 alignment (monocular scale recovery) -- the only correct mode here.
    traj_est_aligned = copy.deepcopy(traj_est_sync)
    _r, _t, scale = traj_est_aligned.align(traj_ref, correct_scale=True)

    # ATE (absolute pose error, translation part) on the aligned estimate.
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((traj_ref, traj_est_aligned))
    ate_rmse = float(ape.get_statistic(metrics.StatisticsType.rmse))

    # RPE over 1-metre segments -> translational drift per metre travelled.
    rpe = metrics.RPE(
        metrics.PoseRelation.translation_part,
        delta=1.0,
        delta_unit=metrics.Unit.meters,
        all_pairs=False,
    )
    rpe.process_data((traj_ref, traj_est_aligned))
    rpe_trans = float(rpe.get_statistic(metrics.StatisticsType.rmse))

    summary = _load_summary(log_path)

    # Loop closures: AUTHORITATIVE count from the M-009 run wrapper's SUMMARY
    # (real long_term_lc.lc_count delta, lc_signal_source records the signal).
    # Unlike M-008 this is a measured event count, not a geometric proxy.
    loop_closures_fired = int(summary.get("loop_closures_fired", 0))

    # Geometric loop-snap corroboration (kept from M-008): a GT loop that the
    # aligned estimate also returns near its start.  Corroborating, not the
    # source of truth — the fired count above is authoritative.
    gt_xyz = traj_ref.positions_xyz
    est_xyz = traj_est_aligned.positions_xyz
    gt_len = _path_length(gt_xyz)
    gt_gap = float(np.linalg.norm(gt_xyz[-1] - gt_xyz[0]))
    est_gap = float(np.linalg.norm(est_xyz[-1] - est_xyz[0]))
    gt_is_loop = gt_len > 0 and (gt_gap / gt_len) < 0.05
    loop_closed = bool(gt_is_loop and est_gap < (gt_gap + 5.0))

    return {
        "sequence": seq,
        "ate_rmse_m": round(ate_rmse, ROUND),
        "rpe_translation_m_per_m": round(rpe_trans, ROUND),
        "scale_factor": round(float(scale), ROUND),
        "scale_drift": round(abs(float(scale) - 1.0), ROUND),
        "num_frames": int(traj_ref.num_poses),
        "loop_closure_enabled": bool(summary.get("loop_closure_enabled", False)),
        "loop_closures_fired": loop_closures_fired,
        "lc_signal_source": summary.get("lc_signal_source", "unknown"),
        "loop_closed": loop_closed,
        "gt_start_end_gap_m": round(gt_gap, ROUND),
        "est_start_end_gap_m": round(est_gap, ROUND),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M-009 ATE-RMSE oracle (evo Sim3), reused from M-008")
    ap.add_argument("--runs", default="runs/MEASURED-001",
                    help="directory holding <seq>/trajectory.tum + <seq>/tracking.log")
    ap.add_argument("--gt-root", default=DEFAULT_GT_ROOT,
                    help="directory of KITTI GT pose files <seq>.txt")
    ap.add_argument("--seqs", default="00,09", help="comma-separated KITTI sequences")
    ap.add_argument("--json", action="store_true", help="emit oracle JSON to stdout")
    ap.add_argument("--save-overlay", default=None,
                    help="directory to write metrics.json into (overlay.html is render_overlay.py's job)")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    per_seq = [eval_sequence(args.runs, args.gt_root, s) for s in seqs]
    by_seq = {r["sequence"]: r for r in per_seq}

    ates = [r["ate_rmse_m"] for r in per_seq]
    ate_avg = round(float(np.mean(ates)), ROUND)
    all_finite = all(np.isfinite(a) for a in ates)
    pass_overall = bool(all_finite and ate_avg <= TARGET_ATE_AVG_M)

    # Spec secondary_metrics (deterministic; only emitted when the seq is present).
    secondary = {}
    if "00" in by_seq:
        secondary["ate_rmse_seq00_m"] = by_seq["00"]["ate_rmse_m"]
    if "09" in by_seq:
        secondary["ate_rmse_seq09_m"] = by_seq["09"]["ate_rmse_m"]
        secondary["seq09_loop_closures_fired"] = by_seq["09"]["loop_closures_fired"]
        secondary["seq09_ate_improvement_vs_m007"] = round(
            M007_SEQ09_ATE_M - by_seq["09"]["ate_rmse_m"], ROUND
        )

    oracle = {
        "sequences": per_seq,
        "summary": {
            "ate_rmse_avg_m": ate_avg,
            "target_op": "le",
            "target_value": TARGET_ATE_AVG_M,
            "all_seqs_pass": bool(all_finite),
            "pass_overall": pass_overall,
            **secondary,
        },
    }

    payload = json.dumps(oracle, indent=2, sort_keys=True)

    if args.save_overlay:
        os.makedirs(args.save_overlay, exist_ok=True)
        with open(os.path.join(args.save_overlay, "metrics.json"), "w") as fh:
            fh.write(payload + "\n")

    if args.json or not args.save_overlay:
        sys.stdout.write(payload + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
