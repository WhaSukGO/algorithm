#!/usr/bin/env python3
"""pose_auc.py -- two-view relative-pose error + AUC@5/10/20 (Step 3).

The SCORING half of the apples-to-apples comparison. Given an estimated
relative pose (R, t) and the GT relative pose ``T_0to1`` for a pair, this
module computes the standard MegaDepth-1500 pose error and aggregates the
per-pair errors into pose AUC@5/10/20 over the error CDF -- the IDENTICAL
metric for both the cv2-RANSAC baseline and the lab differentiable estimator.
The only thing that differs between the two methods is the (R, t) handed in;
the error and AUC machinery here is shared, so the reported gain is a true
comparison.

PROTOCOL (the SuperGlue / LoFTR / LightGlue convention -- match the anchors)
---------------------------------------------------------------------------
* Translation is recovered up to scale from the essential matrix, so the
  translation error is the ANGLE between the estimated and GT translation
  directions, folded by the 180-deg sign ambiguity of E (``min(e, 180-e)``).
* Rotation error is the geodesic angle ``arccos((tr(R_est^T R_gt) - 1) / 2)``.
* The per-pair pose error used for AUC is ``max(error_R, error_t)`` in degrees
  -- a pair only "passes" a threshold if BOTH rotation and translation are
  within it.
* ``pose_auc`` integrates the recall-vs-error curve up to each threshold and
  normalises by the threshold, yielding a value in [0, 1] (reported x100 by
  some papers; we keep [0,1] and let the oracle/postmortem state the scale).

DETERMINISM (v3-C): pure numpy, no RNG, no torch -- same errors in, byte-stable
AUC out. ASCII-only stdout (cp949 host console).
"""
from __future__ import annotations

import numpy as np

# Standard MegaDepth-1500 AUC thresholds (degrees).
AUC_THRESHOLDS = (5.0, 10.0, 20.0)


def angle_error_mat(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle (deg) between two rotation matrices."""
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(np.rad2deg(np.abs(np.arccos(cos))))


def angle_error_vec(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle (deg) between two vectors (direction error, magnitude-free)."""
    n = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if n == 0.0:
        return 180.0
    cos = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cos)))


def compute_pose_error(T_0to1: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Return (error_t_deg, error_R_deg) vs the GT relative pose T_0to1.

    Translation error folds the E sign ambiguity via ``min(e, 180 - e)`` so a
    flipped-direction translation (geometrically identical for an essential
    matrix) is not double-counted.
    """
    R_gt = np.asarray(T_0to1)[:3, :3]
    t_gt = np.asarray(T_0to1)[:3, 3]
    error_t = angle_error_vec(np.asarray(t).reshape(3), np.asarray(t_gt).reshape(3))
    error_t = min(error_t, 180.0 - error_t)
    error_R = angle_error_mat(np.asarray(R), R_gt)
    return error_t, error_R


def pose_error_for_auc(T_0to1: np.ndarray, R, t) -> float:
    """Single scalar per-pair pose error = max(error_R, error_t) in degrees.

    A failed estimate (R or t is None -- e.g. RANSAC could not fit) counts as
    the worst-case 180 deg so a method is honestly penalised for not producing
    a pose, never silently dropped (apples-to-apples: same pair count in/out).
    """
    if R is None or t is None:
        return 180.0
    error_t, error_R = compute_pose_error(T_0to1, R, t)
    return max(error_R, error_t)


def pose_auc(errors, thresholds=AUC_THRESHOLDS) -> dict[float, float]:
    """AUC of the recall-vs-pose-error curve up to each threshold (deg).

    Standard SuperGlue/LoFTR implementation: sort the per-pair errors, build the
    cumulative recall, then for each threshold trapezoid-integrate recall over
    error in ``[0, t]`` and normalise by ``t``. Returns ``{thresh: auc in [0,1]}``.
    Errors must already include EVERY pair (failed poses as 180) so recall is
    over the full fixed set, not just the pairs that solved.
    """
    errors = np.asarray(list(errors), dtype=np.float64)
    if errors.size == 0:
        return {float(t): 0.0 for t in thresholds}
    sort_idx = np.argsort(errors)
    errors = errors[sort_idx]
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    out: dict[float, float] = {}
    for t in thresholds:
        last_index = int(np.searchsorted(errors, t))
        r = np.r_[recall[:last_index], recall[last_index - 1]]
        e = np.r_[errors[:last_index], t]
        out[float(t)] = float(np.trapz(r, x=e) / t)
    return out


def auc_dict_to_named(auc: dict[float, float]) -> dict[str, float]:
    """{5.0: ...} -> {'auc5': ..., 'auc10': ..., 'auc20': ...} for JSON output."""
    named = {}
    for t, v in auc.items():
        named[f"auc{int(round(t))}"] = v
    return named


if __name__ == "__main__":
    # Tiny self-check on synthetic errors (no data needed): identity-perfect
    # poses give AUC ~1.0; all-failed (180 deg) give AUC ~0.0.
    import json

    perfect = pose_auc(np.zeros(50))
    awful = pose_auc(np.full(50, 180.0))
    mixed = pose_auc(np.array([1.0, 3.0, 7.0, 30.0, 90.0]))
    print(json.dumps({
        "perfect_auc": auc_dict_to_named(perfect),
        "awful_auc": auc_dict_to_named(awful),
        "mixed_auc": auc_dict_to_named(mixed),
    }, indent=2))
    assert perfect[5.0] > 0.99 and awful[5.0] < 0.01, "pose_auc self-check failed"
    print("[pose_auc] self-check OK")
