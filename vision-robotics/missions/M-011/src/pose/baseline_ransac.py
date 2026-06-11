#!/usr/bin/env python3
"""baseline_ransac.py -- the EXTERNAL baseline: cv2 RANSAC two-view pose (Step 3).

This is THE NUMBER TO BEAT. It is the standard, un-tuned, off-the-shelf
relative-pose recovery that every two-view benchmark uses:
``cv2.findEssentialMat(..., method=RANSAC)`` followed by ``cv2.recoverPose``,
consuming the FROZEN SuperPoint+LightGlue correspondences cached by
``frozen_matcher.py``. The lab's differentiable estimator (Step 4) will read
the SAME cached correspondences and be scored by the SAME ``pose_auc`` metric;
the mission passes iff our pose AUC@5 exceeds this baseline's by >= +0.01.

INTEGRITY (do NOT nerf the baseline -- CLAUDE.md hard rule)
----------------------------------------------------------
This baseline is implemented in the conventional, fair way:
* Points are normalised by their OWN intrinsics and the essential matrix is fit
  with an IDENTITY camera, the SuperGlue/LoFTR convention -- so the RANSAC pixel
  threshold is expressed in normalised units (``thresh / mean_focal``), the
  standard choice. No per-pair or per-method tuning.
* ``cv2.recoverPose`` does the cheirality (positive-depth) disambiguation over
  the (up to four) E decompositions; when ``findEssentialMat`` returns stacked
  candidate Es we keep the one with the most cheirality-consistent inliers --
  exactly the reference ``estimate_pose`` does.
A manufactured gain from a deliberately weak baseline would make the whole
mission worthless; this code is the honest reference.

DETERMINISM (v3-C)
------------------
``cv2.findEssentialMat``'s RANSAC draws from OpenCV's global RNG. We call
``cv2.setRNGSeed(seed)`` immediately before every fit so the baseline AUC is
byte-stable across runs (same matches + same seed -> same pose). The seed is a
reported field; the postmortem also notes RANSAC seed stochasticity as an
honest caveat (and the oracle may average over a few seeds so the gain is not
seed noise).

SINGLE-PROCESS, CPU-side: cv2 RANSAC is pure CPU -- no CUDA, no spawn. Reads the
npz match caches; emits nothing but numbers. ASCII-only stdout (cp949 host).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Make the sibling metrics module importable as a script or a module.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from metrics import pose_auc as pose_auc_mod  # noqa: E402

# Standard pose-estimation knobs (NOT tuned per method -- the conventional
# defaults the reference benchmarks use).
DEFAULT_RANSAC_THRESH_PX = 0.5   # pixel inlier threshold (SuperGlue/LoFTR default)
DEFAULT_RANSAC_CONF = 0.99999    # RANSAC confidence
DEFAULT_RANSAC_SEED = 0          # cv2 global RNG seed (reported, for determinism)
MIN_MATCHES = 5                  # 5-point algorithm needs >= 5 correspondences


def _normalize_points(kpts: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixels -> normalised camera coords using K (the SuperGlue convention)."""
    kpts = np.asarray(kpts, dtype=np.float64)
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    out = np.empty_like(kpts)
    out[:, 0] = (kpts[:, 0] - cx) / fx
    out[:, 1] = (kpts[:, 1] - cy) / fy
    return out


def estimate_pose_ransac(
    pts0: np.ndarray,
    pts1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    thresh_px: float = DEFAULT_RANSAC_THRESH_PX,
    conf: float = DEFAULT_RANSAC_CONF,
    seed: int = DEFAULT_RANSAC_SEED,
):
    """cv2 RANSAC essential-matrix pose. Returns (R, t, inlier_mask) or None.

    ``R`` is 3x3, ``t`` is a unit-ish 3-vector (up to scale), ``inlier_mask`` is
    a bool array over the input matches. Returns ``None`` when there are too few
    matches or RANSAC fails to fit -- the caller scores that as a 180-deg pose
    error (honest penalty, never a dropped pair).
    """
    import cv2

    pts0 = np.asarray(pts0, dtype=np.float64)
    pts1 = np.asarray(pts1, dtype=np.float64)
    if pts0.shape[0] < MIN_MATCHES:
        return None

    # Normalised-coordinate formulation (identity camera): threshold becomes
    # pixels / mean-focal -- the standard SuperGlue/LoFTR estimate_pose.
    f_mean = np.mean([K0[0, 0], K1[1, 1], K0[1, 1], K1[0, 0]])
    norm_thresh = thresh_px / float(f_mean)
    n0 = _normalize_points(pts0, K0)
    n1 = _normalize_points(pts1, K1)

    cv2.setRNGSeed(int(seed))  # determinism for the global RANSAC RNG (v3-C)
    E, mask = cv2.findEssentialMat(
        n0, n1, np.eye(3), method=cv2.RANSAC,
        prob=conf, threshold=norm_thresh,
    )
    if E is None or E.shape[0] < 3:
        return None

    # findEssentialMat can return several stacked 3x3 candidate Es; keep the one
    # whose recoverPose yields the most cheirality-consistent inliers.
    best_n = 0
    best = None
    for i in range(0, E.shape[0], 3):
        _E = E[i:i + 3]
        if _E.shape[0] != 3:
            continue
        n_in, R, t, _ = cv2.recoverPose(_E, n0, n1, np.eye(3), 1e9, mask=mask.copy())
        if n_in > best_n:
            best_n = n_in
            best = (R, t[:, 0], (mask.ravel() > 0))
    return best


def evaluate_baseline(matches_dir: Path, thresh_px: float, conf: float, seed: int):
    """Run the RANSAC baseline over every cached pair -> per-pair errors + AUC.

    Iterates the FIXED set in the manifest order (deterministic) so the pair
    count and ordering are identical to what the lab estimator will see. Every
    pair contributes one pose error (180 deg if RANSAC failed), so AUC recall is
    over the complete set.
    """
    manifest_path = matches_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    resolved = [p for p in manifest["pairs"] if p.get("resolved")]

    per_pair = []
    for p in resolved:
        cache = matches_dir / p["cache"]
        d = np.load(cache, allow_pickle=True)
        est = estimate_pose_ransac(
            d["pts0"], d["pts1"], d["K0"], d["K1"],
            thresh_px=thresh_px, conf=conf, seed=seed,
        )
        if est is None:
            err = 180.0
            n_inliers = 0
        else:
            R, t, inl = est
            err = pose_auc_mod.pose_error_for_auc(d["T_0to1"], R, t)
            n_inliers = int(inl.sum())
        per_pair.append({
            "index": int(p["index"]),
            "scene": p["scene"],
            "n_matches": int(d["pts0"].shape[0]),
            "n_inliers": n_inliers,
            "pose_error_deg": float(err),
        })

    errors = [pp["pose_error_deg"] for pp in per_pair]
    auc = pose_auc_mod.pose_auc(errors)
    return {
        "method": "cv2-ransac-recoverpose",
        "ransac_thresh_px": thresh_px,
        "ransac_conf": conf,
        "ransac_seed": seed,
        "n_pairs": len(per_pair),
        "auc": pose_auc_mod.auc_dict_to_named(auc),
        "per_pair": per_pair,
    }


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parents[2]  # M-011/
    ap = argparse.ArgumentParser(
        description="External baseline: cv2 RANSAC essential-matrix pose AUC "
                    "on the frozen-matcher correspondences (the number to beat).")
    ap.add_argument("--matches-dir", default=str(base / "runs" / "matches"))
    ap.add_argument("--thresh-px", type=float, default=DEFAULT_RANSAC_THRESH_PX)
    ap.add_argument("--conf", type=float, default=DEFAULT_RANSAC_CONF)
    ap.add_argument("--seed", type=int, default=DEFAULT_RANSAC_SEED)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    res = evaluate_baseline(Path(args.matches_dir), args.thresh_px, args.conf, args.seed)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        a = res["auc"]
        print(f"[baseline] {res['method']} seed={res['ransac_seed']} "
              f"thr={res['ransac_thresh_px']}px pairs={res['n_pairs']}")
        print(f"[baseline] AUC@5={a['auc5']:.4f} AUC@10={a['auc10']:.4f} "
              f"AUC@20={a['auc20']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
