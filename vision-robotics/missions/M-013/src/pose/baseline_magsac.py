#!/usr/bin/env python3
"""baseline_magsac.py -- the STRONG external baseline: MAGSAC++ two-view pose (Step 3).

This is M-013's NUMBER TO BEAT. It is a byte-faithful copy of M-011's
``baseline_ransac.py`` with EXACTLY ONE science change: the robust estimator
inside ``cv2.findEssentialMat`` switches from ``method=cv2.RANSAC`` to
``method=cv2.USAC_MAGSAC`` (MAGSAC++, Barath et al. CVPR 2020). Everything else
-- the normalised-identity-camera formulation, the 0.5px / mean-focal threshold,
the 0.99999 confidence, the cv2 RNG seed, the cheirality pick over stacked Es --
is IDENTICAL to M-011's RANSAC baseline. It consumes the SAME FROZEN
SuperPoint+LightGlue correspondences cached by ``frozen_matcher.py`` (reused
verbatim from M-011), and the lab's differentiable estimator reads the SAME
caches and is scored by the SAME ``pose_auc`` metric. M-013 confirms iff our
pose AUC@5 exceeds THIS strong baseline's by >= +0.01.

WHY MAGSAC++ (the audit's doubt about F-008)
--------------------------------------------
F-008 (M-011) beat plain cv2-RANSAC by +0.0279 AUC@5, but the independent audit
flagged RANSAC as a WEAK baseline. MAGSAC++ is the modern standard robust
estimator (marginalises over the inlier threshold, no hard sigma to tune). If
the differentiable refinement still wins here, the result is defensible (a real,
near-Rung-4 beat). If it loses, the honest conclusion is that most of the M-011
gain was vs a weak baseline. Swapping ONLY the baseline solver family keeps the
comparison apples-to-apples.

INTEGRITY (do NOT nerf the baseline -- CLAUDE.md hard rule)
----------------------------------------------------------
This baseline is implemented in the conventional, fair way:
* Points are normalised by their OWN intrinsics and the essential matrix is fit
  with an IDENTITY camera, the SuperGlue/LoFTR convention -- so the pixel
  threshold is expressed in normalised units (``thresh / mean_focal``), the
  standard choice. No per-pair or per-method tuning; the threshold/conf/seed are
  the EXACT values M-011's RANSAC baseline used.
* ``cv2.recoverPose`` does the cheirality (positive-depth) disambiguation over
  the (up to four) E decompositions; when ``findEssentialMat`` returns stacked
  candidate Es we keep the one with the most cheirality-consistent inliers --
  exactly the reference ``estimate_pose`` does.
A manufactured gain from a deliberately weak baseline would make the whole
mission worthless; this code is the honest strong reference.

DETERMINISM (v3-C)
------------------
``cv2.findEssentialMat``'s USAC draws from OpenCV's global RNG. We call
``cv2.setRNGSeed(seed)`` immediately before every fit so the baseline AUC is
byte-stable across runs (same matches + same seed -> same pose). The seed is a
reported field.

SINGLE-PROCESS, CPU-side: cv2 USAC_MAGSAC is pure CPU -- no CUDA, no spawn. Reads
the npz match caches; emits nothing but numbers. ASCII-only stdout (cp949 host).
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

# Standard pose-estimation knobs (NOT tuned per method -- the EXACT conventional
# defaults M-011's RANSAC baseline used; only the solver family changes below).
DEFAULT_MAGSAC_THRESH_PX = 0.5   # pixel inlier threshold (SuperGlue/LoFTR default)
DEFAULT_MAGSAC_CONF = 0.99999    # robust-estimator confidence
DEFAULT_MAGSAC_SEED = 0          # cv2 global RNG seed (reported, for determinism)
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


def estimate_pose_magsac(
    pts0: np.ndarray,
    pts1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    thresh_px: float = DEFAULT_MAGSAC_THRESH_PX,
    conf: float = DEFAULT_MAGSAC_CONF,
    seed: int = DEFAULT_MAGSAC_SEED,
):
    """cv2 MAGSAC++ essential-matrix pose. Returns (R, t, inlier_mask) or None.

    ``R`` is 3x3, ``t`` is a unit-ish 3-vector (up to scale), ``inlier_mask`` is
    a bool array over the input matches. Returns ``None`` when there are too few
    matches or the solver fails to fit -- the caller scores that as a 180-deg
    pose error (honest penalty, never a dropped pair).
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

    cv2.setRNGSeed(int(seed))  # determinism for the global USAC RNG (v3-C)
    E, mask = cv2.findEssentialMat(
        n0, n1, np.eye(3), method=cv2.USAC_MAGSAC,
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
    """Run the MAGSAC++ baseline over every cached pair -> per-pair errors + AUC.

    Iterates the FIXED set in the manifest order (deterministic) so the pair
    count and ordering are identical to what the lab estimator will see. Every
    pair contributes one pose error (180 deg if the solver failed), so AUC recall
    is over the complete set.
    """
    manifest_path = matches_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    resolved = [p for p in manifest["pairs"] if p.get("resolved")]

    per_pair = []
    for p in resolved:
        cache = matches_dir / p["cache"]
        d = np.load(cache, allow_pickle=True)
        est = estimate_pose_magsac(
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
        "method": "cv2-magsac-recoverpose",
        "magsac_thresh_px": thresh_px,
        "magsac_conf": conf,
        "magsac_seed": seed,
        "n_pairs": len(per_pair),
        "auc": pose_auc_mod.auc_dict_to_named(auc),
        "per_pair": per_pair,
    }


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parents[2]  # M-013/
    ap = argparse.ArgumentParser(
        description="STRONG external baseline: cv2 MAGSAC++ essential-matrix pose "
                    "AUC on the frozen-matcher correspondences (the number to beat).")
    ap.add_argument("--matches-dir", default=str(base / "runs" / "matches"))
    ap.add_argument("--thresh-px", type=float, default=DEFAULT_MAGSAC_THRESH_PX)
    ap.add_argument("--conf", type=float, default=DEFAULT_MAGSAC_CONF)
    ap.add_argument("--seed", type=int, default=DEFAULT_MAGSAC_SEED)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    res = evaluate_baseline(Path(args.matches_dir), args.thresh_px, args.conf, args.seed)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        a = res["auc"]
        print(f"[baseline] {res['method']} seed={res['magsac_seed']} "
              f"thr={res['magsac_thresh_px']}px pairs={res['n_pairs']}")
        print(f"[baseline] AUC@5={a['auc5']:.4f} AUC@10={a['auc10']:.4f} "
              f"AUC@20={a['auc20']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
