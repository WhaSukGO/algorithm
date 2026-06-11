#!/usr/bin/env python3
"""eval_pose_auc.py -- THE ORACLE (the spec's verification_command, Steps 4/7).

M-013 question: is M-011's diff-IRLS pose beat (F-008) robust to a STRONG
baseline? This oracle is M-011's eval_pose_auc.py with EXACTLY ONE behavioural
change on the science path -- a ``--baseline {ransac,magsac}`` switch that
selects the baseline solver family (default ``magsac`` = MAGSAC++,
``cv2.USAC_MAGSAC``, Barath et al. CVPR 2020). Ours (diff-IRLS) is byte-identical
to M-011 and consumes the SAME frozen SuperPoint+LightGlue matches; only the
baseline solver family changes (RANSAC -> MAGSAC++), so the comparison stays
apples-to-apples by construction.

It performs the comparison on ONE fixed set of correspondences:

  baseline = cv2.findEssentialMat(<family>) + recoverPose   (src/pose/baseline_<family>.py)
  ours     = differentiable robust IRLS essential-matrix     (src/pose/diff_irls.py)

BOTH read the IDENTICAL frozen matches cached under ``runs/matches`` (reused
verbatim from M-011 -- the integrity hinge); BOTH are scored by the IDENTICAL
metric (src/metrics/pose_auc.py). The only thing that differs is the baseline
solver. The oracle reports, for BOTH methods, pose AUC@5/10/20; the signed gains
(ours - baseline); the per-pair pose-error delta DISTRIBUTION (so a mean gain
that is one or two lucky pairs is visible as such, per the "report the
distribution, not just the mean" rule); and the ``differentiable_ok`` flag
(torch.autograd.grad finite end-to-end through our pose estimate on every pair --
the M-002/004 discipline gate).

PRIMARY METRIC (spec.goal.metric, with --baseline magsac):
  pose_auc5_gain_vs_magsac_baseline = AUC5_ours - AUC5_baseline  (target: >= +0.01)

ORACLE CONTRACT (pinned -- M-012 / M-011 traps; CLAUDE.md):
  (a) EXIT 0 on ANY clean run. Whether the target is met or cleanly missed lives
      ONLY in the JSON (``target.met``), NEVER in the exit code. A non-zero exit
      on a miss makes a clean falsification un-certifiable (validate_mission.mjs
      needs exit 0) -- see [[gotcha_oracle_exit_mirrors_target]]. The oracle
      exits non-zero ONLY on a genuine error (e.g. missing match cache).
  (b) PURE-JSON ``--out``. The container entrypoint prints a CUDA banner to
      stdout, so ``--out`` writes the result as pure JSON straight to the file
      (no banner), and any consumer of ``--json`` stdout MUST slice from the
      first ``{`` (the M-011 CUDA-banner trap).

DETERMINISM (v3-C -- this is the whole point of an oracle)
----------------------------------------------------------
The oracle re-matches NOTHING (it reads the cached, frozen matches) and adds no
RNG of its own. The baseline's only stochastic ingredient (the USAC/RANSAC draw)
is pinned by ``cv2.setRNGSeed`` to a reported seed; our solver is seeded
identically for its RANSAC initialisation and is otherwise deterministic CPU
float64 linear algebra. Same cached matches + same seed -> byte-identical JSON.

APPLES-TO-APPLES GUARD: both methods iterate the SAME manifest in the SAME order
and every pair contributes one pose error (180 deg on failure), so the pair
count and ordering are identical and recall is over the complete fixed set --
no per-method re-matching, no cherry-picking, no silently dropped pairs.

ASCII-only stdout (cp949 host console, M-009 PYTHONUTF8 trap).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

# Make the sibling solver/metric modules importable (namespace packages under
# src/, same pattern the solvers use to import metrics).
_BASE = Path(__file__).resolve().parents[1]          # M-013/
_SRC = _BASE / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from metrics import pose_auc as pose_auc_mod          # noqa: E402
from pose import diff_irls as irls_mod                # noqa: E402

# The canonical MegaDepth-1500 split is exactly 1500 pairs over scenes 0015+0022.
EXPECTED_PAIRS = {"megadepth1500": 1500}

# A per-pair delta is "meaningful" only beyond this much angular change; smaller
# than this is numerical noise (used only to bucket better/worse/equal counts --
# the AUC gain itself uses the raw errors).
_DELTA_EPS_DEG = 1e-6

# Baseline solver family -> (module name under src/pose, key prefix used by that
# module's result dict for its threshold/conf/seed fields). Default is magsac;
# ransac is kept selectable for an explicit re-check against M-011's weak baseline
# (requires src/pose/baseline_ransac.py to be present in the sandbox).
_BASELINES = {
    "magsac": ("baseline_magsac", "magsac"),
    "ransac": ("baseline_ransac", "ransac"),
}


def _load_baseline(family: str):
    """Import the chosen baseline solver module lazily (so selecting magsac never
    requires baseline_ransac.py to exist, and vice-versa)."""
    mod_name, prefix = _BASELINES[family]
    mod = importlib.import_module(f"pose.{mod_name}")
    return mod, prefix


def _per_pair_delta(baseline_pp, ours_pp):
    """Align the baseline and our per-pair errors BY INDEX and return the signed
    pose-error delta distribution. ``delta_deg = baseline_err - ours_err`` so a
    POSITIVE delta means OUR pose is closer to the GT on that pair. Both lists
    cover the identical fixed pair set, so alignment is exact; we key by index
    defensively rather than assume positional correspondence."""
    base_by_idx = {int(pp["index"]): pp for pp in baseline_pp}
    ours_by_idx = {int(pp["index"]): pp for pp in ours_pp}
    common = sorted(set(base_by_idx) & set(ours_by_idx))

    deltas = []
    rows = []
    for idx in common:
        b = base_by_idx[idx]
        o = ours_by_idx[idx]
        be = float(b["pose_error_deg"])
        oe = float(o["pose_error_deg"])
        d = be - oe
        deltas.append(d)
        rows.append({
            "index": idx,
            "scene": b.get("scene"),
            "baseline_error_deg": be,
            "ours_error_deg": oe,
            "delta_deg": d,                       # + => ours better
            "used_seed": o.get("used_seed"),      # ours fell back to RANSAC pose?
        })

    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    n_better = int((arr > _DELTA_EPS_DEG).sum())
    n_worse = int((arr < -_DELTA_EPS_DEG).sum())
    n_equal = n - n_better - n_worse
    summary = {
        "n": n,
        "n_ours_better": n_better,
        "n_ours_worse": n_worse,
        "n_equal": n_equal,                       # ours == baseline pose (keep-best seed)
        "median_deg": float(np.median(arr)) if n else 0.0,
        "mean_deg": float(arr.mean()) if n else 0.0,
        "p10_deg": float(np.percentile(arr, 10)) if n else 0.0,
        "p90_deg": float(np.percentile(arr, 90)) if n else 0.0,
        "max_gain_deg": float(arr.max()) if n else 0.0,
        "max_loss_deg": float(arr.min()) if n else 0.0,
    }
    return summary, rows


def evaluate(matches_dir: Path, split: str, baseline_family: str, seed: int,
             loss: str, iters: int, c_px: float, gate: bool):
    """The full apples-to-apples comparison on the cached matches in
    ``matches_dir``. Returns the oracle result dict (the authoritative artifact).
    Raises a clear error if the match cache is absent -- the frozen matches
    (reused from M-011) must be present before the oracle can judge."""
    baseline_mod, prefix = _load_baseline(baseline_family)

    manifest_path = matches_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"no match cache at {manifest_path} -- copy M-011's frozen matches "
            f"into {matches_dir} before the oracle (the baseline and ours read "
            f"the IDENTICAL cached matches; the oracle never re-matches)."
        )
    manifest = json.loads(manifest_path.read_text())
    resolved = [p for p in manifest["pairs"] if p.get("resolved")]
    n_pairs = len(resolved)
    expected = EXPECTED_PAIRS.get(split)
    is_full_split = (expected is not None and n_pairs == expected)

    # Same caches, same seed -> deterministic. Baseline first (the number to beat),
    # then ours (with the differentiable_ok gate ON unless explicitly disabled).
    thresh_px = getattr(baseline_mod, f"DEFAULT_{prefix.upper()}_THRESH_PX")
    conf = getattr(baseline_mod, f"DEFAULT_{prefix.upper()}_CONF")
    baseline = baseline_mod.evaluate_baseline(
        matches_dir, thresh_px=thresh_px, conf=conf, seed=seed,
    )
    ours = irls_mod.evaluate_diff(
        matches_dir, loss=loss, iters=iters, c_px=c_px, seed=seed, gate=gate,
    )

    b_auc = baseline["auc"]
    o_auc = ours["auc"]
    gain = {k: float(o_auc[k] - b_auc[k]) for k in o_auc}
    delta_summary, delta_rows = _per_pair_delta(baseline["per_pair"], ours["per_pair"])

    primary = gain["auc5"]
    primary_key = f"pose_auc5_gain_vs_{baseline_family}_baseline"
    target_value = 0.01
    result = {
        "oracle": "eval_pose_auc",
        "split": split,
        "baseline_family": baseline_family,
        "primary_metric": primary_key,
        "matches_dir": str(matches_dir),
        "n_pairs": n_pairs,
        "is_full_split": bool(is_full_split),
        "expected_pairs": expected,
        "matcher": {
            "device": manifest.get("device"),
            "max_keypoints": manifest.get("max_keypoints"),
            "features": manifest.get("lightglue_features"),
            "all_images_resolved": manifest.get("all_images_resolved"),
        },
        "seed": seed,
        "baseline": {
            "method": baseline["method"],
            "thresh_px": baseline[f"{prefix}_thresh_px"],
            "conf": baseline[f"{prefix}_conf"],
            "seed": baseline[f"{prefix}_seed"],
            "auc": b_auc,
        },
        "ours": {
            "method": ours["method"],
            "robust_loss": ours["robust_loss"],
            "irls_iters": ours["irls_iters"],
            "robust_c_px": ours["robust_c_px"],
            "init_seed": ours["init_seed"],
            "n_used_seed": ours["n_used_seed"],
            "differentiable_ok": ours["differentiable_ok"],
            "n_grad_checked": ours["n_grad_checked"],
            "auc": o_auc,
        },
        # ---- the headline numbers ----
        "gain": gain,                                  # ours - baseline, per threshold
        primary_key: primary,                          # spec.goal.metric (primary)
        "per_pair_delta": delta_summary,
        # ---- spec.goal.secondary_metrics, named exactly ----
        "secondary_metrics": {
            "pose_auc5_ours": float(o_auc["auc5"]),
            f"pose_auc5_{baseline_family}_baseline": float(b_auc["auc5"]),
            f"pose_auc10_gain_vs_{baseline_family}_baseline": float(gain["auc10"]),
            f"pose_auc20_gain_vs_{baseline_family}_baseline": float(gain["auc20"]),
            "per_pair_delta_median": float(delta_summary["median_deg"]),
            "differentiable_ok": ours["differentiable_ok"],
        },
        "target": {
            "metric": primary_key,
            "op": "ge",
            "value": target_value,
            "met": bool(primary >= target_value),
        },
        # full per-pair delta distribution last (long; the honest spread).
        "per_pair_delta_rows": delta_rows,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ORACLE: apples-to-apples pose AUC -- a strong MAGSAC++ "
                    "(default) or RANSAC baseline vs the lab differentiable IRLS "
                    "solver on identical frozen SuperPoint+LightGlue correspondences.")
    ap.add_argument("--split", default="megadepth1500",
                    help="dataset split label (megadepth1500). Selects the "
                         "expected pair count for the is_full_split flag.")
    ap.add_argument("--baseline", default="magsac", choices=sorted(_BASELINES),
                    help="baseline solver family (default magsac = MAGSAC++). The "
                         "ONLY science change vs M-011; ours is byte-identical.")
    ap.add_argument("--matches-dir", default=str(_BASE / "runs" / "matches"),
                    help="cached frozen-matcher correspondences (both methods read this).")
    ap.add_argument("--seed", type=int, default=0,
                    help="cv2 RNG seed for the baseline AND our init (reported).")
    ap.add_argument("--loss", default=irls_mod.DEFAULT_LOSS, choices=["huber", "cauchy"])
    ap.add_argument("--iters", type=int, default=irls_mod.DEFAULT_ITERS)
    ap.add_argument("--c-px", type=float, default=irls_mod.DEFAULT_C_PX)
    ap.add_argument("--no-gate", action="store_true",
                    help="skip the differentiable_ok autograd check (faster sanity runs)")
    ap.add_argument("--out", default=None,
                    help="write the result as PURE json to this path (no CUDA banner).")
    ap.add_argument("--json", action="store_true", help="print the result JSON to stdout.")
    args = ap.parse_args(argv)

    result = evaluate(
        Path(args.matches_dir), args.split, args.baseline, args.seed,
        args.loss, args.iters, args.c_px, gate=not args.no_gate,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        b = result["baseline"]["auc"]
        o = result["ours"]["auc"]
        g = result["gain"]
        d = result["per_pair_delta"]
        tag = "FULL" if result["is_full_split"] else f"PARTIAL({result['n_pairs']})"
        print(f"[oracle] split={result['split']} baseline={result['baseline_family']} "
              f"{tag} seed={result['seed']} "
              f"differentiable_ok={result['ours']['differentiable_ok']} "
              f"n_used_seed={result['ours']['n_used_seed']}/{result['n_pairs']}")
        print(f"[oracle] baseline AUC@5/10/20 = "
              f"{b['auc5']:.4f}/{b['auc10']:.4f}/{b['auc20']:.4f}")
        print(f"[oracle] ours     AUC@5/10/20 = "
              f"{o['auc5']:.4f}/{o['auc10']:.4f}/{o['auc20']:.4f}")
        print(f"[oracle] GAIN     AUC@5/10/20 = "
              f"{g['auc5']:+.4f}/{g['auc10']:+.4f}/{g['auc20']:+.4f}")
        print(f"[oracle] per-pair delta: better={d['n_ours_better']} "
              f"worse={d['n_ours_worse']} equal={d['n_equal']} "
              f"median={d['median_deg']:+.4f}deg")
        print(f"[oracle] PRIMARY {result['primary_metric']}={result[result['primary_metric']]:+.4f} "
              f"target>=+{result['target']['value']:.2f} "
              f"MET={result['target']['met']}")

    # ORACLE CONTRACT (a): EXIT 0 on ANY clean run. Target met/missed lives ONLY
    # in result["target"]["met"] (the JSON), NEVER in the exit code -- so a clean
    # falsification stays certifiable (M-012 gotcha). Non-zero exit is reserved
    # for genuine errors (raised above, e.g. a missing match cache).
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
