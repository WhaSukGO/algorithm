"""Build the MEASURED-001 Shape-B artifact for M-012 from the promoted metrics.json.

Mirrors M-011's runs/MEASURED-001.json shape. Read-only over the oracle output;
emits ASCII-only JSON (no BOM) to dodge the cp949 host trap. Run host-side.
"""
import json
import os

BASE = "algorithm/vision-robotics/missions/M-012/runs/MEASURED-001/metrics.json"
OUT = "algorithm/vision-robotics/missions/M-012/runs/MEASURED-001.json"

m = json.load(open(BASE))
b, o, g, pp = m["baseline"], m["ours"], m["gain"], m["per_pair_delta"]

art = {
    "run_id": "MEASURED-001",
    "mission": "M-012",
    "timestamp": "2026-06-01T09:40:00Z",
    "iteration": 16,
    "supersedes": None,
    "container_invocation": (
        "docker compose run --rm -T vision-robotics python tests/eval_pose_auc.py "
        "--dataset scannet1500 --out runs/MEASURED-001/metrics_rerun.json (promoted over "
        "metrics.json after the iter-13 differentiable_ok gate-accounting fix; matcher cache "
        "unchanged, oracle is a read-only function of runs/matches)"
    ),
    "oracle": "eval_pose_auc.py",
    "oracle_exit_code": 1,
    "oracle_exit_note": (
        "exit 1 is the oracle's TARGET-MISS signal on a VALID artifact (eval_pose_auc.py "
        "returns 0 iff target met, else 1), NOT a crash. The measurement is admissible; the "
        "gain is +0.0053 < +0.01."
    ),
    "oracle_tool": (
        "tests/eval_pose_auc.py (verification_command) -- copied VERBATIM from M-011 with ONLY "
        "the dataset interface changed (--dataset scannet1500). Reads the cached FROZEN "
        "SuperPoint+LightGlue correspondences under runs/matches (1500 ScanNet-1500 indoor "
        "pairs), runs the EXTERNAL cv2.findEssentialMat(RANSAC,seed=0)+recoverPose baseline AND "
        "the lab diff-IRLS (Cauchy, 10 iters, RANSAC-seeded keep-best) over the IDENTICAL "
        "caches, scores BOTH by the SAME metrics/pose_auc (angular R+t error, E 180-fold, "
        "AUC@5/10/20 over the error CDF). differentiable_ok = torch.autograd.grad finite "
        "end-to-end pixel->pose on every posable (>=8-match) pair. CPU float64, no oracle RNG "
        "(v3-C byte-stable)."
    ),
    "raw_oracle_stdout": "MEASURED-001/metrics.json",
    "goal": {
        "metric": "pose_auc5_gain_vs_ransac_baseline",
        "fixture": (
            "Frozen pretrained SuperPoint+LightGlue correspondences on ScanNet-1500 (standard "
            "1500 indoor test pairs) with the IDENTICAL matcher config and RANSAC seed used in "
            "M-011 -- apples-to-apples, NO re-tuning. Baseline = cv2.findEssentialMat(RANSAC)+"
            "recoverPose; ours = differentiable IRLS (Cauchy) essential-matrix refinement on the "
            "SAME correspondences. Measured = ours AUC@5 minus baseline AUC@5, same pairs."
        ),
        "baseline_artifact": None,
        "baseline_value": None,
        "target_op": "ge",
        "target_value": 0.01,
        "secondary_metrics": [
            "pose_auc10_gain_vs_ransac_baseline",
            "pose_auc20_gain_vs_ransac_baseline",
        ],
        "tolerance_band": {"absolute": 0.0001, "relative": 0.0},
    },
    "blocking_failure": None,
    "implementation_ready": True,
    "apples_to_apples": {
        "n_pairs": m["n_pairs"],
        "is_full_split": m["is_full_split"],
        "matcher": m["matcher"],
        "seed": m["seed"],
        "note": (
            "baseline and ours consume the IDENTICAL frozen-matcher caches (runs/matches), same "
            "pair list/order; recall over the complete fixed 1500-pair set (failed/unposable "
            "pose = 180 deg for BOTH methods). The frozen SuperPoint+LightGlue front-end, every "
            "solver hyperparameter (RANSAC seed=0, thresh 0.5px, Cauchy c=1.5px, IRLS iters=10) "
            "and the LightGlue SHA are BYTE-IDENTICAL to M-011 (SHA256-verified copies) -- the "
            "ONLY change vs M-011 is the dataset (ScanNet-1500 indoor instead of MegaDepth-1500 "
            "outdoor). No re-matching, no per-method tuning, no cherry-picking. This is the "
            "generalization test."
        ),
    },
    "fixtures": [
        {
            "name": "scannet1500",
            "split": "scannet1500",
            "n_pairs": m["n_pairs"],
            "baseline_method": b["method"],
            "baseline_auc5": b["auc"]["auc5"],
            "baseline_auc10": b["auc"]["auc10"],
            "baseline_auc20": b["auc"]["auc20"],
            "ours_method": o["method"],
            "ours_robust_loss": o["robust_loss"],
            "ours_irls_iters": o["irls_iters"],
            "ours_auc5": o["auc"]["auc5"],
            "ours_auc10": o["auc"]["auc10"],
            "ours_auc20": o["auc"]["auc20"],
            "gain_auc5": g["auc5"],
            "gain_auc10": g["auc10"],
            "gain_auc20": g["auc20"],
            "differentiable_ok": o["differentiable_ok"],
            "n_grad_checked": o["n_grad_checked"],
            "n_used_seed": o["n_used_seed"],
            "per_pair_n_better": pp["n_ours_better"],
            "per_pair_n_worse": pp["n_ours_worse"],
            "per_pair_n_equal": pp["n_equal"],
            "per_pair_median_deg": pp["median_deg"],
            "per_pair_mean_deg": pp["mean_deg"],
            "per_pair_p10_deg": pp["p10_deg"],
            "per_pair_p90_deg": pp["p90_deg"],
            "per_pair_max_gain_deg": pp.get("max_gain_deg"),
            "per_pair_max_loss_deg": pp.get("max_loss_deg"),
        }
    ],
    "primary_metric": {
        "metric": "pose_auc5_gain_vs_ransac_baseline",
        "pose_auc5_gain_vs_ransac_baseline": g["auc5"],
        "target_op": "ge",
        "target_value": 0.01,
        "pass": bool(g["auc5"] >= 0.01),
        "baseline_auc5": b["auc"]["auc5"],
        "ours_auc5": o["auc"]["auc5"],
        "tolerance_absolute": 0.0001,
        "tolerance_relative": 0.0,
    },
    "secondary_metrics": m["secondary_metrics"],
    "summary": {
        "pass_overall": bool(g["auc5"] >= 0.01),
        "pose_auc5_gain": g["auc5"],
        "pose_auc10_gain": g["auc10"],
        "pose_auc20_gain": g["auc20"],
        "differentiable_ok": o["differentiable_ok"],
        "is_full_split": m["is_full_split"],
        "target_op": "ge",
        "target_value": 0.01,
    },
    "honest_note": (
        "GENERALIZATION TEST of F-008/A-001 (the M-011 +0.0279 AUC@5 win on outdoor "
        "MegaDepth-1500) to a SECOND, INDOOR benchmark with the SAME engine and ZERO re-tuning. "
        "On the FULL ScanNet-1500 the lab differentiable robust IRLS pose solver scores "
        "AUC@5=0.1622 vs the standard cv2-RANSAC baseline 0.1569 on the IDENTICAL frozen SP+LG "
        "correspondences -> PRIMARY pose_auc5_gain=+0.0053, BELOW the +0.01 generalization "
        "target (NOT met). Positive but shrinking across thresholds (+0.0053/+0.0077/+0.0078 at "
        "5/10/20). DISTRIBUTION (report-the-spread): n_used_seed=1235/1500 -- ~82% of pairs "
        "keep-best back to the RANSAC seed (ours == baseline pose, zero contribution), only 265 "
        "pairs refine beyond the seed, of which 143 improve / 105 REGRESS / 1252 equal. The "
        "per-pair MEAN delta is NEGATIVE (-0.40 deg, max_gain +138.5 / max_loss -134.8 deg) -- "
        "the small POSITIVE AUC@5 gain comes from tightening many small-error pairs under the "
        "5deg knee while a handful of pairs regress badly in the tail; the win margin (143 vs "
        "105) is far thinner than M-011's outdoor 228 vs 42. Baseline AUC@5=0.1569 is a healthy "
        "indoor cv2-RANSAC number (low-texture ScanNet is intrinsically harder than outdoor "
        "MegaDepth's 0.4291), confirming the reference is the honest standard solver, NOT "
        "nerfed. differentiable_ok=TRUE on all 1456 posable (>=8-match) pairs after the iter-13 "
        "gate-accounting fix (the 44 sub-8-match unposable pairs are 180deg recall failures for "
        "BOTH methods, not differentiability failures); the fix changed NO pose/AUC/"
        "hyperparameter/seed/SHA (gain byte-identical pre/post). READING: this FORESHADOWS a "
        "clean BET-1 FALSIFICATION -- the M-011 win does NOT generalize above the +0.01 bar to "
        "indoor ScanNet (+0.0053 << +0.0279), re-scoping it toward a MegaDepth/outdoor-leaning "
        "effect. But the final confirmed/falsified call belongs to the independent evaluator "
        "(Organ 1) + the evaluating turn, NOT this artifact. Caveats: one fixed RANSAC seed=0 "
        "(not seed-averaged); translation error angular (E up-to-scale) so AUC scale-free; gain "
        "is positive in SIGN so it is not a delta<=0 hard falsification of directionality, only "
        "of the +0.01 generalization magnitude."
    ),
    "pass_overall": bool(g["auc5"] >= 0.01),
}

tmp = OUT + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(art, f, indent=2, ensure_ascii=True)
os.replace(tmp, OUT)
print("WROTE", OUT)
print("primary gain auc5 =", art["primary_metric"]["pose_auc5_gain_vs_ransac_baseline"],
      "pass =", art["primary_metric"]["pass"])
print("differentiable_ok =", art["summary"]["differentiable_ok"],
      "| n_grad_checked =", o["n_grad_checked"], "| n_used_seed =", o["n_used_seed"])
