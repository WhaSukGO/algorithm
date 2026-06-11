# Mission M-013 — postmortem

**Title**: Is the differentiable-pose beat robust to a STRONG baseline? — MAGSAC++ on MegaDepth-1500 (A2)
**Status**: done (outcome: **falsified**)
**Started**: 2026-06-01T20:40:00.000Z
**Finished**: 2026-06-01T12:45:00Z
**Iterations used**: 13 / 20

## Hypothesis (Organ ②)
A-001's differentiable IRLS (Cauchy) essential-matrix refinement, on the SAME
frozen SuperPoint+LightGlue matches and seed as M-011 (MegaDepth-1500, **zero
re-tuning**), beats a MODERN strong robust baseline (MAGSAC++ /
`cv2.USAC_MAGSAC`) on pose AUC@5 by ≥ +0.01 — i.e. the M-011 beat (F-008) is
**not** merely an artifact of comparing against a weak vanilla-RANSAC baseline.

**Falsifiable by**: delta ≤ 0 vs MAGSAC++ on full MegaDepth-1500.

## Goal
- Metric: `pose_auc5_gain_vs_magsac_baseline` (ours AUC@5 − MAGSAC++ AUC@5)
- Baseline (this mission): MAGSAC++ `cv2.USAC_MAGSAC`, AUC@5 = **0.5724**
- Target: `ge` **+0.01**
- Achieved: **−0.11544** (verdict-confirmed, re-derived by the independent evaluator)

## Approach
M-013 is M-011 with **exactly one** science change: the baseline solver switched
from `cv2.findEssentialMat(..., cv2.RANSAC, ...)` to `cv2.USAC_MAGSAC` (MAGSAC++),
keeping the same threshold (0.5 px), confidence (0.99999), seed (0), and
normalised-identity-camera formulation. "Ours" (diff-IRLS) was copied
**byte-identical** from M-011 and consumed the **byte-identical** frozen
SuperPoint+LightGlue match cache (1500 pairs, verified by sha256) — so the only
variable vs F-008 is the baseline solver family.

## What worked
- **Apples-to-apples by construction**: byte-identical solver + caches meant ours
  AUC@5 = 0.4570 reproduced M-011 **exactly** — the comparison isolates the
  baseline change cleanly.
- **Strong-baseline confirmation**: MAGSAC++ AUC@5 = 0.5724 ≫ cv2-RANSAC 0.4291 —
  directly validating AUDIT-001 / F-009's doubt that RANSAC was a weak baseline.
- **Organ-① independence held**: the evaluator re-ran the oracle in a fresh
  container and re-derived −0.11544 byte-identically before grading.

## What didn't (or what's still uncertain)
- The hypothesis was **falsified**: against MAGSAC++ the diff-IRLS *loses* by
  −0.1154 AUC@5 (negative at all three thresholds: −0.1154 / −0.0888 / −0.0574 at
  5/10/20; ours better on 516 / worse on 984 / equal 0 of 1500).
- **Root cause**: the diff-IRLS is **RANSAC-seeded** and only mildly reweights from
  that init — it inherits RANSAC-quality hypotheses and cannot recover the gains
  MAGSAC++ wins from a better hypothesis-sampling strategy. Most of F-008's +0.0279
  was a weak-baseline artifact, not a property of the differentiable refinement.

## Honest caveats
- Single seed (seed=0), not seed-averaged — but −0.1154 across 1500 pairs is far
  too large to be seed noise.
- "Ours" init is RANSAC, not MAGSAC: this tests the **F-008 claim as stated**
  (diff-IRLS-on-RANSAC-init vs MAGSAC++), NOT diff-IRLS seeded from a MAGSAC++ pose.
- The diff-IRLS contribution is confined to a minority of pairs; the per-pair mean
  delta is negative (−0.53 deg).
