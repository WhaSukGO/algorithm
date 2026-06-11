# Mission M-012 — postmortem

**Title**: Does the differentiable IRLS pose refinement generalize? — ScanNet-1500 (Rung-4 attempt)
**Status**: done (outcome: **falsified**)
**Started**: 2026-06-01T12:00:00Z
**Finished**: 2026-06-01T11:30:00Z
**Iterations used**: 17 / 22 (5 budget remaining; falsified, not exhausted)

## Hypothesis under test (Organ ②)
A-001's differentiable IRLS (Cauchy) essential-matrix refinement, applied to
frozen SuperPoint+LightGlue matches on **ScanNet-1500 (indoor)** WITHOUT
re-tuning, **beats cv2-RANSAC pose AUC@5 by ≥ +0.01** — i.e. the M-011 win
(F-008, +0.0279 on outdoor MegaDepth-1500) generalizes to a second benchmark
and a new domain. Prediction: `delta_vs_baseline ≥ +0.01 AUC@5`.

**Result: FALSIFIED.** The prediction did not hold.

## Goal
- Metric: `pose_auc5_gain_vs_ransac_baseline`
- Baseline: cv2-RANSAC `recoverPose`, AUC@5 = 0.1569 (a healthy indoor number — low-texture ScanNet is intrinsically harder than MegaDepth's 0.4291; the reference is the honest standard solver, not nerfed)
- Target: `ge +0.01`
- **Achieved (evaluator-verified): +0.00525** (ours AUC@5 = 0.1622) — below the +0.01 generalization bar
- Secondary: +0.0077 @10 / +0.0078 @20

## Approach
Copied M-011's A-001 solver spine **byte-for-byte** (SHA256-verified):
`diff_irls.py`, `baseline_ransac.py`, `frozen_matcher.py`, `pose_auc.py`, and
the oracle — with every hyperparameter (RANSAC seed=0, thresh 0.5px, Cauchy
c=1.5px, IRLS iters=10) and the frozen LightGlue SHA pinned identical to M-011.
The **only** new module was `src/data/scannet.py` (the ScanNet-1500 loader,
mirroring `megadepth.py`'s interface), plus a thin `megadepth.py` dispatch shim
so the frozen matcher stayed unmodified. Tiny-first (10 pairs) before the full
1500. The single permitted change vs M-011 was the dataset — that is the
generalization test.

## What worked
- Apples-to-apples integrity held: byte-identical front-end + solver + seed, only the dataset changed. The evaluator independently re-ran the oracle and re-derived +0.0052541907934656185 byte-for-byte (deterministic oracle, also proving v3-C determinism).
- Env stayed invisible plumbing: build + ScanNet-1500 (1.09 GB) fetch + full run all ran turn-free via the `blocked`/`pending_job` path — zero research budget on infrastructure.
- The geometry wired correctly first try (baseline indoor AUC@5=0.1569 is healthy, not garbage-near-zero), validated on the tiny set before the full run.

## What didn't (or what's still uncertain)
- The IRLS refinement **rarely beat its own RANSAC seed** on indoor matches: 1235/1500 pairs (~82%) kept-best back to the seed (ours == baseline pose, zero contribution). The effect lives in only 265 refined pairs: 143 better / 105 worse / 1252 equal — a far thinner margin than M-011's outdoor 228-vs-42.
- The per-pair **mean delta is negative** (−0.40 deg; max gain +138.5 / max loss −134.8). The thin positive AUC@5 gain comes from tightening many small-error pairs under the 5° knee while a handful regress badly in the tail.
- Two harness defects surfaced and were fixed without touching the science: (1) the `differentiable_ok` gate conflated sub-8-match unposable pairs (grad_finite=None) with non-finite-gradient failures (iter-13 gate-accounting fix; AUC byte-identical); (2) the oracle's process exit mirrored the target, making a clean falsification structurally un-certifiable (iter-18 exit-decoupling fix — now the lab-wide pattern for all v3.3 falsifications).

## Honest caveats
- Single fixed RANSAC seed=0 (not seed-averaged) — the gain is one seed's draw.
- The gain is **positive in sign** (+0.0053), so this is a *magnitude* falsification of the +0.01 generalization prediction, NOT a `delta ≤ 0` directional falsification (the spec's `falsifiable_by`). The win did not reverse; it shrank below the bar.
- Single benchmark (ScanNet-1500), indoor low-texture only — falsifies generalization to *this* domain, not to all second benchmarks.
- Translation error is angular (E is up-to-scale), so AUC is scale-free.

## Belief update (for BET-1)
The M-011 differentiable-IRLS pose win does **not** generalize above the +0.01
bar to indoor ScanNet-1500 (+0.0053 << +0.0279). The win re-scopes toward a
**MegaDepth/outdoor-leaning effect**: outdoor high-overlap matches give the
robust refinement enough leverage to beat RANSAC's hard threshold on ~15% of
pairs; indoor low-texture matches leave ~82% of pairs unrefined and the net
per-pair effect slightly negative. BET-1's generalization claim is weakened —
this is `evidence_against`.
