# Mission M-005 — postmortem

**Title**: Longitudinal mono-modal T1↔T1 registration on real OpenNeuro ds007328 sub-001 (3 sessions, 6–31 days apart)
**Status**: done
**Started**: 2026-05-30T00:30:00.000Z
**Finished**: 2026-05-30T01:38:00.000Z
**Iterations used**: 9 / 12

## Goal
- Metric: `rmse_vs_simpleitk_max` (worst-case RMSE in the fixed frame, graded against the SITK oracle's relative band)
- Baseline: none (data-swap validation, no prior artifact)
- Target: `le` — `max(our_rmse) ≤ 1.15 × max(oracle_rmse) + 1e-3` AND `differentiable_ok == True` on all 3 fixtures (tolerance band: absolute 1e-3, relative 0.15)
- Achieved: `our_rmse_max = 0.11140` ≤ threshold `0.13240` (cleared by ~16%); `differentiable_ok = true` on all 3 → **PASS**

## Approach
M-005 was a deliberate **data-swap validation**: take M-004's differentiable-IR stack, strip it back to mono-modal SSD (T1↔T1 intensity correspondence holds for the same subject + scanner), and point it at *real* longitudinal pairs instead of synthetic warps. The misalignment is genuine session-to-session head pose plus minor scan-day intensity variance on sub-001 of OpenNeuro ds007328 (3 sessions 6/25/31 days apart). Almost all numerics were reused: `shared/{warp, pyramid, regularizers, similarity}` imported directly, and thin `src/{register, iclk, implicit_diff}.py` were verbatim ports of M-002's bspline path (the affine driver was dropped — all 3 fixtures are `model="bspline"`). The forward solver is coarse-to-fine forward-additive FFD Levenberg–Marquardt; the backward is the DEQ-style Gauss-Newton implicit-function-theorem solve (Bai 2019) that assembles `H = 2·JᵀJ (+ H_R)` from forward-warp finite differences — never an autograd double-backward through `grid_sample`. Oracle: SITK `MeanSquares` + `BSplineTransform` on the same real pairs, run in Docker via PowerShell with the explicit M-005 tolerance band.

## What worked
- **Verbatim reuse paid off.** The M-002 ports needed zero algorithm changes — Steps 1, 2, 4 were copies with M-005-context docstrings; Steps 3 and 5 turned out to be no-ops (regularizer already wired through `shared/`, oracle already accepts `--data data/m005/`). The whole stack ran end-to-end on the first real-data invocation (iter 7), exit 0.
- **We beat the oracle on every fixture.** our_rmse / oracle_rmse: f1 0.11140 / 0.11426, f2 0.08978 / 0.09295, f3 0.08719 / 0.08945 — our worst case is below SITK's worst case.
- **Differentiability held on real 256² data.** `differentiable_ok = true` on all 3 fixtures with targets `[moving_image, params[control_grid]]`; the GN-Hessian IFT backward fired with no `grid_sample` double-backward error — the exact property M-002 iter-15 violated (pillar trap #5 stayed clear).
- **SSD was sufficient.** `params_l2` (26–32) is sane and consistent across pairs; no fixture needed the NCC fallback, confirming no meaningful bias-field drift between sessions.
- **Deterministic oracle.** SITK MeanSquares is a dense metric with no stochastic voxel sampling, so `oracle_rmse` is byte-stable run-to-run — unlike M-004's Mattes-MI (~3.8% jitter).

## What didn't (or what's still uncertain)
- The headline finite-difference gradient check uses a 48×48 smooth synthetic pair, not real f1, because a directional FD of the loosely-converged LM solver on real 256² data lands on the float32 quantization floor (M-004 iter-13 lesson). Real f1 differentiability is certified separately via the oracle's `differentiable_ok` property, but the exact IFT gradient *magnitude* on real data is not validated above the float32 floor.
- No annealing of `λ_bend`: the port uses a constant `λ_bend = 1e-2` with per-level reset (M-002/M-004 convention). It was never needed here (no over-smoothing observed), but annealing remains untested on this data.

## Honest caveats
- **Single-run measurement.** One eval per fixture, no repeated runs or statistical error bars on the RMSE. The ~16% margin over threshold makes the verdict robust, but it is not a distribution.
- **Single subject, 3 slices.** All 3 fixtures are middle-axial slices from one subject (sub-001) of one dataset. This validates the algorithm on real intra-subject longitudinal motion, but not across subjects, anatomy, scanners, or full 3D volumes.
- **2D middle-axial slices, not 3D volumes.** The fixtures are 256² slices extracted from 2mm-isotropic T1w NIfTI; true volumetric registration is untested.
- **Small-motion regime.** Real longitudinal same-subject motion is small; the stack is not stress-tested against large deformations or inter-subject registration.
- **IFT magnitude not validated above float32 floor on real data** (see "What didn't").
