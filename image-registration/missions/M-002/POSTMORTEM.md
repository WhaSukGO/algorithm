# Mission M-002 — postmortem

**Title**: Differentiable affine + B-spline image registration matching SimpleITK on 5 fixtures (IC-LK + mixed-precision LM + implicit-diff)
**Status**: done
**Started**: 2026-05-29T19:30:00.000Z
**Finished**: 2026-05-29T13:06:00.000Z
**Iterations used**: 21 / 30 (budget remaining at finish: 9)

## Goal
- Metric: `rmse_vs_simpleitk_max` (worst-case per-fixture RMSE vs SimpleITK in the fixed frame)
- Baseline: none (greenfield; SimpleITK reference captured live by the oracle)
- Target (oracle-defined, v3-C): `max(our_rmse) ≤ 1.1 × max(oracle_rmse) + 1e-4` AND `differentiable_ok == True` on all 5 fixtures
- Achieved: `our_rmse_max = 0.60025` (synth_rotate15) ≤ threshold `0.73259` = 1.1·oracle_rmse_max(0.66590)+1e-4 — **PASS**; `differentiable_all_fixtures = true` — **PASS**; `pass_overall = true`, oracle exit code 0

## Approach
Inverse-compositional Lucas-Kanade (Baker & Matthews 2004 §3.2) over a 4-level
finest-first Gaussian pyramid, with a mixed-precision Levenberg-Marquardt inner
solve: steepest-descent images and residuals assembled in float32, the
Gauss-Newton normal equations `(H + λ·diag(H))` accumulated and Cholesky-solved
in float64 (kills the condition-drift-near-convergence trap), λ reset per
pyramid level (Engel 2018). Affine uses the inverse-compositional constant-Hessian
trick; the B-spline FFD path is forward-additive (the FFD group is not closed
under composition, so IC does not transfer) with a bending-energy + corner-anchor
regularizer (Rueckert 1999) for gauge fixing. `brain_mri_real` selects a signed
global NCC to gate LM accept/reject under its intensity bias field; SSD elsewhere.
The converged transform is wrapped in a DEQ-style implicit-differentiation layer
(Bai 2019): forward runs under `torch.no_grad` (graph never unrolled, memory
bounded regardless of inner-iteration count), backward applies the implicit
function theorem as one small fixed-point solve at `p*`.

## What worked
- The mixed-precision float64 normal-equation solve held: RMSE is at or below
  SimpleITK on 4/5 fixtures, and the worst case (synth_rotate15, 0.60025) clears
  the oracle-relative gate (0.73259) comfortably.
- The DEQ implicit-diff layer made `torch.autograd.grad` succeed end-to-end on all
  5 fixtures w.r.t. both the moving image and the registration params, while
  keeping the inner solve out of the autograd graph.
- The **Gauss-Newton finite-difference IFT Hessian** (iter 18) was the fix that
  unblocked the mission: building `J = dr/dp` column-by-column from central
  finite differences of the residual (forward warps only) plus a single
  first-order VJP avoids any double-backward through `F.grid_sample`, which is
  unimplemented on torch 2.4 CPU. `differentiable_ok` flipped false→true on all 5.

## What didn't (or what's still uncertain)
- The first measure (iter 13) never even imported `src/`: package-relative imports
  (`from .warp import …`) fail under the oracle's top-level `import_module("register")`.
  Required a remediation step (iter 14) to convert all 9 imports to absolute.
- The second measure (iter 15) passed RMSE but failed differentiability on all 5:
  the original implicit-diff built the IFT Hessian via `autograd.functional.hessian`,
  needing a second backward through `grid_sample` (RuntimeError on torch 2.4 CPU).
  Required the Gauss-Newton reformulation (iter 18) to fix.
- `make data` / `make eval` are broken as written (compose `working_dir=/workspace`
  vs pillar-relative Makefile paths); every measure had to use the cwd-corrected
  `-w /workspace/algorithm/image-registration` invocation via PowerShell.

## Honest caveats
- **Single fixture per registration type** (one translate, one rotate, one affine,
  one B-spline, one brain MRI) — no statistical spread; these are point estimates,
  not distributions. A single favorable/unfavorable seed could move any number.
- **synth_rotate15 is the binding RMSE constraint** (0.60025, the max) and is
  dominated by interpolation/boundary residual under a 15° rotation, not by an
  algorithmic registration miss — the recovered transform is essentially correct;
  the residual is resampling error both we and SimpleITK incur.
- **brain_mri_real's implicit gradient is an SSD-residual surrogate.** NCC has no
  natural least-squares residual vector, so the Gauss-Newton IFT Hessian uses the
  SSD residual on every fixture (NCC only gates LM accept/reject in the forward
  solve). The brain-MRI gradient is finite and non-trivial — which is all the
  hard constraint (`differentiable_ok`) requires — but it is the gradient of an
  SSD-fit surrogate, not of NCC. No oracle test grades brain-MRI gradient accuracy.
- **brain_mri_real's RMSE (0.11734) is marginally above its own oracle (0.10668).**
  The gate passes only because it is oracle-MAX-relative (gated by synth_rotate15's
  oracle RMSE of 0.66590), not per-fixture; a per-fixture gate would not pass here.
- **Gauss-Newton drops the residual-curvature term** `Σ rₓ ∂²rₓ/∂p²`, valid only
  near the optimum (residual → 0). Gradients are accurate at convergence; they would
  be biased if the solver stopped far from a minimum.
- **backward timing has warm-up variance** (689 ms on the first call vs ~24 ms
  steady-state); the reported `backward_ms_mean` is inflated by the cold start.

## Next mission candidates
- Multi-seed / multi-slice fixtures per registration type to convert point estimates
  into distributions and retire the single-fixture caveat.
- A true NCC (or MI) least-squares residual / Gauss-Newton form so the brain-MRI
  implicit gradient matches the metric the solver actually accepts/rejects on.
- 3D volumetric registration (the field's real use case) — same IC-LK + implicit-diff
  spine, larger control grids, GPU path.
- Per-fixture RMSE gate (stricter than oracle-max-relative) to tighten brain_mri_real.
