"""DEQ-style implicit differentiation of the converged registration (M-005
code_plan Step 4).

The IC-LK / FFD solver (``src/iclk.py``) runs its inner Levenberg-Marquardt
loop under ``torch.no_grad`` and returns a **detached** transform ``p*``. That
keeps graph memory bounded -- we never unroll the (possibly 50+) inner
iterations through autograd, the "memory blows up at 50+ iters" failure mode
the pillar/mission CLAUDE.md warns about. But it also means ``p*`` carries no
gradient w.r.t. the input images. This module restores that gradient *without*
unrolling, via the implicit function theorem (the trick behind Deep Equilibrium
Models, Bai, Kolter & Koltun, NeurIPS 2019).

This is M-002's ``implicit_diff.py`` numerical core re-used verbatim -- it is
already fully generic in the ``residual_fn`` / ``regularizer_fn`` it is handed
(greenfield forbids importing M-002 ``src/``, so it is copied here). M-005 is a
mono-modal T1<->T1 data-swap of the M-002 stack, so unlike M-004's MIND-SSC
variant the least-squares residual ``p*`` makes stationary is the **raw
intensity SSD residual** that ``register._bspline_residual`` builds,

    r(p, theta) = warp(moving; p) - fixed   (flattened),   theta = (moving, fixed)

i.e. exactly M-002's residual. That is the cost ``iclk.lk_bspline_level``
minimises on every M-005 fixture, so the Gauss-Newton fixed-point Hessian
assembled below is consistent with the solver geometry. Everything else -- the
IFT algebra, the finite-difference Jacobian, the single first-order VJP -- is
residual-agnostic and unchanged from M-002.

The implicit-function-theorem VJP
---------------------------------
The converged transform ``p*`` is a stationary point of the least-squares cost
actually minimized at the finest pyramid level,

    C(p, theta) = || r(p, theta) ||^2   (+ R(p) for FFD),     theta = (moving, fixed)

i.e. it satisfies ``g(p*, theta) = dC/dp|_{p*} = 0``. Differentiating
``g(p*(theta), theta) = 0`` w.r.t. ``theta`` gives

    dp*/dtheta = -(dg/dp)^{-1} (dg/dtheta) = -H^{-1} (dg/dtheta),

and for an upstream cotangent ``grad_out = dL/dp*`` the input gradient is

    dL/dtheta = -(dg/dtheta)^T v,    with  H v = grad_out   (H symmetric).

So the backward is **one n x n solve** at the fixed point (``n = 2*Hc*Wc`` for
the FFD control grid) plus one vector-Jacobian product of ``g`` w.r.t. the
inputs -- O(1) in the number of inner LM iterations, the whole point of the DEQ
trick.

Gauss-Newton Hessian assembled from first-order Jacobians, NEVER double-backward
--------------------------------------------------------------------------------
``r`` contains ``F.grid_sample`` (inside ``warp``).
``aten::grid_sampler_2d_backward`` has **no derivative implemented** on torch
2.4 CPU (pillar gotcha #5 / M-002 iter 15), so any second-order autograd that
differentiates *through* grid_sample raises and would make
``differentiable_ok=false`` even when the RMSE gate passes. We therefore use the
standard least-squares Gauss-Newton form, which needs only **first** derivatives:

* ``g = 2 J^T r + grad R``,  residual Jacobian ``J = dr/dp`` (N x n), with
  ``N = H*W`` (the raw intensity field).
* Gauss-Newton Hessian ``H ~= 2 J^T J + H_R`` (drops the residual-curvature term
  ``sum_x r_x d^2 r_x / dp^2`` which vanishes as ``r -> 0`` at convergence). This
  is exactly the matrix ``lk_bspline_level`` assembles from its per-pixel
  steepest-descent images -- the ``2 J^T J + reg_H`` normal-equation matrix --
  here obtained as the forward residual Jacobian.
* ``J`` is built **column by column from central finite differences of the
  residual** -- ``J[:,k] = (r(p + eps e_k) - r(p - eps e_k)) / 2eps`` -- so every
  evaluation is a *forward* ``warp(...)`` (grid_sample forward, supported); no
  autograd through grid_sample is taken to form ``J``. ``n`` is tiny
  (2*Hc*Wc = 32 at the 4x4 default), so the ``2n`` extra forward warps are cheap
  and the DEQ O(1)-in-inner-iterations property holds. The raw-intensity
  residual is locally *bilinear* in the sampling coordinates (grid_sample,
  bilinear), so central FD is exact to O(eps^2) inside one interpolation cell;
  ``eps = 1e-3`` in float64 keeps subtraction cancellation (~1e-13 rel) far
  below truncation (~1e-6) and the mission's 1e-3 band.
* The regularizer ``R(p)`` (FFD bending energy + corner anchor) is a pure
  function of the parameters -- **no grid_sample** -- so its exact Hessian
  ``H_R`` comes from ``autograd.functional.hessian`` safely (the same constant
  quadratic ``lk_bspline_level`` folds into its normal equations via
  ``_ffd_reg_hessian``). ``R`` does not depend on ``theta`` so it contributes
  only to ``H``, never to ``dg/dtheta``.
* The mixed partial reduces to one **first-order** VJP: with ``dg/dtheta ~=
  2 J^T (dr/dtheta)`` (Gauss-Newton drops ``(dJ/dtheta) r``) and ``H v = grad_out``,

      dL/dtheta = -(dg/dtheta)^T v = -(dr/dtheta)^T (2 J v),

  i.e. propagate the residual-space cotangent ``w = 2 J v`` back through
  ``r(theta)`` with a single ``autograd.grad`` -- one backward through
  grid_sample, which *is* implemented (only double-backward is not). The SSD
  photometric scale is fixed (the residual energy is the same sum-of-squares the
  solver's ``2 J^T J`` / ``2 J^T r`` uses) so ``H_R`` enters with the weight the
  solver used.

Consistency across the 3 fixtures
----------------------------------
``cost_fn`` in ``lk_bspline_level`` only gates the LM accept/reject test (SSD by
default; NCC is the mono-modal fallback if a fixture shows bias-field-like
intensity drift); the Gauss-Newton *descent direction* is the SSD residual
linearization on every fixture (see ``iclk`` docstring). So this IFT Hessian --
built from the same SSD residual -- is consistent with the solver geometry on
all three longitudinal T1<->T1 fixtures, regardless of any accept/reject
override.

Conventions match the rest of ``src/``: images are ``(1, 1, H, W)`` float32 in
``[0, 1]``; the flat parameter vector is ``control_grid.reshape(-1)`` for FFD.
All linear algebra in the backward is float64 (same mixed-precision rationale as
``iclk._solve_damped`` / ``similarity._compensated_sum``).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

# residual(params_flat, moving, fixed) -> (N,) raw-intensity SSD residual vector
# that p* makes stationary (least squares). regularizer(params_flat) -> scalar
# pure-parameter penalty (FFD only).
ResidualFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
RegularizerFn = Callable[[torch.Tensor], torch.Tensor]

_BACKWARD_DTYPE = torch.float64
# Central-difference step for the residual Jacobian. The raw-intensity residual
# is locally bilinear in the sampling coordinates (grid_sample, bilinear), so a
# sub-pixel eps stays inside one interpolation cell where central FD is exact;
# 1e-3 in float64 keeps subtraction cancellation (~1e-13 rel) far below
# truncation (~1e-6) and the mission's 1e-3 band.
_FD_EPS = 1e-3


def implicit_register(
    params_star: torch.Tensor,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    residual_fn: ResidualFn,
    regularizer_fn: Optional[RegularizerFn] = None,
) -> torch.Tensor:
    """Attach IFT-based autograd history to a detached converged solution.

    Parameters
    ----------
    params_star : (n,) detached flat parameter vector returned by the solver
        (``control_grid.reshape(-1)`` for FFD).
    moving, fixed : the (1,1,H,W) input images the transform was fit to. Either
        may require grad; the returned tensor's backward produces their VJPs.
    residual_fn : ``(params_flat, moving, fixed) -> (N,) tensor``, the raw
        intensity SSD residual ``warp(moving; p) - fixed`` (flattened). Used only
        in the backward pass; never evaluated in the forward.
    regularizer_fn : optional ``(params_flat) -> scalar`` pure-parameter penalty
        (FFD bending energy + corner anchor). Must not contain grid_sample -- its
        Hessian is taken by autograd.

    Returns
    -------
    (n,) tensor equal in value to ``params_star`` but whose backward implements
    the Gauss-Newton implicit-function-theorem gradient w.r.t. ``moving`` /
    ``fixed``. If neither image requires grad the result is an ordinary detached
    tensor (zero extra cost), so callers that don't backprop are unaffected.
    """
    if params_star.dim() != 1:
        raise ValueError(
            f"params_star must be a flat (n,) vector, got {tuple(params_star.shape)}")
    return _ImplicitSolve.apply(
        params_star, moving, fixed, residual_fn, regularizer_fn)


class _ImplicitSolve(torch.autograd.Function):
    """Autograd bridge: value passthrough forward, Gauss-Newton IFT VJP backward.

    The forward deliberately does **no** numerical work beyond cloning the
    already-converged ``params_star`` -- the expensive solve happened upstream
    under ``no_grad``. All the implicit-diff machinery lives in ``backward`` and
    only runs when an input actually needs a gradient.
    """

    @staticmethod
    def forward(ctx, params_star, moving, fixed, residual_fn, regularizer_fn):  # noqa: D401
        ctx.residual_fn = residual_fn
        ctx.regularizer_fn = regularizer_fn
        ctx.save_for_backward(params_star, moving, fixed)
        # Clone so the returned tensor is a distinct graph node; value-identical
        # to the detached solver output (recovery tests compare these values).
        return params_star.clone()

    @staticmethod
    def backward(ctx, grad_out):
        params_star, moving, fixed = ctx.saved_tensors
        residual_fn = ctx.residual_fn
        regularizer_fn = ctx.regularizer_fn
        need_mov = ctx.needs_input_grad[1]
        need_fix = ctx.needs_input_grad[2]
        if not (need_mov or need_fix) or grad_out is None:
            return None, None, None, None, None

        p = params_star.detach().to(_BACKWARD_DTYPE)
        mov = moving.detach().to(_BACKWARD_DTYPE)
        fix = fixed.detach().to(_BACKWARD_DTYPE)
        n = p.numel()

        # 1) Residual Jacobian J = dr/dp at p* by central finite differences --
        #    forward warp(...) only, NEVER a second backward through it.
        with torch.no_grad():
            jac = _residual_jacobian_fd(residual_fn, p, mov, fix, _FD_EPS)  # (N,n)

        # 2) Gauss-Newton fixed-point Hessian H = 2 J^T J (+ exact regularizer
        #    Hessian for FFD; the regularizer is grid_sample-free so autograd is
        #    safe). H_R uses the same weight the solver folded in (ssd is
        #    sum-of-squares, so the photometric term matches 2 J^T J).
        hess = 2.0 * (jac.t() @ jac)                                # (n,n) f64
        if regularizer_fn is not None:
            hess = hess + _regularizer_hessian(regularizer_fn, p)

        # 3) v solves H v = grad_out (H symmetric -> H^{-T} = H^{-1}).
        rhs = grad_out.detach().to(_BACKWARD_DTYPE).reshape(n, 1)
        v = _spd_solve(hess, rhs).reshape(n)

        # 4) Residual-space cotangent w = 2 J v, then ONE first-order VJP of the
        #    residual w.r.t. the images: dL/dtheta = -(dr/dtheta)^T w.
        w = (2.0 * (jac @ v)).reshape(-1)
        with torch.enable_grad():
            mov_g = mov.clone().requires_grad_(need_mov)
            fix_g = fix.clone().requires_grad_(need_fix)
            r = residual_fn(p, mov_g, fix_g).reshape(-1)
            inputs = []
            if need_mov:
                inputs.append(mov_g)
            if need_fix:
                inputs.append(fix_g)
            mixed = torch.autograd.grad(
                r, inputs, grad_outputs=w, retain_graph=False, allow_unused=True
            )

        idx = 0
        grad_mov = grad_fix = None
        if need_mov:
            gm = mixed[idx]
            idx += 1
            grad_mov = (-gm).to(moving.dtype) if gm is not None else None
        if need_fix:
            gf = mixed[idx]
            idx += 1
            grad_fix = (-gf).to(fixed.dtype) if gf is not None else None
        # params_star (0), residual_fn (3), regularizer_fn (4) take no gradient.
        return None, grad_mov, grad_fix, None, None


def _residual_jacobian_fd(
    residual_fn: ResidualFn,
    p: torch.Tensor,
    moving: torch.Tensor,
    fixed: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Residual Jacobian ``J = dr/dp`` (N x n) by central finite differences.

    Column ``k`` is the central difference of the raw-intensity residual along
    parameter direction ``e_k``. Each evaluation is a forward ``warp(...)`` only
    (no autograd through grid_sample), so this sidesteps the unimplemented
    double-backward while giving the exact least-squares Jacobian to O(eps^2).
    ``n`` is small (2*Hc*Wc FFD), so the cost is a handful of forward warps.
    """
    n = p.numel()
    cols = []
    for k in range(n):
        e = torch.zeros_like(p)
        e[k] = eps
        r_plus = residual_fn(p + e, moving, fixed).reshape(-1)
        r_minus = residual_fn(p - e, moving, fixed).reshape(-1)
        cols.append((r_plus - r_minus) / (2.0 * eps))
    return torch.stack(cols, dim=1)


def _regularizer_hessian(
    regularizer_fn: RegularizerFn, p: torch.Tensor
) -> torch.Tensor:
    """Exact (n,n) float64 Hessian of the pure-parameter regularizer at ``p``.

    The FFD regularizer (bending energy + corner anchor) touches only the
    control grid -- no grid_sample -- so ``autograd.functional.hessian`` is safe
    here (the double-backward trap is specific to grid_sample). For the
    homogeneous quadratic regularizer this Hessian is constant and equals the
    ``reg_H`` ``lk_bspline_level`` assembles, keeping the IFT consistent with the
    solver's normal equations.
    """
    with torch.enable_grad():
        x = p.detach().clone().requires_grad_(True)
        hess = torch.autograd.functional.hessian(lambda z: regularizer_fn(z), x)
    return hess.detach().to(_BACKWARD_DTYPE)


def _spd_solve(hess: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve a symmetric (ideally SPD) system ``hess @ x = rhs`` in float64.

    The Gauss-Newton Hessian is symmetric positive semi-definite; near a
    flat/under-determined optimum (e.g. an FFD null direction) it can be
    singular, so we add escalating Tikhonov jitter until the Cholesky succeeds
    and fall back to a least-squares solve if it never does. Mirrors the
    damped-Cholesky robustness of ``iclk._solve_damped``.
    """
    hess = 0.5 * (hess + hess.t())  # symmetrize against round-off
    n = hess.shape[0]
    eye = torch.eye(n, dtype=hess.dtype, device=hess.device)
    base = torch.diagonal(hess).abs().mean().clamp_min(1e-12)
    jitter = 0.0
    for k in range(8):
        try:
            chol = torch.linalg.cholesky(hess + jitter * eye)
            return torch.cholesky_solve(rhs, chol)
        except RuntimeError:
            # Start well below the curvature scale, grow geometrically.
            jitter = float(base) * (10.0 ** (k - 7))
    return torch.linalg.lstsq(hess, rhs).solution
