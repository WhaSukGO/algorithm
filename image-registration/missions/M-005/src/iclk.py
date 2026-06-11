"""Forward-additive B-spline FFD Levenberg-Marquardt solver for M-005
(code_plan Step 2).

This is the numerical core of the mission: given a ``moving`` and a ``fixed``
image at one pyramid resolution, refine a B-spline free-form-deformation
control grid so that the warped moving image matches the fixed image under the
SSD photometric cost plus a bending-energy + corner-anchor regularizer.

Bspline-only port (why no affine here)
--------------------------------------
M-002's ``iclk.py`` carried two solvers: an inverse-compositional affine
``lk_affine_level`` and this forward-additive FFD ``lk_bspline_level``. All
three M-005 fixtures are ``model='bspline'`` (small non-rigid intra-subject
head pose between sessions), so this port ships the **FFD solver only**. The
affine IC-LK driver and its homogeneous-matrix geometry are intentionally
dropped to keep the sandbox lean (M-002 retains them if ever needed).

Why forward-additive (not inverse-compositional) for FFD
--------------------------------------------------------
The inverse-compositional trick (Baker & Matthews, IJCV 2004, §3.2) does NOT
transfer to the B-spline FFD group: the composition of two cubic-B-spline
displacement fields is not itself a cubic-B-spline field (the group is not
closed under composition), so there is no exact incremental inverse
``W(x;dphi)^{-1}`` to compose and no constant-Hessian payoff. Forward-additive
Gauss-Newton/LM with a per-iteration Jacobian is the standard FFD choice
(elastix, Klein TMI 2010; Rueckert TMI 1999). The Jacobian column for control
point ``k`` is ``grad(moving)|_{W(x;phi)} . d disp / d phi_k`` — the moving
image's spatial gradient *resampled at the current warp* (so the Jacobian is
correct, not the cheaper ``grad(warped-image)`` approximation) times the
constant separable B-spline basis weight.

Mixed-precision LM (carried over from M-002)
--------------------------------------------
- Steepest-descent images and residuals are formed in the image working
  precision (float32).
- The normal-equation accumulation ``H`` / ``b`` is done in **float64**,
  removing the O(n*eps) drift a float32 reduction over ~10^4 pixels would
  inject into both the cost and its gradient near convergence (Higham 2002
  §4.3) — the exact failure mode the pillar operating manual warns about.
- The damped system ``(H + lambda * diag(H)) dphi = -grad`` is solved by
  **Cholesky in float64**. Marquardt's diagonal scaling (``lambda * diag(H)``,
  not ``lambda * I``) keeps the damping commensurate with each parameter's
  curvature (Marquardt JSIAM 1963; More 1978).

LM trust-region update (More 1978)
----------------------------------
``lambda`` starts at 1e-3, is multiplied by 10 on a rejected step and divided
by 10 on an accepted step. **lambda is reset to ``lambda_init`` at the start of
every call**, which — because the pyramid driver (``register.py``) calls this
once per level — realises the per-level lambda reset prescribed by Engel et al.
(DSO, TPAMI 2018, §4.2). The regularizer Hessian ``reg_H`` is likewise rebuilt
per level.

Scope / what is deferred
------------------------
- The descent *direction* is always the SSD residual linearization. The
  ``cost_fn`` argument (default :func:`similarity.ssd`; ``register.py`` passes
  ``ncc_cost`` as the mono-modal fallback) only gates LM accept/reject — it does
  not change the Gauss-Newton step.
- The entire solve runs under ``torch.no_grad``: the inner iteration is a
  classical numerical optimisation, NOT an unrolled autograd graph. Outer
  differentiability of the *converged* solution w.r.t. the images is supplied
  separately by the DEQ-style implicit-diff wrapper (``src/implicit_diff.py``,
  Step 4), so graph memory stays bounded regardless of inner-iteration count.

Conventions match ``shared/warp.py``: image tensors are ``(1, 1, H, W)``
float32 in ``[0, 1]``; the control grid is ``(Hc, Wc, 2)`` of pixel
displacements ``(dx, dy)``. ``align_corners`` is owned by ``shared/warp.py``
(``ALIGN_CORNERS == True``, pillar trap #3) and is never touched here.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from warp import bspline_warp, _cubic_bspline_basis
from similarity import ssd
from regularizers import ffd_regularizer, LAMBDA_BEND, LAMBDA_ANCHOR

# LM schedule (More 1978). lambda_init is also the per-level reset value.
LAMBDA_INIT = 1e-3
LAMBDA_FACTOR = 10.0
LAMBDA_MAX = 1e8
# Convergence: stop on a tiny relative cost improvement or a tiny step.
DEFAULT_MAX_ITERS = 30
COST_RTOL = 1e-7
STEP_ATOL = 1e-7

CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def lk_bspline_level(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    control_grid_init: Optional[torch.Tensor] = None,
    *,
    grid_shape: tuple[int, int] = (4, 4),
    max_iters: int = DEFAULT_MAX_ITERS,
    lambda_init: float = LAMBDA_INIT,
    lambda_max: float = LAMBDA_MAX,
    cost_rtol: float = COST_RTOL,
    step_atol: float = STEP_ATOL,
    cost_fn: Optional[CostFn] = None,
    lambda_bend: float = LAMBDA_BEND,
    lambda_anchor: float = LAMBDA_ANCHOR,
) -> tuple[torch.Tensor, dict]:
    """Refine a B-spline FFD control grid at a single resolution by LM.

    Forward-additive Gauss-Newton/Levenberg-Marquardt on the control-grid
    displacements ``phi`` (see module docstring for why inverse-compositional
    does NOT apply to the FFD group). The objective is the photometric cost plus
    the bending-energy + corner-anchor regularizer
    (:func:`regularizers.ffd_regularizer`):

        C(phi) = SSD(bspline_warp(moving, phi), fixed) + R(phi)

    Per inner iteration the photometric Jacobian ``J`` (one column per control
    parameter) is assembled as ``grad(moving)|_{W(x;phi)} . d disp / d phi`` —
    the moving image's spatial gradient *resampled at the current warp* times
    the constant separable B-spline basis weight. The normal equations are
    formed and Cholesky-solved in **float64**; the regularizer is an exact
    homogeneous quadratic so its contribution is the constant Hessian ``H_reg``
    and gradient ``H_reg @ phi`` (computed once via autograd, then reused — no
    per-iteration autograd).

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors.
    control_grid_init : (Hc, Wc, 2) starting control grid (pixel displacements,
        ``(dx, dy)``). Defaults to zeros (identity warp). The ``register.py``
        driver injects the coarser level's (doubled) estimate here as a warm
        start.
    grid_shape : ``(Hc, Wc)`` control-grid resolution. Defaults to ``(4, 4)`` to
        match the M-004/M-005 FFD convention.
    cost_fn : scalar cost for the LM accept/reject test, default
        :func:`similarity.ssd`. The descent *direction* is always the SSD
        linearization (resampled-gradient Jacobian); ``cost_fn`` only gates which
        trial steps are accepted (``register.py`` passes ``ncc_cost`` as the
        mono-modal fallback).
    lambda_bend, lambda_anchor : regularizer weights (see
        ``shared/regularizers.py``). Defaults imported from that module so it
        stays the single source of truth.

    Returns
    -------
    (control_grid, info)
        ``control_grid`` : (Hc, Wc, 2) detached refined displacement grid.
        ``info`` : dict with ``iters``, ``final_cost``, ``lambda``, ``converged``.
    """
    _check_image(moving, "moving")
    _check_image(fixed, "fixed")
    if moving.shape != fixed.shape:
        raise ValueError(
            f"moving/fixed must match, got {tuple(moving.shape)} vs {tuple(fixed.shape)}"
        )
    if cost_fn is None:
        cost_fn = ssd

    work_dtype = fixed.dtype
    device = fixed.device
    _, _, h, w = fixed.shape
    hc, wc = grid_shape
    n_param = hc * wc * 2

    with torch.no_grad():
        # --- constants for this level ----------------------------------------
        # Separable cubic-B-spline basis, IMPORTED from warp.py so the Jacobian
        # uses byte-identical densification weights as the forward warp (any
        # mismatch here would make J inconsistent with the residual).
        by = _cubic_bspline_basis(h, hc, work_dtype, device)      # (H, Hc)
        bx = _cubic_bspline_basis(w, wc, work_dtype, device)      # (W, Wc)
        # b_full[y,x,ki,kj] = By[y,ki] * Bx[x,kj] = d disp(y,x) / d phi_{ki,kj}.
        b_full = torch.einsum("hi,wj->hwij", by, bx)             # (H,W,Hc,Wc)
        bflat = b_full.reshape(h * w, hc * wc).to(torch.float64)  # (HW, Hc*Wc)

        # Moving-image spatial gradients (constant); resampled per iteration at
        # the current warp to obtain grad(moving)|_{W(x;phi)} (forward-additive).
        mov2d = moving.reshape(h, w)
        gym, gxm = torch.gradient(mov2d, dim=(0, 1))
        gxm4 = gxm.reshape(1, 1, h, w)
        gym4 = gym.reshape(1, 1, h, w)

        # Regularizer Hessian: R is a homogeneous quadratic, so its Hessian is
        # constant and grad(R)|phi = H_reg @ phi. Compute once (cheap, n_param
        # small) instead of re-running autograd every iteration.
        reg_H = _ffd_reg_hessian(hc, wc, lambda_bend, lambda_anchor, device)

        # --- running estimate -------------------------------------------------
        if control_grid_init is None:
            cg = torch.zeros(hc, wc, 2, dtype=work_dtype, device=device)
        else:
            if tuple(control_grid_init.shape) != (hc, wc, 2):
                raise ValueError(
                    f"control_grid_init must be {(hc, wc, 2)}, got "
                    f"{tuple(control_grid_init.shape)}")
            cg = control_grid_init.detach().to(work_dtype)

        def _total_cost(grid: torch.Tensor) -> float:
            warped = bspline_warp(moving, grid)
            return (float(cost_fn(warped, fixed))
                    + float(ffd_regularizer(grid, lambda_bend, lambda_anchor)))

        cost = _total_cost(cg)
        lam = float(lambda_init)
        info = {"iters": 0, "final_cost": cost, "lambda": lam, "converged": False}

        for it in range(1, max_iters + 1):
            # grad(moving) resampled at the current warp (forward-additive SD).
            gx_w = bspline_warp(gxm4, cg).reshape(-1).to(torch.float64)   # (HW,)
            gy_w = bspline_warp(gym4, cg).reshape(-1).to(torch.float64)
            warped = bspline_warp(moving, cg)
            resid = (warped - fixed).reshape(-1).to(torch.float64)        # (HW,)

            # Jacobian columns ordered to match cg.reshape(-1) == (ki,kj,channel).
            jx = gx_w.unsqueeze(1) * bflat                # (HW, Hc*Wc) dx channel
            jy = gy_w.unsqueeze(1) * bflat                # (HW, Hc*Wc) dy channel
            jac = torch.stack([jx, jy], dim=-1).reshape(h * w, n_param)   # (HW, n)

            # Combined GN system for C = ||resid||^2 + R(phi):
            #   grad   = 2 J^T resid + H_reg @ phi
            #   approx Hessian = 2 J^T J + H_reg
            phi = cg.reshape(-1).to(torch.float64)
            hess = 2.0 * (jac.t() @ jac) + reg_H          # (n, n)
            grad = 2.0 * (jac.t() @ resid) + reg_H @ phi  # (n,)

            diag = torch.diagonal(hess).clone()
            diag_floor = (float(diag[diag > 0].mean())
                          if bool((diag > 0).any()) else 1.0)
            diag = torch.where(diag > 0, diag, diag.new_full((), diag_floor))

            # Newton/LM step solves (hess + lam*diag) dphi = -grad.
            step = _solve_damped(hess, diag, -grad, lam)
            if step is None:
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break
                continue

            cg_cand = cg + step.reshape(hc, wc, 2).to(work_dtype)
            cost_cand = _total_cost(cg_cand)

            if cost_cand < cost:
                rel_impr = (cost - cost_cand) / (abs(cost) + 1e-30)
                step_norm = float(step.norm())
                cg = cg_cand
                cost = cost_cand
                lam = max(lam / LAMBDA_FACTOR, 1e-12)
                info.update(iters=it, final_cost=cost)
                if rel_impr < cost_rtol or step_norm < step_atol:
                    info["converged"] = True
                    break
            else:
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break

        info["iters"] = info.get("iters", 0)
        info["final_cost"] = cost
        info["lambda"] = lam
        return cg.contiguous(), info


def _ffd_reg_hessian(hc: int, wc: int, lambda_bend: float,
                     lambda_anchor: float, device) -> torch.Tensor:
    """Constant (n,n) float64 Hessian of ``ffd_regularizer`` over a flat grid.

    ``ffd_regularizer`` is a homogeneous quadratic in the control displacements,
    so its Hessian is independent of the evaluation point and ``grad|phi ==
    H_reg @ phi``. Evaluated once per level via ``autograd.functional.hessian``
    at ``phi = 0`` inside a local ``enable_grad`` (the surrounding solve runs
    under ``no_grad``). Depends only on ``grid_shape`` and the lambda weights.
    """
    n = hc * wc * 2

    def _f(flat: torch.Tensor) -> torch.Tensor:
        return ffd_regularizer(flat.reshape(hc, wc, 2), lambda_bend, lambda_anchor)

    x0 = torch.zeros(n, dtype=torch.float64, device=device)
    with torch.enable_grad():
        return torch.autograd.functional.hessian(_f, x0)


# ---------------------------------------------------------------------------
# Linear algebra (float64)
# ---------------------------------------------------------------------------

def _solve_damped(
    hess: torch.Tensor, diag: torch.Tensor, b: torch.Tensor, lam: float
) -> Optional[torch.Tensor]:
    """Solve ``(H + lam*diag(H)) dphi = b`` by float64 Cholesky.

    Returns the step ``dphi`` (float64), or ``None`` if the damped system is not
    positive-definite (the caller stiffens ``lam`` and retries).
    """
    a = hess + lam * torch.diag(diag)
    try:
        L = torch.linalg.cholesky(a)
    except RuntimeError:
        return None
    return torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)


def _check_image(t: torch.Tensor, name: str) -> None:
    if t.dim() != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"{name} must be (1,1,H,W), got {tuple(t.shape)}")
