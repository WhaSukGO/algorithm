"""Inverse-Compositional Lucas-Kanade + mixed-precision Levenberg-Marquardt
solver for M-002 (code_plan Step 4).

This is the numerical core of the mission: given a ``moving`` and a ``fixed``
image at one pyramid resolution, refine an affine transform so that the warped
moving image matches the fixed image under the SSD photometric cost.

Why inverse-compositional (Baker & Matthews, IJCV 2004, §3.2)
-------------------------------------------------------------
The forward-additive LK recomputes the steepest-descent images (the product of
the image gradient and the warp Jacobian) at every iteration because they
depend on the current warp. The *inverse-compositional* formulation instead
linearizes the **template** (here the ``fixed`` image, which never moves), so
the steepest-descent images ``SD = (d fixed / d x) . (d W / d p)|_{p=0}`` and
the Gauss-Newton Hessian ``H = sum_x SD SD^T`` are **constant across inner
iterations** and are assembled exactly once per (pyramid level, fixture). Only
the right-hand side ``b = sum_x SD(x) . r(x)`` changes per iteration, where
``r = moving(W(x;p)) - fixed(x)`` is the photometric residual. The recovered
incremental warp ``W(x;dp)`` is composed *inversely* onto the running estimate:
``W(x;p) <- W(x;p) o W(x;dp)^{-1}``. For the affine group this composition and
its inverse are exact (a matrix product and a 3x3 inverse).

Mixed-precision LM (the mission's headline trick)
--------------------------------------------------
- Steepest-descent images and residuals are formed in the image's working
  precision (float32).
- The normal-equation accumulation ``H`` / ``b`` is done in **float64** (the
  same provably-accurate higher-precision-accumulator strategy used by
  ``similarity._compensated_sum``; Higham 2002 §4.3), removing the O(n*eps)
  drift a float32 reduction over ~10^4 pixels would inject into both the cost
  and its gradient near convergence -- the exact failure mode the pillar
  operating manual warns about.
- The damped system ``(H + lambda * diag(H)) dp = b`` is solved by **Cholesky
  in float64**. Near convergence ``H`` becomes ill-conditioned; a float32
  solve there would drift the step direction. Marquardt's diagonal scaling
  (``lambda * diag(H)``, not ``lambda * I``) keeps the damping commensurate
  with each parameter's curvature (Marquardt JSIAM 1963; More 1978).

LM trust-region update (More 1978)
----------------------------------
``lambda`` starts at 1e-3, is multiplied by 10 on a rejected step and divided
by 10 on an accepted step. **lambda is reset to ``lambda_init`` at the start of
every call**, which -- because the pyramid driver (Step 5, ``register.py``)
calls this once per level -- realises the per-level lambda reset prescribed by
Engel et al. (DSO, TPAMI 2018, §4.2).

Affine (IC) vs B-spline FFD (forward-additive) — why two solver geometries
--------------------------------------------------------------------------
- :func:`lk_affine_level` is the **inverse-compositional** solver: the
  steepest-descent images and Gauss-Newton Hessian are assembled once per level
  because the template is constant and the affine group is closed under the
  inverse-compositional update ``W <- W o (dW)^{-1}``.
- :func:`lk_bspline_level` (Step 7) is a **forward-additive** LM solver. The
  inverse-compositional trick does NOT transfer to B-spline FFD: the
  composition of two cubic-B-spline displacement fields is not itself a
  cubic-B-spline field (the group is not closed), so there is no exact
  ``(dW)^{-1}`` to compose and no constant-Hessian payoff. Forward-additive GN/LM
  with a per-iteration Jacobian is the standard FFD choice (elastix; Rueckert
  TMI 1999). The Jacobian column for control point ``k`` is
  ``grad(moving)(W(x;phi)) . d disp / d phi_k`` — the moving image's spatial
  gradient *resampled at the current warp* times the (constant) B-spline basis
  weight. Mixed precision and the float64 Cholesky solve are reused unchanged;
  the FFD-specific cost adds the bending-energy + corner-anchor regularizer
  (``src/regularizers.py``) to the photometric normal equations as an exact
  quadratic (constant Hessian, gradient ``= H_reg @ phi``).

Scope / what is deferred
------------------------
- The **affine** path runs the **SSD** cost (four of the five fixtures). The
  B-spline FFD path is wired here (Step 7) on SSD; the NCC/brain-MRI cost
  selection (Step 8) passes ``cost_fn=similarity.ncc_cost`` through the same
  driver — for FFD that only gates LM accept/reject, the descent direction
  stays the SSD linearization (the resampled-gradient Jacobian above).
- The entire solve runs under ``torch.no_grad``: the inner iteration is a
  classical numerical optimisation, NOT an unrolled autograd graph. Outer
  differentiability of the *converged* solution w.r.t. the images is supplied
  separately by the DEQ-style implicit-diff wrapper (Step 9), so graph memory
  stays bounded regardless of inner-iteration count.

Conventions match ``src/warp.py``: image tensors are ``(1, 1, H, W)`` float32
in ``[0, 1]``; the affine ``matrix`` is the ``(2, 3)`` center-origin pixel-space
*backward* map ``W`` that ``affine_warp`` consumes, with parameter vector
``p = [m00, m01, m02, m10, m11, m12]`` (identity ``= [1,0,0,0,1,0]``).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from warp import affine_warp, bspline_warp, _cubic_bspline_basis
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


def lk_affine_level(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    matrix_init: Optional[torch.Tensor] = None,
    *,
    max_iters: int = DEFAULT_MAX_ITERS,
    lambda_init: float = LAMBDA_INIT,
    lambda_max: float = LAMBDA_MAX,
    cost_rtol: float = COST_RTOL,
    step_atol: float = STEP_ATOL,
    cost_fn: Optional[CostFn] = None,
) -> tuple[torch.Tensor, dict]:
    """Refine an affine transform at a single resolution by IC-LK + LM.

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors. ``fixed`` is the template;
        its gradient defines the (constant) steepest-descent images.
    matrix_init : (2, 3) tensor, the starting backward affine map. Defaults to
        identity. This is where the coarser pyramid level's (rescaled) estimate
        is injected by the Step 5 driver.
    max_iters : maximum LM trial steps.
    lambda_init : initial (and per-call reset) LM damping.
    lambda_max : abort once damping exceeds this (no usable descent direction).
    cost_rtol : stop when an accepted step improves the cost by less than this
        relative amount.
    step_atol : stop when the parameter update L2 norm falls below this.
    cost_fn : scalar cost used only for the LM accept/reject test, defaulting
        to :func:`similarity.ssd`. The Gauss-Newton *descent direction* is
        always the SSD linearization (see module docstring, "Scope"); passing
        a different ``cost_fn`` only changes which trial steps are accepted.

    Returns
    -------
    (matrix, info)
        ``matrix`` : (2, 3) float32 tensor, the refined backward affine map,
            detached (no autograd history -- Step 9 supplies the outer VJP).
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

    with torch.no_grad():
        # --- assembled ONCE per level (the inverse-compositional payoff) ------
        sd = _affine_steepest_descent(fixed)              # (H*W, 6) float32
        sd64 = sd.to(torch.float64)
        hess = sd64.t() @ sd64                            # (6, 6) float64, = sum SD SD^T
        diag = torch.diagonal(hess).clone()               # (6,) for Marquardt scaling
        # Guard a structurally rank-deficient diagonal (e.g. a flat level): a
        # zero diagonal entry would make the damped system singular for any
        # lambda. Floor non-positive entries by the mean curvature of the
        # positive ones so the damped step stays finite.
        diag_floor = float(diag[diag > 0].mean()) if bool((diag > 0).any()) else 1.0
        diag = torch.where(diag > 0, diag, diag.new_full((), diag_floor))

        # --- running estimate -------------------------------------------------
        if matrix_init is None:
            mat = _identity_affine(work_dtype, device)
        else:
            if matrix_init.shape != (2, 3):
                raise ValueError(
                    f"matrix_init must be (2,3), got {tuple(matrix_init.shape)}")
            mat = matrix_init.detach().to(work_dtype)
        m_hom = _to_homogeneous(mat.to(torch.float64))    # (3, 3) float64

        warped = affine_warp(moving, _from_homogeneous(m_hom).to(work_dtype))
        cost = float(cost_fn(warped, fixed))

        lam = float(lambda_init)
        info = {"iters": 0, "final_cost": cost, "lambda": lam, "converged": False}

        for it in range(1, max_iters + 1):
            # Right-hand side b = sum_x SD(x) . residual(x); residual is the
            # *photometric* error (warped moving - fixed), the SSD Gauss-Newton
            # RHS. Accumulated in float64 (compensated reduction).
            resid = (warped - fixed).reshape(-1).to(torch.float64)   # (H*W,)
            b = sd64.t() @ resid                                     # (6,) float64

            step = _solve_damped(hess, diag, b, lam)
            if step is None:
                # Cholesky failed -> system not PD at this lambda; damp harder.
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break
                continue

            # Inverse-compositional update: W <- W o (dW)^{-1}.
            dm_hom = _to_homogeneous(_params_to_affine(step))        # (3,3) f64
            try:
                dm_inv = torch.linalg.inv(dm_hom)
            except RuntimeError:
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break
                continue
            m_cand = m_hom @ dm_inv

            warped_cand = affine_warp(
                moving, _from_homogeneous(m_cand).to(work_dtype))
            cost_cand = float(cost_fn(warped_cand, fixed))

            if cost_cand < cost:
                # Accept: take the step, relax damping toward Gauss-Newton.
                rel_impr = (cost - cost_cand) / (abs(cost) + 1e-30)
                step_norm = float(step.norm())
                m_hom = m_cand
                warped = warped_cand
                cost = cost_cand
                lam = max(lam / LAMBDA_FACTOR, 1e-12)
                info.update(iters=it, final_cost=cost)
                if rel_impr < cost_rtol or step_norm < step_atol:
                    info["converged"] = True
                    break
            else:
                # Reject: stiffen damping (toward gradient descent), retry.
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break

        info["iters"] = info.get("iters", 0)
        info["final_cost"] = cost
        info["lambda"] = lam
        result = _from_homogeneous(m_hom).to(work_dtype).contiguous()
        return result, info


# ---------------------------------------------------------------------------
# B-spline FFD (forward-additive LM) — code_plan Step 7
# ---------------------------------------------------------------------------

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
    the moving image's spatial gradient *resampled at the current warp* (so the
    Jacobian is correct, not the cheaper ``grad(warped-image)`` approximation)
    times the constant separable B-spline basis weight. The normal equations
    are formed and Cholesky-solved in **float64** exactly as in the affine path;
    the regularizer is an exact homogeneous quadratic so its contribution is the
    constant Hessian ``H_reg`` and gradient ``H_reg @ phi`` (computed once via
    autograd, then reused — no per-iteration autograd).

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors.
    control_grid_init : (Hc, Wc, 2) starting control grid (pixel displacements,
        ``(dx, dy)``). Defaults to zeros (identity warp). The Step 5 driver
        injects the coarser level's (doubled) estimate here as a warm start.
    grid_shape : ``(Hc, Wc)`` control-grid resolution. Defaults to ``(4, 4)`` to
        match both FFD fixtures (``bspline_random_2d``, ``brain_mri_real``).
    cost_fn : scalar cost for the LM accept/reject test, default
        :func:`similarity.ssd`. The descent *direction* is always the SSD
        linearization (resampled-gradient Jacobian); ``cost_fn`` only gates which
        trial steps are accepted (Step 8 passes ``ncc_cost`` for brain MRI).
    lambda_bend, lambda_anchor : regularizer weights (see
        ``src/regularizers.py``). Defaults imported from that module so it stays
        the single source of truth.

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
# Affine-specific geometry
# ---------------------------------------------------------------------------

def _affine_steepest_descent(fixed: torch.Tensor) -> torch.Tensor:
    """Constant steepest-descent images for the affine warp (IC formulation).

    Returns a ``(H*W, 6)`` float32 matrix whose row for pixel ``(x, y)`` (in
    center-origin pixel coordinates, matching ``warp.affine_warp``) is

        [ gx*x, gx*y, gx, gy*x, gy*y, gy ]

    where ``(gx, gy) = grad(fixed)`` in pixel units. This is
    ``grad(fixed) . (dW/dp)|_{p=identity}`` for the parameterisation
    ``W(x;p) = [[m00 m01 m02],[m10 m11 m12]] @ [x, y, 1]``, whose Jacobian at
    each pixel is ``[[x,y,1,0,0,0],[0,0,0,x,y,1]]``.
    """
    _, _, h, w = fixed.shape
    img2d = fixed.reshape(h, w)
    dtype, device = fixed.dtype, fixed.device

    # Pixel-unit gradients: second-order central in the interior, first-order
    # at the borders (torch.gradient default), spacing = 1 px.
    gy, gx = torch.gradient(img2d, dim=(0, 1))

    ys = torch.arange(h, dtype=dtype, device=device) - (h - 1) / 2.0
    xs = torch.arange(w, dtype=dtype, device=device) - (w - 1) / 2.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    sd = torch.stack(
        [gx * xx, gx * yy, gx, gy * xx, gy * yy, gy], dim=-1
    )  # (H, W, 6)
    return sd.reshape(h * w, 6)


def _params_to_affine(p: torch.Tensor) -> torch.Tensor:
    """Map a 6-vector LM step to a (2,3) incremental affine = identity + dp."""
    m = torch.zeros(2, 3, dtype=p.dtype, device=p.device)
    m[0, 0] = 1.0 + p[0]
    m[0, 1] = p[1]
    m[0, 2] = p[2]
    m[1, 0] = p[3]
    m[1, 1] = 1.0 + p[4]
    m[1, 2] = p[5]
    return m


def _identity_affine(dtype: torch.dtype, device) -> torch.Tensor:
    return torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Linear algebra (float64)
# ---------------------------------------------------------------------------

def _solve_damped(
    hess: torch.Tensor, diag: torch.Tensor, b: torch.Tensor, lam: float
) -> Optional[torch.Tensor]:
    """Solve ``(H + lam*diag(H)) dp = b`` by float64 Cholesky.

    Returns the step ``dp`` (float64), or ``None`` if the damped system is not
    positive-definite (the caller stiffens ``lam`` and retries).
    """
    a = hess + lam * torch.diag(diag)
    try:
        L = torch.linalg.cholesky(a)
    except RuntimeError:
        return None
    return torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)


# ---------------------------------------------------------------------------
# Homogeneous (3x3) <-> (2x3) helpers
# ---------------------------------------------------------------------------

def _to_homogeneous(mat: torch.Tensor) -> torch.Tensor:
    """(2,3) affine -> (3,3) homogeneous with bottom row [0, 0, 1]."""
    bottom = torch.tensor([0.0, 0.0, 1.0], dtype=mat.dtype, device=mat.device)
    return torch.cat([mat, bottom.unsqueeze(0)], dim=0)


def _from_homogeneous(mat_hom: torch.Tensor) -> torch.Tensor:
    """(3,3) homogeneous -> (2,3) affine (drops the [0,0,1] row)."""
    return mat_hom[:2, :]


def _check_image(t: torch.Tensor, name: str) -> None:
    if t.dim() != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"{name} must be (1,1,H,W), got {tuple(t.shape)}")
