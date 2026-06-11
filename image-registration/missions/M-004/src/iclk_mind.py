"""Inverse-Compositional Lucas-Kanade + mixed-precision LM over the MIND-SSC-12
descriptor, for M-004 (code_plan Step 3).

This is M-002's ``iclk.py`` numerical core (IC-LK affine + forward-additive
B-spline FFD, both with a float64 normal-equation accumulate and a float64
Cholesky solve) re-derived to operate on the **MIND-SSC descriptor field**
instead of raw intensity. That single substitution is what lets the same LM
machinery register T1<->T2 pairs, where the intensity correspondence is broken
and an SSD/NCC descent direction would optimise to the wrong minimum.

Why the descriptor field, and what the linearization actually is
----------------------------------------------------------------
Treat the 12-channel descriptor ``M(I) = mind_ssc(I)`` as a vector-valued
"image" and run the standard (multi-channel) LK linearization *on the
descriptor field*:

  * affine path (inverse-compositional, Baker & Matthews IJCV 2004 §3.2): the
    steepest-descent images are ``SD_c = grad(M_c(fixed)) . dW/dp|_{p=0}`` for
    each channel ``c`` -- the spatial gradient of the *template's* descriptor
    field times the warp Jacobian. Because the template never moves, ``SD`` and
    the Gauss-Newton Hessian ``H = sum_{c,x} SD_c SD_c^T`` are constant across
    inner iterations and assembled ONCE per pyramid level. The per-iteration
    residual is ``r_c(x) = M_c(warp(moving)) - M_c(fixed)``; the RHS is
    ``b = sum_{c,x} SD_c(x) r_c(x)``. The 12-channel ``JᵀJ`` is assembled
    per-channel then summed (so it is the same 6x6 / banded structure M-002
    used, inflated only by the constant channel-sum -- never a 12x larger
    system).

  * B-spline FFD path (forward-additive LM): the inverse-compositional trick
    does not transfer to the FFD group (composition of two cubic-B-spline
    fields is not a cubic-B-spline field), so the descriptor-field gradient is
    re-evaluated on the warped image each iteration:
    ``J_{c,k} = grad(M_c(warp(moving))) . d disp / d phi_k``, summed over the 12
    channels, plus the exact-quadratic bending+anchor regularizer
    (``shared/regularizers.ffd_regularizer``).

HONEST CAVEAT (flagged for the domain expert, not buried -- CLAUDE.md):
this is the *descriptor-field* linearization standard in MIND-LK registration
(Heinrich's deeds, and most MIND/LK work): we differentiate the spatial
gradient of the descriptor *field*, NOT the MIND *operator* through the warp.
The exact operator gradient would be correct but expensive and brings no
descent-direction benefit here; the inner solve only needs a good GN direction
+ an LM accept/reject test on the true MIND residual energy (which we DO
evaluate exactly via ``mind_ssc_cost`` / the residual norm). The *outer*
differentiability of the converged solution w.r.t. the images -- what the
oracle's ``differentiable_ok`` checks -- is supplied separately by the
implicit-diff wrapper (Step 6) as a Gauss-Newton ``JᵀJ`` back-substitution,
NEVER autograd double-backward through grid_sample (pillar gotcha #5).

Scope / what is deferred
------------------------
- Both level solvers run under ``torch.no_grad`` -- the inner iteration is a
  classical numerical optimisation, not an unrolled autograd graph, so graph
  memory stays bounded regardless of inner-iteration count.
- The pyramid driver (``register.py``, Step 4) calls these once per level and
  injects the coarser level's rescaled estimate as a warm start.

Conventions match ``shared/warp.py``: image tensors are ``(1, 1, H, W)`` float
in ``[0, 1]`` (both T1 and T2), ``align_corners=True``; the affine ``matrix``
is the ``(2, 3)`` center-origin pixel-space backward map, parameter vector
``p = [m00, m01, m02, m10, m11, m12]`` (identity ``= [1,0,0,0,1,0]``); the FFD
``control_grid`` is ``(Hc, Wc, 2)`` pixel displacements ``(dx, dy)``.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from warp import affine_warp, bspline_warp, _cubic_bspline_basis
from regularizers import ffd_regularizer, LAMBDA_BEND, LAMBDA_ANCHOR
from similarity_mind_ssc import mind_ssc

# LM schedule (More 1978). lambda_init is also the per-level reset value
# (per-level reset realises Engel et al. DSO TPAMI 2018 §4.2 when the Step-4
# driver calls these once per pyramid level).
LAMBDA_INIT = 1e-3
LAMBDA_FACTOR = 10.0
LAMBDA_MAX = 1e8
# Convergence: stop on a tiny relative cost improvement or a tiny step.
DEFAULT_MAX_ITERS = 30
COST_RTOL = 1e-7
STEP_ATOL = 1e-7

# Canonical MIND-SSC descriptor geometry (matches similarity_mind_ssc defaults).
PATCH_RADIUS = 1
NEIGH_RADIUS = 2

# A scalar cost over the MIND residual: cost_fn(M_warped, M_fixed) -> scalar.
# Defaults to the residual energy (||M_warped - M_fixed||^2) computed from the
# descriptors the solver already holds; an override only gates LM accept/reject.
CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# Affine (inverse-compositional) — code_plan Step 3
# ---------------------------------------------------------------------------

def lk_affine_level_mind(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    matrix_init: Optional[torch.Tensor] = None,
    *,
    patch_radius: int = PATCH_RADIUS,
    neigh_radius: int = NEIGH_RADIUS,
    max_iters: int = DEFAULT_MAX_ITERS,
    lambda_init: float = LAMBDA_INIT,
    lambda_max: float = LAMBDA_MAX,
    cost_rtol: float = COST_RTOL,
    step_atol: float = STEP_ATOL,
    cost_fn: Optional[CostFn] = None,
) -> tuple[torch.Tensor, dict]:
    """Refine an affine transform at one resolution by IC-LK + LM on MIND-SSC.

    The steepest-descent images are the spatial gradient of the *fixed*
    descriptor field ``mind_ssc(fixed)`` times the affine warp Jacobian,
    assembled once (the inverse-compositional payoff). Each iteration re-warps
    ``moving``, recomputes ``mind_ssc(warped)``, and forms the descriptor
    residual against the cached template descriptor.

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float tensors. ``fixed`` is the template; its
        MIND-SSC descriptor field defines the constant steepest-descent images.
    matrix_init : (2, 3) starting backward affine map (default identity). The
        Step-4 driver injects the coarser level's rescaled estimate here.
    patch_radius, neigh_radius : MIND-SSC descriptor geometry (see
        ``similarity_mind_ssc.mind_ssc``).
    cost_fn : optional scalar cost over (M_warped, M_fixed) used ONLY for the LM
        accept/reject test; the GN descent direction is always the MIND-LK
        linearization above. Defaults to the residual energy.

    Returns
    -------
    (matrix, info)
        ``matrix`` : (2, 3) detached refined backward affine map (no autograd
            history -- Step 6 supplies the outer VJP).
        ``info`` : dict with ``iters``, ``final_cost``, ``lambda``, ``converged``.
    """
    _check_image(moving, "moving")
    _check_image(fixed, "fixed")
    if moving.shape != fixed.shape:
        raise ValueError(
            f"moving/fixed must match, got {tuple(moving.shape)} vs {tuple(fixed.shape)}"
        )

    work_dtype = fixed.dtype
    device = fixed.device
    _, _, h, w = fixed.shape

    with torch.no_grad():
        # --- template descriptor + constant steepest-descent images ----------
        m_fixed = mind_ssc(fixed, patch_radius, neigh_radius)   # (1,12,H,W)
        sd = _mind_affine_steepest_descent(m_fixed)             # (12*H*W, 6) f64
        hess = sd.t() @ sd                                      # (6,6) f64 = sum SD SD^T
        diag = _marquardt_diag(hess)

        # --- running estimate -------------------------------------------------
        if matrix_init is None:
            mat = _identity_affine(work_dtype, device)
        else:
            if matrix_init.shape != (2, 3):
                raise ValueError(
                    f"matrix_init must be (2,3), got {tuple(matrix_init.shape)}")
            mat = matrix_init.detach().to(work_dtype)
        m_hom = _to_homogeneous(mat.to(torch.float64))          # (3,3) f64

        warped = affine_warp(moving, _from_homogeneous(m_hom).to(work_dtype))
        m_warp = mind_ssc(warped, patch_radius, neigh_radius)   # (1,12,H,W)
        cost = _mind_cost(m_warp, m_fixed, cost_fn)

        lam = float(lambda_init)
        info = {"iters": 0, "final_cost": cost, "lambda": lam, "converged": False}

        for it in range(1, max_iters + 1):
            # Descriptor residual r_c = M_c(warped) - M_c(fixed); RHS b = SD^T r.
            resid = (m_warp - m_fixed).reshape(-1).to(torch.float64)   # (12HW,)
            b = sd.t() @ resid                                         # (6,) f64

            step = _solve_damped(hess, diag, b, lam)
            if step is None:
                lam *= LAMBDA_FACTOR
                if lam > lambda_max:
                    break
                continue

            # Inverse-compositional update: W <- W o (dW)^{-1}.
            dm_hom = _to_homogeneous(_params_to_affine(step))          # (3,3) f64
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
            m_warp_cand = mind_ssc(warped_cand, patch_radius, neigh_radius)
            cost_cand = _mind_cost(m_warp_cand, m_fixed, cost_fn)

            if cost_cand < cost:
                rel_impr = (cost - cost_cand) / (abs(cost) + 1e-30)
                step_norm = float(step.norm())
                m_hom = m_cand
                warped = warped_cand
                m_warp = m_warp_cand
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
        result = _from_homogeneous(m_hom).to(work_dtype).contiguous()
        return result, info


# ---------------------------------------------------------------------------
# B-spline FFD (forward-additive LM) — code_plan Step 3 (FFD structure)
# ---------------------------------------------------------------------------

def lk_bspline_level_mind(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    control_grid_init: Optional[torch.Tensor] = None,
    *,
    grid_shape: tuple[int, int] = (4, 4),
    patch_radius: int = PATCH_RADIUS,
    neigh_radius: int = NEIGH_RADIUS,
    max_iters: int = DEFAULT_MAX_ITERS,
    lambda_init: float = LAMBDA_INIT,
    lambda_max: float = LAMBDA_MAX,
    cost_rtol: float = COST_RTOL,
    step_atol: float = STEP_ATOL,
    cost_fn: Optional[CostFn] = None,
    lambda_bend: float = LAMBDA_BEND,
    lambda_anchor: float = LAMBDA_ANCHOR,
) -> tuple[torch.Tensor, dict]:
    """Refine a B-spline FFD control grid at one resolution by LM on MIND-SSC.

    Forward-additive Gauss-Newton/LM on the control-grid displacements ``phi``;
    the objective is the MIND descriptor residual energy plus the
    bending-energy + corner-anchor regularizer (``regularizers.ffd_regularizer``):

        C(phi) = || mind_ssc(bspline_warp(moving, phi)) - mind_ssc(fixed) ||^2
                 + R(phi)

    The 12-channel Jacobian ``J_{c,k} = grad(M_c(warped)) . d disp/d phi_k`` is
    assembled per channel and the normal equations summed over channels, so the
    system stays the banded FFD structure of M-002 (inflated only by the
    channel sum). The regularizer is an exact homogeneous quadratic: its Hessian
    ``H_reg`` is constant and ``grad(R)|phi = H_reg @ phi`` (computed once).

    Parameters
    ----------
    control_grid_init : (Hc, Wc, 2) starting displacements (default zeros =
        identity). The Step-4 driver injects the coarser level's doubled
        estimate as a warm start.
    grid_shape : ``(Hc, Wc)`` control-grid resolution.
    cost_fn : optional scalar cost over (M_warped, M_fixed) for the LM
        accept/reject test (the regularizer is always added on top); the descent
        direction is always the MIND-LK linearization. Defaults to residual
        energy.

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

    work_dtype = fixed.dtype
    device = fixed.device
    _, _, h, w = fixed.shape
    hc, wc = grid_shape
    n_param = hc * wc * 2

    with torch.no_grad():
        # --- constants for this level ----------------------------------------
        # Template descriptor (the residual target) is fixed across iterations;
        # only its *gradient* is re-evaluated on the warped image (forward-add).
        m_fixed = mind_ssc(fixed, patch_radius, neigh_radius)     # (1,12,H,W)
        n_chan = m_fixed.shape[1]

        # Separable cubic-B-spline basis, IMPORTED from warp.py so the Jacobian
        # uses byte-identical densification weights as the forward warp.
        by = _cubic_bspline_basis(h, hc, work_dtype, device)      # (H, Hc)
        bx = _cubic_bspline_basis(w, wc, work_dtype, device)      # (W, Wc)
        b_full = torch.einsum("hi,wj->hwij", by, bx)              # (H,W,Hc,Wc)
        bflat = b_full.reshape(h * w, hc * wc).to(torch.float64)  # (HW, Hc*Wc)

        # Regularizer Hessian (constant; R is a homogeneous quadratic).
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
            m_warp = mind_ssc(bspline_warp(moving, grid), patch_radius, neigh_radius)
            return (_mind_cost(m_warp, m_fixed, cost_fn)
                    + float(ffd_regularizer(grid, lambda_bend, lambda_anchor)))

        cost = _total_cost(cg)
        lam = float(lambda_init)
        info = {"iters": 0, "final_cost": cost, "lambda": lam, "converged": False}

        for it in range(1, max_iters + 1):
            warped = bspline_warp(moving, cg)
            m_warp = mind_ssc(warped, patch_radius, neigh_radius)  # (1,12,H,W)
            # Per-channel spatial gradient of the warped descriptor field.
            mc = m_warp[0]                                         # (12,H,W)
            gy, gx = torch.gradient(mc, dim=(1, 2))                # each (12,H,W)
            resid = (m_warp - m_fixed)[0].to(torch.float64)        # (12,H,W)

            # 12-channel JᵀJ / Jᵀr assembled per channel then summed. Each
            # channel block is exactly the M-002 (HW, n_param) FFD Jacobian, so
            # peak memory stays at one channel's block (no 12*HW materialised).
            phi = cg.reshape(-1).to(torch.float64)
            hess = reg_H.clone()                                   # (n,n)
            grad = reg_H @ phi                                     # (n,)
            for c in range(n_chan):
                gxc = gx[c].reshape(-1).to(torch.float64)          # (HW,)
                gyc = gy[c].reshape(-1).to(torch.float64)
                jx = gxc.unsqueeze(1) * bflat                      # (HW, Hc*Wc)
                jy = gyc.unsqueeze(1) * bflat
                jc = torch.stack([jx, jy], dim=-1).reshape(h * w, n_param)
                rc = resid[c].reshape(-1)                          # (HW,)
                hess = hess + 2.0 * (jc.t() @ jc)
                grad = grad + 2.0 * (jc.t() @ rc)

            diag = _marquardt_diag(hess)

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


# ---------------------------------------------------------------------------
# MIND steepest-descent / cost
# ---------------------------------------------------------------------------

def _mind_affine_steepest_descent(m_fixed: torch.Tensor) -> torch.Tensor:
    """Constant IC steepest-descent images for the affine warp over MIND-SSC.

    Returns a ``(12*H*W, 6)`` float64 matrix. For channel ``c`` and pixel
    ``(x, y)`` (center-origin pixel coords, matching ``warp.affine_warp``) the
    row is

        [ gx_c*x, gx_c*y, gx_c, gy_c*x, gy_c*y, gy_c ]

    where ``(gx_c, gy_c) = grad(M_c(fixed))`` -- the spatial gradient of the
    template descriptor channel. This is
    ``grad(M_c(fixed)) . (dW/dp)|_{p=identity}`` for the affine parameterisation
    ``W(x;p) = [[m00 m01 m02],[m10 m11 m12]] @ [x, y, 1]`` whose per-pixel
    Jacobian is ``[[x,y,1,0,0,0],[0,0,0,x,y,1]]``. Rows are ordered
    channel-major (``c*H*W + y*W + x``) so they line up with
    ``(M(warp) - M(fixed)).reshape(-1)``.
    """
    _, n_chan, h, w = m_fixed.shape
    mc = m_fixed[0]                                   # (12, H, W)
    dtype, device = m_fixed.dtype, m_fixed.device

    # Per-channel pixel-unit spatial gradient (central interior, one-sided edge).
    gy, gx = torch.gradient(mc, dim=(1, 2))           # each (12, H, W)

    ys = torch.arange(h, dtype=dtype, device=device) - (h - 1) / 2.0
    xs = torch.arange(w, dtype=dtype, device=device) - (w - 1) / 2.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")    # (H, W)
    xx = xx.unsqueeze(0)                              # (1, H, W) -> broadcast over channels
    yy = yy.unsqueeze(0)

    sd = torch.stack(
        [gx * xx, gx * yy, gx, gy * xx, gy * yy, gy], dim=-1
    )                                                 # (12, H, W, 6)
    return sd.reshape(n_chan * h * w, 6).to(torch.float64)


def _mind_cost(
    m_warp: torch.Tensor,
    m_fixed: torch.Tensor,
    cost_fn: Optional[CostFn],
) -> float:
    """Scalar LM accept/reject cost over two MIND-SSC descriptor fields.

    Default is the descriptor residual energy ``||M_warp - M_fixed||^2`` with a
    float64 accumulator (identical to ``similarity_mind_ssc.mind_ssc_cost``
    evaluated on the pre-computed descriptors -- this IS the quantity the GN
    step minimises, so the accept/reject test is consistent with the descent
    direction). An override ``cost_fn`` is honoured verbatim for callers that
    want a different accept/reject gate.
    """
    if cost_fn is not None:
        return float(cost_fn(m_warp, m_fixed))
    r = (m_warp - m_fixed).to(torch.float64)
    return float((r * r).sum())


# ---------------------------------------------------------------------------
# Affine-specific geometry (mission-local copies of the M-002 helpers)
# ---------------------------------------------------------------------------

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
# Regularizer Hessian (FFD)
# ---------------------------------------------------------------------------

def _ffd_reg_hessian(hc: int, wc: int, lambda_bend: float,
                     lambda_anchor: float, device) -> torch.Tensor:
    """Constant (n,n) float64 Hessian of ``ffd_regularizer`` over a flat grid.

    ``ffd_regularizer`` is a homogeneous quadratic in the control displacements,
    so its Hessian is independent of the evaluation point and ``grad|phi ==
    H_reg @ phi``. Evaluated once via ``autograd.functional.hessian`` at
    ``phi = 0`` inside a local ``enable_grad`` (the surrounding solve runs under
    ``no_grad``). The regularizer contains no ``grid_sample``, so this
    second-order autograd is safe (pillar gotcha #5 only bans double-backward
    *through* grid_sample).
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

def _marquardt_diag(hess: torch.Tensor) -> torch.Tensor:
    """Marquardt diagonal-scaling vector with a rank-deficiency floor.

    Returns ``diag(H)`` with non-positive entries floored by the mean of the
    positive ones, so the damped system ``(H + lam*diag) dp = b`` stays finite
    even on a structurally flat level (a zero diagonal entry would make the
    damped system singular for any ``lam``).
    """
    diag = torch.diagonal(hess).clone()
    diag_floor = float(diag[diag > 0].mean()) if bool((diag > 0).any()) else 1.0
    return torch.where(diag > 0, diag, diag.new_full((), diag_floor))


def _solve_damped(
    hess: torch.Tensor, diag: torch.Tensor, b: torch.Tensor, lam: float
) -> Optional[torch.Tensor]:
    """Solve ``(H + lam*diag(H)) dp = b`` by float64 Cholesky.

    Returns the step ``dp`` (float64), or ``None`` if the damped system is not
    positive-definite (the caller stiffens ``lam`` and retries). Marquardt's
    diagonal scaling (``lam*diag(H)``, not ``lam*I``) keeps the damping
    commensurate with each parameter's curvature (Marquardt JSIAM 1963).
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
