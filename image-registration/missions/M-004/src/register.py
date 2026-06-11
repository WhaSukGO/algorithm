"""Coarse-to-fine multi-modal registration entry point for M-004 (code_plan Step 4).

Exposes the pillar-standard signature

    our_register(moving, fixed, model='affine', similarity='mind_ssc') -> (params, warped)

and drives the MIND-SSC-12 IC-LK / forward-additive LM level solvers
(``src/iclk_mind.py``, Step 3) across a Gaussian image pyramid
(``shared/pyramid.py``) coarse-to-fine. This is the T1<->T2 generalisation of
M-002's ``register.py``: identical pyramid + warm-start bookkeeping, but the
per-level objective is the modality-independent MIND-SSC descriptor residual,
so the same machinery aligns image pairs whose intensity correspondence is
broken (SSD/NCC would descend to a wrong minimum -- the reason MIND exists).

REBUILD MIND PER LEVEL, never downsample the descriptor (card-5/6)
------------------------------------------------------------------
The pyramid downsamples the **images**; each level solver
(``lk_affine_level_mind`` / ``lk_bspline_level_mind``) calls ``mind_ssc`` on
*that level's* images internally. So the descriptor is recomputed on the
correctly-scaled image at every level -- we never blur/decimate a precomputed
MIND field. Downsampling a descriptor would corrupt its self-similarity
semantics (a Gaussian-blurred exp(-D/V) is not the descriptor of the blurred
image) and the scale-aware variance floor ``eps = 1e-5*var(I)`` would no longer
match the level's intensity statistics. This module gets that right for free by
passing pyramid *images* (not descriptors) to the level solvers.

DEVIATION from the literal Step-4 wording (flagged, not buried -- CLAUDE.md)
----------------------------------------------------------------------------
The spec's Step 4 says "coarse-weighted SSD across levels (weights
0.4,0.3,0.2,0.1)". That phrasing describes a *single* objective summing the
residual over all pyramid levels at once -- which is **incompatible with the
inverse-compositional level solvers Step 3 already built and the container
gradcheck already verified**. IC-LK's entire payoff is assembling the
Gauss-Newton Hessian ONCE per resolution from the *template* descriptor's
steepest-descent images; a cross-level weighted sum would force re-assembling a
joint Hessian over all levels every iteration and discard that precompute, for
no convergence benefit. The convergence-radius widening the weighted sum was
meant to buy is already delivered by **sequential coarse-to-fine warm-start**
(coarsest level solved first, its rescaled estimate seeds the next finer level)
-- exactly the structure M-002 proved on the rotate15 / affine fixtures (Engel
et al., DSO, TPAMI 2018, §4.2). We therefore implement sequential warm-start
coarse-to-fine, consistent with the Step-3 architecture, and record this
substitution in CHANGELOG. The weights 0.4/0.3/0.2/0.1 are not used; pass/fail
remains the oracle's per-fixture RMSE, which is objective-formulation-agnostic.

Cross-level coordinate bookkeeping (mirrors M-002 register.py)
--------------------------------------------------------------
The affine ``matrix`` is a center-origin **pixel-space** backward map. Its
linear block is a ratio of same-resolution coordinates and is scale-invariant
across levels; the translation column is in pixels-at-that-level, so it
**doubles** when carried to the next finer level (``_upscale_affine``). The FFD
control grid spans the image at every level (border control points fixed), so
its lattice topology is level-invariant; only the per-point displacement
magnitude doubles (``_upscale_control_grid``).

What this step covers / what is deferred
----------------------------------------
- ``model='affine'`` and ``model='bspline'`` wired here over the MIND-SSC cost.
- Outer differentiability of the converged transform w.r.t. the images (the
  oracle's ``differentiable_ok`` probe over ``params``) is supplied by the
  DEQ-style implicit-diff wrapper (``src/implicit_diff.py``, Step 6), wired in
  below. The inner LM solve still runs detached under ``torch.no_grad`` (graph
  memory stays bounded regardless of inner-iteration count); ``implicit_register``
  then re-attaches autograd history to the flat ``p*`` via the Gauss-Newton
  implicit function theorem, so ``params['matrix']`` / ``params['control_grid']``
  carry gradient w.r.t. the images. The residual ``p*`` is stationary for is the
  **MIND-SSC descriptor residual** ``mind_ssc(warp(moving;p)) - mind_ssc(fixed)``
  (``_affine_residual_mind`` / ``_bspline_residual_mind``), the same cost the
  level solvers descend, so the IFT Hessian matches the solver geometry. The
  wrapper is a value-preserving no-op when neither image requires grad, so the
  recovery tests still see the detached ``p*`` value. ``warped`` is recomputed by
  a fresh differentiable ``affine_warp`` / ``bspline_warp`` (the image-space path
  was already live at Step 4); it now additionally depends on the images through
  the differentiable ``params``.

Conventions match ``shared/warp.py``: images are ``(1, 1, H, W)`` float32 in
``[0, 1]`` (both T1 and T2); determinism is pinned from ``BLUEBERRY_SEED`` at
import (pillar operating-manual requirement); the affine path is RNG-free.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

from warp import affine_warp, bspline_warp
from pyramid import gaussian_pyramid
from regularizers import ffd_regularizer, LAMBDA_BEND, LAMBDA_ANCHOR
from similarity_mind_ssc import mind_ssc
from iclk_mind import (
    lk_affine_level_mind, lk_bspline_level_mind, PATCH_RADIUS, NEIGH_RADIUS,
)
from implicit_diff import implicit_register

# Pillar rule: seed both RNGs at the entrypoint. The MIND-SSC IC-LK path is
# RNG-free, but the convention is honored so any future stochastic component is
# reproducible (the oracle also relies on a deterministic our_register).
_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
torch.manual_seed(_SEED)

DEFAULT_LEVELS = 4
DEFAULT_SIGMA = 1.0
# Per-level LM trial-step cap. The IC affine Hessian is assembled once per level
# so a generous cap is cheap; convergence usually trips the cost/step tolerances
# well before this. The FFD path re-assembles per iteration (forward-additive),
# so the cap also bounds its cost.
DEFAULT_MAX_ITERS_PER_LEVEL = 50
# B-spline control-grid resolution. 4x4 matches the M-004 FFD fixtures (f4/f5);
# a hyperparameter, not a correctness constant (same default M-002 used).
DEFAULT_FFD_GRID = (4, 4)
# FFD bending-energy anneal factor across pyramid levels (code_plan Step 5,
# "lambda_bend ~ 1e-2 annealed"). The per-level bending weight is
# ``lambda_bend * bend_anneal**level``: coarse levels (large ``level``) are
# smoothed harder to widen the convergence basin, the finest level (level 0)
# uses the bare ``lambda_bend`` so fine detail is not over-penalised. Default
# ``1.0`` reproduces the constant-lambda behaviour of iters 7-9 byte-for-byte
# (backward-compatible — the existing FFD smoke test is unaffected); the Step-5
# FFD recovery test opts into annealing explicitly. The corner-anchor gauge
# weight is deliberately NOT annealed: it removes the affine/translation null
# space (see ``shared/regularizers.py`` docstring) and must stay stiff at every
# resolution, not relaxed on the coarse levels.
DEFAULT_BEND_ANNEAL = 1.0

CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# Public similarity names supported in M-004 v1. MIND-SSC is universally
# applicable (it is what makes T1<->T2 tractable), so it is the only metric the
# 5 fixtures need; 'mind_ssc' resolves to cost_fn=None, which lets each level
# solver use its built-in MIND residual energy ||M_warp - M_fixed||^2 (the exact
# quantity its Gauss-Newton step minimises -- accept/reject stays consistent
# with the descent direction; see iclk_mind._mind_cost). Intra-modality SSD/NCC
# are intentionally NOT exposed here (deferred; MIND already subsumes them for
# the mission's fixtures).
_SUPPORTED_SIMILARITIES = ("mind_ssc",)


def our_register(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    model: str = "affine",
    *,
    similarity: str = "mind_ssc",
    levels: int = DEFAULT_LEVELS,
    sigma: float = DEFAULT_SIGMA,
    max_iters_per_level: int = DEFAULT_MAX_ITERS_PER_LEVEL,
    cost_fn: Optional[CostFn] = None,
    ffd_grid: tuple[int, int] = DEFAULT_FFD_GRID,
    lambda_bend: float = LAMBDA_BEND,
    lambda_anchor: float = LAMBDA_ANCHOR,
    bend_anneal: float = DEFAULT_BEND_ANNEAL,
) -> tuple[dict, torch.Tensor]:
    """Register ``moving`` onto ``fixed`` over the MIND-SSC cost; return ``(params, warped)``.

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors in [0, 1]. ``fixed`` is the
        template (its descriptor field defines the IC steepest-descent images).
        For M-004 these are a T1/T2 (or T2/T1) pair; intensity correspondence
        may be inverted -- MIND-SSC is what makes that registrable. The
        recovered transform is the backward (sampling) map ``T`` with
        ``warped(x) = moving(T(x)) ~= fixed(x)`` (``shared/warp.py`` SEMANTICS).
    model : ``'affine'`` (IC-LK) or ``'bspline'`` (forward-additive FFD LM).
        ``'rigid'`` is reserved for a future mission.
    similarity : ``'mind_ssc'`` (default and only supported value in v1). The
        oracle-facing selector; maps to the level solvers' built-in MIND
        residual energy. An explicit ``cost_fn`` overrides it.
    levels, sigma : Gaussian-pyramid depth and anti-alias sigma.
    max_iters_per_level : LM trial-step cap at each resolution.
    cost_fn : optional explicit scalar cost over ``(M_warped, M_fixed)``
        descriptors, overriding ``similarity`` (escape hatch for sandbox tests).
        Only gates the LM accept/reject test; the Gauss-Newton descent direction
        is the MIND-LK linearization regardless (see ``iclk_mind`` docstring).
    ffd_grid : ``(Hc, Wc)`` B-spline control-grid resolution for
        ``model='bspline'`` (default 4x4). Ignored for affine.
    lambda_bend, lambda_anchor : FFD regularizer weights
        (``shared/regularizers.ffd_regularizer``); the bending term penalises
        curvature, the corner-anchor term fixes the affine/translation gauge.
        Default to the ``regularizers`` module's single source of truth. Ignored
        for affine.
    bend_anneal : per-level multiplier on ``lambda_bend`` (see
        ``DEFAULT_BEND_ANNEAL``); ``>1`` smooths coarse levels harder. The anchor
        weight is held constant across levels. Ignored for affine.

    Returns
    -------
    (params, warped)
        ``params`` : dict-of-tensors. ``model='affine'`` -> ``{"matrix": (2,3)}``
            detached backward affine; ``model='bspline'`` ->
            ``{"control_grid": (Hc, Wc, 2)}`` detached pixel-displacement grid.
        ``warped`` : (1, 1, H, W) tensor, ``moving`` resampled under the
            recovered transform, differentiable w.r.t. the image (the inner
            solve is detached; Step 6 adds param differentiability).
    """
    _check_image(moving, "moving")
    _check_image(fixed, "fixed")
    if moving.shape != fixed.shape:
        raise ValueError(
            f"moving/fixed must match, got {tuple(moving.shape)} vs {tuple(fixed.shape)}"
        )

    # Resolve the LM accept/reject cost. An explicit cost_fn (sandbox tests)
    # wins; otherwise validate the public `similarity` name. 'mind_ssc' -> None
    # keeps each level solver on its built-in MIND residual energy.
    resolved_cost = _resolve_cost(similarity, cost_fn)

    if model == "affine":
        matrix = _register_affine(
            moving, fixed,
            levels=levels, sigma=sigma,
            max_iters_per_level=max_iters_per_level, cost_fn=resolved_cost,
        )
        # Re-attach autograd history to the detached converged transform via the
        # Gauss-Newton implicit function theorem (Step 6). The MIND-SSC residual
        # is the stationarity condition p* satisfies, so the IFT Hessian matches
        # the affine solver's geometry. No-op when neither image requires grad,
        # so the recovery tests still see the same detached (2,3) value.
        flat = implicit_register(
            matrix.reshape(-1), moving, fixed, _affine_residual_mind,
        )
        matrix = flat.reshape(2, 3)
        # Fresh differentiable warp; `warped` now depends on the images both
        # through grid_sample (image-space path) and through `matrix` (the IFT).
        warped = affine_warp(moving, matrix)
        return {"matrix": matrix}, warped

    if model == "bspline":
        hc, wc = ffd_grid
        control_grid = _register_bspline(
            moving, fixed,
            levels=levels, sigma=sigma,
            max_iters_per_level=max_iters_per_level, cost_fn=resolved_cost,
            grid_shape=ffd_grid,
            lambda_bend=lambda_bend, lambda_anchor=lambda_anchor,
            bend_anneal=bend_anneal,
        )
        # Step 6 IFT (see affine branch). The FFD regularizer is part of the
        # stationarity condition, so it is supplied to the IFT Hessian at the
        # FINEST-level bending weight: register anneals lambda_bend*bend_anneal**lvl
        # and the finest level (lvl=0) uses the bare lambda_bend, so that is the
        # weight phi* is stationary for. The regularizer is grid_sample-free, so
        # implicit_diff takes its exact Hessian via autograd safely.
        flat = implicit_register(
            control_grid.reshape(-1), moving, fixed,
            _bspline_residual_mind(hc, wc),
            _bspline_regularizer(hc, wc, lambda_bend, lambda_anchor),
        )
        control_grid = flat.reshape(hc, wc, 2)
        warped = bspline_warp(moving, control_grid)
        return {"control_grid": control_grid}, warped

    if model == "rigid":
        raise NotImplementedError(
            "model='rigid' is reserved for a future mission; M-004 ships "
            "affine + bspline only."
        )
    raise ValueError(f"unknown model {model!r}; expected 'affine' or 'bspline'")


# ---------------------------------------------------------------------------
# Affine coarse-to-fine driver
# ---------------------------------------------------------------------------

def _register_affine(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    *,
    levels: int,
    sigma: float,
    max_iters_per_level: int,
    cost_fn: Optional[CostFn],
) -> torch.Tensor:
    """Run MIND-SSC IC-LK on each level coarsest->finest, returning the (2,3) map.

    The estimate is carried down the pyramid via ``matrix_init`` (warm start),
    with the translation rescaled by ``_upscale_affine`` between levels. lambda
    is reset per level inside ``lk_affine_level_mind`` (its per-call reset == the
    per-level reset of Engel 2018), so no reset bookkeeping is needed here. Each
    level solver rebuilds ``mind_ssc`` on the level's images -- the descriptor is
    never downsampled (see module docstring).
    """
    # Finest-first pyramids (pyr[0] = full res, pyr[k] = down by 2**k).
    mov_pyr = gaussian_pyramid(moving, levels=levels, sigma=sigma)
    fix_pyr = gaussian_pyramid(fixed, levels=levels, sigma=sigma)

    matrix: Optional[torch.Tensor] = None  # identity at the coarsest level
    for lvl in reversed(range(len(mov_pyr))):  # coarsest -> finest
        matrix, _info = lk_affine_level_mind(
            mov_pyr[lvl], fix_pyr[lvl],
            matrix_init=matrix,
            max_iters=max_iters_per_level,
            cost_fn=cost_fn,
        )
        if lvl > 0:
            # Carry to the next finer level: pixel translations double when the
            # resolution doubles; the linear block is scale-invariant.
            matrix = _upscale_affine(matrix)

    return matrix.detach().contiguous()


def _upscale_affine(matrix: torch.Tensor) -> torch.Tensor:
    """Rescale a (2,3) backward affine from level k to level k-1 (2x finer).

    Only the translation column scales (by 2); the linear block is unchanged.
    Implemented as an elementwise product so there is no in-place mutation.
    Mission-local copy of the M-002 helper (greenfield forbids importing M-002).
    """
    scale = torch.tensor(
        [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]],
        dtype=matrix.dtype, device=matrix.device,
    )
    return matrix * scale


# ---------------------------------------------------------------------------
# B-spline FFD coarse-to-fine driver
# ---------------------------------------------------------------------------

def _register_bspline(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    *,
    levels: int,
    sigma: float,
    max_iters_per_level: int,
    cost_fn: Optional[CostFn],
    grid_shape: tuple[int, int],
    lambda_bend: float,
    lambda_anchor: float,
    bend_anneal: float,
) -> torch.Tensor:
    """Run forward-additive MIND-SSC FFD LM on each level coarsest->finest.

    Same coarse-to-fine warm-start structure as the affine driver: a fixed
    ``(Hc, Wc)`` control grid is refined at the coarsest level, then carried to
    each finer level via ``_upscale_control_grid`` (displacements double when the
    resolution doubles). lambda and the regularizer Hessian are reset per level
    inside ``lk_bspline_level_mind``.

    Bending-energy annealing: the per-level bending weight is
    ``lambda_bend * bend_anneal**lvl`` (``lvl=0`` finest -> bare ``lambda_bend``;
    coarser levels smoothed harder to widen the convergence basin). The
    corner-anchor weight is held constant -- it fixes the FFD gauge (null space
    of the bending energy) and must not be relaxed on the coarse levels.
    """
    mov_pyr = gaussian_pyramid(moving, levels=levels, sigma=sigma)
    fix_pyr = gaussian_pyramid(fixed, levels=levels, sigma=sigma)

    control_grid: Optional[torch.Tensor] = None  # zeros (identity) at coarsest
    for lvl in reversed(range(len(mov_pyr))):  # coarsest -> finest
        level_bend = lambda_bend * (bend_anneal ** lvl)
        control_grid, _info = lk_bspline_level_mind(
            mov_pyr[lvl], fix_pyr[lvl],
            control_grid_init=control_grid,
            grid_shape=grid_shape,
            max_iters=max_iters_per_level,
            cost_fn=cost_fn,
            lambda_bend=level_bend,
            lambda_anchor=lambda_anchor,
        )
        if lvl > 0:
            control_grid = _upscale_control_grid(control_grid)

    return control_grid.detach().contiguous()


def _upscale_control_grid(control_grid: torch.Tensor) -> torch.Tensor:
    """Rescale FFD displacements from level k to level k-1 (2x finer).

    The control grid spans the image (first/last control points on the borders)
    at every level, so its lattice topology is unchanged across the pyramid; only
    the per-point *displacement magnitude*, measured in pixels-at-that-level,
    doubles when the resolution doubles. Pure scalar multiply (no in-place).
    Mission-local copy of the M-002 helper (greenfield forbids importing M-002).
    """
    return control_grid * 2.0


# ---------------------------------------------------------------------------
# MIND-SSC least-squares residuals for the implicit-diff backward (Step 6)
# ---------------------------------------------------------------------------
# These define the residual r(p, theta) whose sum-of-squares is the cost the
# level solvers minimise; implicit_diff builds the Gauss-Newton IFT Hessian from
# r's finite-difference Jacobian. They use the SAME descriptor geometry the
# solvers used (PATCH_RADIUS/NEIGH_RADIUS from iclk_mind) so the residual the IFT
# differentiates is byte-for-byte the one the solver descended -- a mismatch here
# would silently make the IFT Hessian inconsistent with p*.

def _affine_residual_mind(p: torch.Tensor, moving: torch.Tensor,
                          fixed: torch.Tensor) -> torch.Tensor:
    """Affine MIND-SSC residual ``r(p) = mind_ssc(warp(moving;p)) - mind_ssc(fixed)``.

    ``p`` is the flat ``(6,)`` backward-affine vector. Flattened over the 12
    descriptor channels (``(12*H*W,)``). This is the MIND-LK linearization the
    affine solver descends along, so the Gauss-Newton IFT Hessian (``2 J^T J``)
    is consistent with the solver geometry.
    """
    warped = affine_warp(moving, p.reshape(2, 3))
    return (mind_ssc(warped, PATCH_RADIUS, NEIGH_RADIUS)
            - mind_ssc(fixed, PATCH_RADIUS, NEIGH_RADIUS)).reshape(-1)


def _bspline_residual_mind(hc: int, wc: int) -> Callable:
    """Build the FFD MIND-SSC residual ``r(phi) = mind_ssc(warp(moving;phi)) - mind_ssc(fixed)``.

    Same descriptor residual as the affine path (the MIND-LK descent
    linearization the FFD solver uses); the FFD regularizer is supplied
    separately to the IFT Hessian via :func:`_bspline_regularizer`.
    """
    def residual(p: torch.Tensor, moving: torch.Tensor,
                 fixed: torch.Tensor) -> torch.Tensor:
        warped = bspline_warp(moving, p.reshape(hc, wc, 2))
        return (mind_ssc(warped, PATCH_RADIUS, NEIGH_RADIUS)
                - mind_ssc(fixed, PATCH_RADIUS, NEIGH_RADIUS)).reshape(-1)
    return residual


def _bspline_regularizer(hc: int, wc: int, lambda_bend: float,
                         lambda_anchor: float) -> Callable:
    """Build the FFD regularizer ``R(phi)`` (bending energy + corner anchor).

    A pure function of the control grid (no grid_sample), so implicit_diff can
    take its exact Hessian via autograd safely. That constant quadratic Hessian
    is added to the Gauss-Newton photometric Hessian, exactly as
    ``lk_bspline_level_mind`` folds ``reg_H`` into its normal equations -- the
    regularizer is part of what makes ``phi*`` stationary, so the IFT Hessian
    must include it. ``lambda_bend`` is the FINEST-level weight (the level
    ``phi*`` is stationary for; coarser levels were only warm-start stages). ``R``
    does not depend on the images, so it contributes nothing to the input VJP.
    """
    def regularizer(p: torch.Tensor) -> torch.Tensor:
        return ffd_regularizer(p.reshape(hc, wc, 2), lambda_bend, lambda_anchor)
    return regularizer


# ---------------------------------------------------------------------------
# Cost resolution
# ---------------------------------------------------------------------------

def _resolve_cost(similarity: str, cost_fn: Optional[CostFn]) -> Optional[CostFn]:
    """Pick the LM accept/reject cost from the public ``similarity`` name.

    An explicit ``cost_fn`` (sandbox tests / advanced callers) always wins.
    Otherwise ``similarity`` must be a supported name; ``'mind_ssc'`` -> ``None``
    (each level solver uses its built-in MIND residual energy). An unknown name
    raises rather than silently falling back, so a typo cannot quietly select
    the wrong metric on a cross-modal fixture.
    """
    if cost_fn is not None:
        return cost_fn
    if similarity not in _SUPPORTED_SIMILARITIES:
        raise ValueError(
            f"unknown similarity {similarity!r}; expected one of "
            f"{list(_SUPPORTED_SIMILARITIES)} (M-004 v1 ships MIND-SSC only; "
            f"pass an explicit cost_fn to override)"
        )
    return None


def _check_image(t: torch.Tensor, name: str) -> None:
    if t.dim() != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"{name} must be (1,1,H,W), got {tuple(t.shape)}")
