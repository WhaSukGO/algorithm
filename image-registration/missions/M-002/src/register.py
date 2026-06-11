"""Coarse-to-fine registration entry point for M-002 (code_plan Step 5).

Exposes the pillar-standard signature

    our_register(moving, fixed, model='affine') -> (params, warped)

and drives the inverse-compositional Lucas-Kanade + mixed-precision LM solver
(``src/iclk.py``, Step 4) across a 4-level Gaussian pyramid (``src/pyramid.py``,
Step 2). Registering coarse-to-fine widens the convergence radius so the 15deg
rotation and the larger affine fixtures land inside the LM linearization basin
(Engel et al., DSO, TPAMI 2018, §4.2).

What this step covers / what is deferred
----------------------------------------
- **affine** model on the SSD cost: fully wired here (the four synthetic
  fixtures other than brain MRI are oracled on SSD).
- **bspline** model (Step 7): wired here via the forward-additive FFD LM solver
  (``iclk.lk_bspline_level``) + bending-energy/corner-anchor regularizer, run
  coarse-to-fine with a per-level control-grid warm start
  (``_register_bspline``).
- **NCC/brain-MRI** cost selection (Step 8): exposed as the public,
  oracle-facing ``similarity='ssd'|'ncc'`` keyword. ``'ssd'`` (default) leaves
  ``cost_fn=None`` so the solver runs its internal SSD path byte-identically to
  Steps 5/7; ``'ncc'`` maps to ``similarity.ncc_cost`` for ``brain_mri_real``,
  whose global intensity-affine difference would otherwise bias SSD toward a
  wrong optimum (Avants et al., MedIA 2008). ``register()`` owns this
  SSD-vs-NCC choice so the oracle stays decoupled from internal cost modules;
  the low-level ``cost_fn`` escape hatch still wins when given explicitly (used
  by sandbox tests). Only the LM accept/reject test sees this cost — the
  Gauss-Newton descent direction is the SSD linearization either way
  (see ``iclk`` docstring).
- Outer differentiability of the converged transform is supplied by the
  DEQ-style implicit-diff wrapper (Step 9). Here ``params['matrix']`` is
  returned **detached** (the inner solve runs under ``torch.no_grad``); the
  returned ``warped`` is recomputed by a fresh, differentiable ``affine_warp``
  so a caller can still backprop through the *warp* (gradient w.r.t. the image)
  today, which is what ``tests/test_register.py`` and the oracle's
  differentiability probe exercise.

Cross-level coordinate bookkeeping (the one easy-to-get-wrong bit)
------------------------------------------------------------------
The affine ``matrix`` is a center-origin **pixel-space** backward map (see
``src/warp.py`` SEMANTICS). Its linear block ``[[m00,m01],[m10,m11]]`` is a
ratio of coordinates measured at the *same* resolution and is therefore
scale-invariant across pyramid levels. The translation column
``[m02, m12]`` is in pixels-at-that-level, so when the estimate is carried
from a coarse level to the next finer one (resolution doubles) the
translation must **double**. ``_upscale_affine`` does exactly that and nothing
else.

Conventions match the rest of ``src/``: images are ``(1, 1, H, W)`` float32 in
``[0, 1]``; determinism is pinned from ``BLUEBERRY_SEED`` at import (pillar
operating-manual requirement), though the affine solve itself is deterministic
and RNG-free.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch

from warp import affine_warp, bspline_warp
from pyramid import gaussian_pyramid
from iclk import lk_affine_level, lk_bspline_level
from similarity import ncc_cost
from regularizers import ffd_regularizer, LAMBDA_BEND, LAMBDA_ANCHOR
from implicit_diff import implicit_register

# Pillar rule: seed both RNGs at the entrypoint. The affine path is RNG-free,
# but we honor the convention so any future stochastic component is reproducible.
_SEED = int(os.environ.get("BLUEBERRY_SEED", "42"))
torch.manual_seed(_SEED)

DEFAULT_LEVELS = 4
DEFAULT_SIGMA = 1.0
# Per-level LM trial-step cap. The IC Hessian is assembled once per level so a
# generous cap is cheap; convergence usually trips the cost/step tolerances
# well before this.
DEFAULT_MAX_ITERS_PER_LEVEL = 50
# B-spline control-grid resolution. Defaults to 4x4 to match both FFD fixtures
# (bspline_random_2d, brain_mri_real); a hyperparameter, not a correctness
# constant — see CHANGELOG (iter 9).
DEFAULT_FFD_GRID = (4, 4)

CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# Public similarity names -> the LM accept/reject cost the solver should use.
# 'ssd' resolves to None on purpose: that lets the solver run its built-in SSD
# default unchanged (byte-identical to Steps 5/7), so adding NCC introduces zero
# behavior change on the four synthetic fixtures. 'ncc' is selected only for
# brain_mri_real (intensity-bias robust; Avants et al., MedIA 2008).
_SIMILARITY_COSTS: dict[str, Optional[CostFn]] = {
    "ssd": None,
    "ncc": ncc_cost,
}


def our_register(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    model: str = "affine",
    *,
    similarity: str = "ssd",
    levels: int = DEFAULT_LEVELS,
    sigma: float = DEFAULT_SIGMA,
    max_iters_per_level: int = DEFAULT_MAX_ITERS_PER_LEVEL,
    cost_fn: Optional[CostFn] = None,
    ffd_grid: tuple[int, int] = DEFAULT_FFD_GRID,
) -> tuple[dict, torch.Tensor]:
    """Register ``moving`` onto ``fixed`` and return ``(params, warped)``.

    Parameters
    ----------
    moving, fixed : (1, 1, H, W) float32 tensors in [0, 1]. The recovered
        transform is the backward (sampling) map ``T`` with
        ``warped(x) = moving(T(x)) ~= fixed(x)`` (``src/warp.py`` SEMANTICS).
    model : ``'affine'`` (IC-LK) or ``'bspline'`` (forward-additive FFD LM,
        Step 7). ``'rigid'`` is reserved for a future mission.
    similarity : ``'ssd'`` (default) or ``'ncc'``. The photometric cost used for
        the LM accept/reject test. ``'ssd'`` for the four synthetic fixtures;
        ``'ncc'`` for ``brain_mri_real`` (intensity-bias robust). This is the
        oracle-facing selector; it maps to the right cost internally so callers
        need not import ``src/similarity``.
    levels, sigma : Gaussian-pyramid depth and anti-alias sigma.
    max_iters_per_level : LM trial-step cap at each resolution.
    cost_fn : optional explicit scalar cost overriding ``similarity`` (escape
        hatch for sandbox tests). When given it wins; otherwise the cost is
        resolved from ``similarity``. The Gauss-Newton descent direction is the
        SSD linearization regardless (see ``iclk`` docstring).
    ffd_grid : ``(Hc, Wc)`` B-spline control-grid resolution for
        ``model='bspline'`` (default 4x4, matching the fixtures). Ignored for
        affine.

    Returns
    -------
    (params, warped)
        ``params`` : dict-of-tensors. For ``model='affine'``:
            ``{"matrix": (2, 3)}`` detached backward affine; for
            ``model='bspline'``: ``{"control_grid": (Hc, Wc, 2)}`` detached
            pixel-displacement grid.
        ``warped`` : (1, 1, H, W) tensor, ``moving`` resampled under the
            recovered transform (differentiable w.r.t. the image).
    """
    _check_image(moving, "moving")
    _check_image(fixed, "fixed")
    if moving.shape != fixed.shape:
        raise ValueError(
            f"moving/fixed must match, got {tuple(moving.shape)} vs {tuple(fixed.shape)}"
        )

    # Resolve the LM accept/reject cost. An explicit cost_fn (sandbox tests)
    # wins; otherwise map the public `similarity` name. 'ssd' -> None keeps the
    # solver's built-in SSD path unchanged.
    cost_fn = _resolve_cost(similarity, cost_fn)

    # The Step 9/12 implicit-diff backward takes the Gauss-Newton IFT gradient
    # from the SSD photometric *residual* (warp(moving;p) - fixed), built below
    # via _affine_residual / _bspline_residual. That residual is the solver's
    # descent linearization on every fixture (NCC only gates LM accept/reject),
    # so the IFT Hessian is consistent with the solver geometry regardless of
    # the `similarity` selection.

    if model == "affine":
        matrix = _register_affine(
            moving, fixed,
            levels=levels, sigma=sigma,
            max_iters_per_level=max_iters_per_level, cost_fn=cost_fn,
        )
        # Route grad through the converged transform via the implicit function
        # theorem (Step 9): the inner solve was detached, so without this the
        # params carry no gradient w.r.t. the images. No-op when neither image
        # requires grad, so recovery tests see the same detached (2,3) value.
        flat = implicit_register(
            matrix.reshape(-1), moving, fixed, _affine_residual,
        )
        matrix = flat.reshape(2, 3)
        warped = affine_warp(moving, matrix)
        return {"matrix": matrix}, warped

    if model == "bspline":
        hc, wc = ffd_grid
        control_grid = _register_bspline(
            moving, fixed,
            levels=levels, sigma=sigma,
            max_iters_per_level=max_iters_per_level, cost_fn=cost_fn,
            grid_shape=ffd_grid,
        )
        flat = implicit_register(
            control_grid.reshape(-1), moving, fixed,
            _bspline_residual(hc, wc), _bspline_regularizer(hc, wc),
        )
        control_grid = flat.reshape(hc, wc, 2)
        warped = bspline_warp(moving, control_grid)
        return {"control_grid": control_grid}, warped
    if model == "rigid":
        raise NotImplementedError(
            "model='rigid' is reserved for a future mission; M-002 ships "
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
    """Run IC-LK on each level coarsest->finest, returning the (2,3) map.

    The estimate is carried down the pyramid via ``matrix_init`` (warm start),
    with the translation rescaled by ``_upscale_affine`` between levels. lambda
    is reset per level inside ``lk_affine_level`` (its per-call reset == the
    per-level reset of Engel 2018), so no reset bookkeeping is needed here.
    """
    # Finest-first pyramids (pyr[0] = full res, pyr[k] = down by 2**k).
    mov_pyr = gaussian_pyramid(moving, levels=levels, sigma=sigma)
    fix_pyr = gaussian_pyramid(fixed, levels=levels, sigma=sigma)

    matrix: Optional[torch.Tensor] = None  # identity at the coarsest level
    for lvl in reversed(range(len(mov_pyr))):  # coarsest -> finest
        matrix, _info = lk_affine_level(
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
    """
    scale = torch.tensor(
        [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]],
        dtype=matrix.dtype, device=matrix.device,
    )
    return matrix * scale


# ---------------------------------------------------------------------------
# B-spline FFD coarse-to-fine driver (Step 7)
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
) -> torch.Tensor:
    """Run forward-additive FFD LM on each level coarsest->finest.

    Same coarse-to-fine warm-start structure as the affine driver: a fixed
    ``(Hc, Wc)`` control grid is refined at the coarsest level, then carried to
    each finer level via ``_upscale_control_grid`` (displacements double when
    the resolution doubles). lambda and the regularizer Hessian are reset per
    level inside ``lk_bspline_level``.
    """
    mov_pyr = gaussian_pyramid(moving, levels=levels, sigma=sigma)
    fix_pyr = gaussian_pyramid(fixed, levels=levels, sigma=sigma)

    control_grid: Optional[torch.Tensor] = None  # zeros (identity) at coarsest
    for lvl in reversed(range(len(mov_pyr))):  # coarsest -> finest
        control_grid, _info = lk_bspline_level(
            mov_pyr[lvl], fix_pyr[lvl],
            control_grid_init=control_grid,
            grid_shape=grid_shape,
            max_iters=max_iters_per_level,
            cost_fn=cost_fn,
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
    """
    return control_grid * 2.0


def _affine_residual(p: torch.Tensor, moving: torch.Tensor,
                     fixed: torch.Tensor) -> torch.Tensor:
    """Affine photometric residual ``r(p) = warp(moving; p) - fixed`` (flat).

    The least-squares residual the Gauss-Newton implicit-diff Hessian is built
    from (``src/implicit_diff.py``). ``p`` is the flat ``(6,)`` backward-affine
    vector. This is the SSD linearization the solver descends along, so the IFT
    fixed-point Hessian (``2 J^T J``) is consistent with the solver geometry.
    """
    return (affine_warp(moving, p.reshape(2, 3)) - fixed).reshape(-1)


def _bspline_residual(hc: int, wc: int) -> Callable:
    """Build the FFD photometric residual ``r(phi) = warp(moving; phi) - fixed``.

    Same least-squares residual as the affine path (the SSD descent
    linearization the FFD solver uses); the FFD regularizer is supplied
    separately to the IFT Hessian via :func:`_bspline_regularizer`.
    """
    def residual(p: torch.Tensor, moving: torch.Tensor,
                 fixed: torch.Tensor) -> torch.Tensor:
        return (bspline_warp(moving, p.reshape(hc, wc, 2)) - fixed).reshape(-1)
    return residual


def _bspline_regularizer(hc: int, wc: int) -> Callable:
    """Build the FFD regularizer ``R(phi)`` (bending energy + corner anchor).

    A pure function of the control grid (no grid_sample), so the implicit-diff
    backward can take its exact Hessian via autograd safely. That constant
    quadratic Hessian is added to the Gauss-Newton photometric Hessian, exactly
    as ``lk_bspline_level`` folds ``reg_H`` into its normal equations — the
    regularizer is part of what makes ``phi*`` stationary, so the IFT Hessian
    must include it. ``R`` does not depend on the images, so it contributes
    nothing to the input VJP.
    """
    def regularizer(p: torch.Tensor) -> torch.Tensor:
        return ffd_regularizer(p.reshape(hc, wc, 2), LAMBDA_BEND, LAMBDA_ANCHOR)
    return regularizer


def _resolve_cost(similarity: str, cost_fn: Optional[CostFn]) -> Optional[CostFn]:
    """Pick the LM accept/reject cost from the public ``similarity`` name.

    An explicit ``cost_fn`` (sandbox tests / advanced callers) always wins.
    Otherwise ``similarity`` is looked up in :data:`_SIMILARITY_COSTS`: ``'ssd'``
    -> ``None`` (solver uses its built-in SSD, path unchanged), ``'ncc'`` ->
    :func:`similarity.ncc_cost`. An unknown name raises rather than silently
    falling back to SSD on the one fixture where SSD is the wrong metric.
    """
    if cost_fn is not None:
        return cost_fn
    if similarity not in _SIMILARITY_COSTS:
        raise ValueError(
            f"unknown similarity {similarity!r}; expected one of "
            f"{sorted(_SIMILARITY_COSTS)}"
        )
    return _SIMILARITY_COSTS[similarity]


def _check_image(t: torch.Tensor, name: str) -> None:
    if t.dim() != 4 or t.shape[:2] != (1, 1):
        raise ValueError(f"{name} must be (1,1,H,W), got {tuple(t.shape)}")
